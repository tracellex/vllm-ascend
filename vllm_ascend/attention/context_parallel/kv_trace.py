"""Bounded, opt-in KV correctness evidence. Never use these probes for timing."""

import hashlib
import re
import threading
from pathlib import Path

import torch

from vllm_ascend import envs

TRACE_LAYERS = frozenset(range(78))
MAX_TRACE_REQUESTS = 1
MAX_TRACE_ROWS = 32
# GLM-5.3: 78 main + 21 full indexer caches, one source replica each.
# Even a conservative one-indexer-per-layer bound is 156 records/request.
MAX_PULL_RECORDS = 256


def selected_layer(name):
    match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", name)
    return match is not None and int(match.group(1)) in TRACE_LAYERS


def sample_rows(count):
    # Whole short requests only. Reject larger chunks rather than sampling.
    return list(range(count)) if 0 < count <= MAX_TRACE_ROWS else []


def read_slots(cache, slots):
    """BSND main, packed main, and indexer pages all retain [block, token]."""
    if cache.ndim < 3:
        raise ValueError(f"Unsupported KV page shape: {tuple(cache.shape)}")
    block_size = cache.shape[1]
    slots = slots.to(device=cache.device, dtype=torch.long)
    if slots.numel() and (slots.min().item() < 0 or slots.max().item() >= cache.shape[0] * block_size):
        raise ValueError("Trace slot outside physical KV pages")
    return cache[slots // block_size, slots % block_size].detach().cpu()


def tensor_info(tensor):
    return dict(
        shape=list(tensor.shape),
        stride=list(tensor.stride()),
        offset=tensor.storage_offset(),
        dtype=str(tensor.dtype),
        device=str(tensor.device),
    )


def local_ranks():
    from vllm.distributed import get_pp_group, get_tp_group

    return dict(tp_rank=get_tp_group().rank_in_group, pp_rank=get_pp_group().rank_in_group)


def real_request_ids():
    # These imports are deliberately lazy: receiver threads do not have a
    # forward context and offline CPU tests do not have a vLLM runtime.
    from vllm.distributed.kv_transfer import get_kv_transfer_group
    from vllm.forward_context import get_forward_context

    context = get_forward_context()
    if context.attn_metadata is None:
        return []
    mode = str(getattr(context, "cudagraph_runtime_mode", ""))
    if "FULL" in mode:
        return []
    npu = getattr(torch, "npu", None)
    capturing = getattr(npu, "is_current_stream_capturing", None)
    if capturing is not None and capturing():
        return []
    connector = get_kv_transfer_group()
    config = getattr(connector, "kv_transfer_config", None)
    if not getattr(config, "is_kv_producer", False):
        return []
    metadata = getattr(connector, "_connector_metadata", None)
    return sorted(getattr(metadata, "reqs_in_batch", ()))


class KVTrace:
    def __init__(self):
        self.lock = threading.Lock()
        self.requests = set()
        self.written = set()
        self.pulls = {}
        self.pull_truncated = set()

    def admit(self, request_id, key):
        with self.lock:
            if request_id not in self.requests:
                if len(self.requests) >= MAX_TRACE_REQUESTS:
                    return False
                self.requests.add(request_id)
            pair = (request_id, key)
            if pair in self.written:
                return False
            self.written.add(pair)
            return True

    def save(self, request_id, phase, layer, payload):
        # PID prevents collisions between TP/PP workers without more collectives.
        import os

        digest = hashlib.sha256(request_id.encode()).hexdigest()[:16]
        root = Path(envs.VLLM_ASCEND_KV_TRACE_DIR)
        root.mkdir(parents=True, exist_ok=True)
        name = re.sub(r"[^a-zA-Z0-9_.-]", "_", layer)
        torch.save(
            dict(request_id=request_id, phase=phase, layer=layer, pid=os.getpid(), **payload),
            root / f"{digest}-{os.getpid()}-{phase}-{name}.pt",
        )


def state_for(owner):
    state = getattr(owner, "_kv_diag_trace", None)
    if state is None:
        state = KVTrace()
        owner._kv_diag_trace = state
    return state


def trace_p(owner, layer, phase, slots, caches, values=()):
    if not envs.VLLM_ASCEND_KV_TRACE or not selected_layer(layer):
        return
    if not 0 < slots.numel() <= MAX_TRACE_ROWS:
        return
    ids = real_request_ids()
    # This diagnostic intentionally only supports a cold single-request probe.
    if len(ids) != 1:
        return
    state = state_for(owner)
    if not state.admit(ids[0], (phase, layer)):
        return
    rows = sample_rows(slots.numel())
    if not rows:
        return
    chosen = slots[rows].detach().cpu()
    valid = chosen >= 0
    rows = [row for row, keep in zip(rows, valid.tolist()) if keep]
    chosen = chosen[valid]
    payload = dict(
        rows=rows,
        slots=chosen,
        slot_count=slots.numel(),
        first_chunk_only=True,
        cache_info=[tensor_info(c) for c in caches],
        cache=[read_slots(c, chosen) for c in caches],
        ranks=local_ranks(),
        values=[value[rows].detach().cpu() for value in values],
    )
    state.save(ids[0], phase, layer, payload)


def record_pull(owner, request, layer, spec, local_blocks, remote_blocks, session, group_id):
    if not envs.VLLM_ASCEND_KV_TRACE or not selected_layer(layer) or not local_blocks:
        return
    if not 0 < request.get("prompt_tokens", 0) <= MAX_TRACE_ROWS or request.get("num_computed_tokens", 0) != 0:
        return
    state = state_for(owner)
    request_id = request["request_id"]
    with state.lock:
        if request_id not in state.requests:
            if len(state.requests) >= MAX_TRACE_REQUESTS:
                return
            state.requests.add(request_id)
        chosen = sorted({0, len(local_blocks) - 1})
        record = dict(
            layer=layer,
            group_id=group_id,
            session=session,
            remote_request_id=request["remote_request_id"],
            remote_handshake_port=request["remote_handshake_port"],
            block_ordinals=chosen,
            local_blocks=[local_blocks[i] for i in chosen],
            remote_blocks=[remote_blocks[i] for i in chosen],
            spec=spec,
            num_computed_tokens=request["num_computed_tokens"],
            prompt_tokens=request["prompt_tokens"],
        )
        records = state.pulls.setdefault(request_id, [])
        if len(records) >= MAX_PULL_RECORDS:
            state.pull_truncated.add(request_id)
        else:
            records.append(record)


def trace_d_complete(owner, request_id):
    if not envs.VLLM_ASCEND_KV_TRACE:
        return
    state = state_for(owner)
    with state.lock:
        if not state.pulls.get(request_id):
            return
    if not state.admit(request_id, "d_complete"):
        return
    with state.lock:
        pulls = state.pulls.pop(request_id, [])
        truncated = request_id in state.pull_truncated
        state.pull_truncated.discard(request_id)
    # Called by the receiver only after all synchronous reads and reformats,
    # before the completion counter makes the request visible to the scheduler.
    for layer in sorted({record["layer"] for record in pulls}):
        tensors = owner.kv_caches.get(layer)
        if tensors is None:
            continue
        if isinstance(tensors, torch.Tensor):
            tensors = tensors.unbind(0) if tensors.ndim == 5 and tensors.shape[0] == 2 else (tensors,)
        records = [record for record in pulls if record["layer"] == layer]
        available = sorted({block for record in records for block in record["local_blocks"]})
        blocks = available if len(available) <= 2 else [available[0], available[-1]]
        # Stream/device selection is local to this host thread. The transfer
        # completion precedes these reads; .cpu() below waits for snapshot copies.
        device = tensors[0].device
        if device.type == "npu":
            torch.npu.set_device(device)
        snapshots = []
        for cache in tensors:
            indices = torch.tensor(blocks, device=cache.device, dtype=torch.long)
            snapshots.append(cache.index_select(0, indices).detach().cpu())
        state.save(
            request_id,
            "d_complete",
            layer,
            dict(
                blocks=blocks,
                cache_info=[tensor_info(c) for c in tensors],
                cache=snapshots,
                pulls=records,
                records_truncated=truncated,
                sample_only=True,
                registered_layers=sorted(name for name in owner.kv_caches if selected_layer(name)),
                tp_rank=owner.tp_rank,
                local_handshake_port=getattr(getattr(owner, "local_metadata", None), "handshake_port", None),
            ),
        )

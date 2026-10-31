"""Opt-in, immediate snapshots around the first observed GLM NaN boundary.

No tensor is repaired or replaced. D2H synchronization changes timing, so these
artifacts diagnose correctness only. Admission reuses the real producer gate.
"""

import hashlib
import os
import re
from pathlib import Path

import torch

from vllm_ascend import envs
from vllm_ascend.attention.context_parallel.kv_trace import local_ranks, read_slots, real_request_ids, tensor_info

BOUNDARY_LAYERS = frozenset({41, 42})
BOUNDARY_TOKENS = 20


def current_context():
    from vllm.forward_context import get_forward_context

    return get_forward_context()


def layer_number(name):
    if not isinstance(name, str):
        return None
    match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", name)
    return int(match.group(1)) if match else None


def admitted_request(metadata):
    if not envs.VLLM_ASCEND_KV_TRACE:
        return None
    context = current_context()
    if (
        getattr(context, "capturing", False)
        or getattr(context, "in_profile_run", False)
        or getattr(context, "is_draft_model", False)
        or "FULL" in str(context.cudagraph_runtime_mode)
    ):
        return None
    cp = getattr(metadata, "dsa_cp_context", None)
    if cp is None or metadata.num_actual_tokens != BOUNDARY_TOKENS or cp.num_tokens != BOUNDARY_TOKENS:
        return None
    ids = real_request_ids()
    return ids[0] if len(ids) == 1 else None


def row_mapping(layout, count, cp):
    """Use the declared producer layout, never infer it from tensor shape."""
    if layout == "local":
        if count != cp.local_end_with_pad - cp.local_start:
            raise ValueError("boundary local tensor row count disagrees with DSA-CP metadata")
        return list(range(cp.local_start, cp.local_end_with_pad))
    if layout == "replicated":
        if count != BOUNDARY_TOKENS:
            raise ValueError("boundary replicated tensor must contain the complete prompt")
        return list(range(BOUNDARY_TOKENS))
    raise ValueError(f"unknown boundary layout {layout}")


def save_boundary(owner, layer, stage, metadata, layout, tensors, flags=None, extra_cpu=None):
    if not envs.VLLM_ASCEND_KV_TRACE or layer_number(layer) not in BOUNDARY_LAYERS:
        return
    request_id = admitted_request(metadata)
    if request_id is None:
        return
    state = getattr(owner, "_kv_boundary_state", None)
    if state is None:
        state = dict(request_id=request_id, stages=set())
        owner._kv_boundary_state = state
    if state["request_id"] != request_id or (layer, stage) in state["stages"]:
        return
    state["stages"].add((layer, stage))
    cp = metadata.dsa_cp_context
    # Copy every value now. Holding a device view until a later boundary would
    # observe subsequent in-place RMSNorm/residual updates instead of this one.
    copies = {name: tensor.detach().cpu().clone() for name, tensor in tensors.items() if tensor is not None}
    infos = {name: tensor_info(tensor) for name, tensor in tensors.items() if tensor is not None}
    mappings = {}
    for name, tensor in copies.items():
        if name not in {"positions", "seq_q", "seq_k", "block_table", "slot_mapping", "query_start_loc"}:
            mappings[name] = row_mapping(layout, tensor.shape[0], cp)
    payload = dict(
        request_id=request_id,
        phase="p_boundary",
        stage=stage,
        layer=layer,
        pid=os.getpid(),
        ranks=local_ranks(),
        layout=layout,
        num_actual_tokens=metadata.num_actual_tokens,
        local_start=cp.local_start,
        local_end=cp.local_end,
        local_end_with_pad=cp.local_end_with_pad,
        num_tokens_pad=cp.num_tokens_pad,
        global_rows=mappings,
        tensor_info=infos,
        tensors=copies,
        flags=flags or {},
        extra=extra_cpu or {},
    )
    root = Path(envs.VLLM_ASCEND_KV_TRACE_DIR)
    root.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(request_id.encode()).hexdigest()[:16]
    safe_layer = re.sub(r"[^a-zA-Z0-9_.-]", "_", layer)
    torch.save(payload, root / f"{digest}-{os.getpid()}-boundary-{stage}-{safe_layer}.pt")


def trace_decoder(owner, stage, hidden, residual, positions, layout):
    if not envs.VLLM_ASCEND_KV_TRACE or owner.layer_idx not in BOUNDARY_LAYERS:
        return
    context = current_context()
    all_metadata = context.attn_metadata
    if not isinstance(all_metadata, dict):
        return
    matches = [
        (name, metadata)
        for name, metadata in all_metadata.items()
        if layer_number(name) == owner.layer_idx
        and ".indexer." not in name
        and getattr(metadata, "dsa_cp_context", None) is not None
    ]
    if len(matches) != 1:
        return
    layer, metadata = matches[0]
    if admitted_request(metadata) is None:
        return
    context._kv_boundary_positions = positions
    save_boundary(
        owner,
        layer,
        stage,
        metadata,
        layout,
        dict(hidden=hidden, residual=residual, positions=positions),
        dict(
            input_is_sequence_parallel=owner.input_is_sequence_parallel,
            gather_sequence_parallel_output=owner.gather_sequence_parallel_output,
            use_sequence_parallel_moe=owner.use_sequence_parallel_moe,
        ),
    )


def trace_attention(
    owner,
    stage,
    metadata,
    layout,
    tensors,
    *,
    input_is_sequence_parallel,
    gather_full_o_proj,
    kv_cache=None,
    slot_mapping=None,
):
    if not envs.VLLM_ASCEND_KV_TRACE or layer_number(owner.layer_name) not in BOUNDARY_LAYERS:
        return
    request_id = admitted_request(metadata)
    if request_id is None:
        return
    state = getattr(owner, "_kv_boundary_state", None)
    if state is not None and (state["request_id"] != request_id or (owner.layer_name, stage) in state["stages"]):
        return
    snapshot = dict(tensors)
    positions = getattr(current_context(), "_kv_boundary_positions", None)
    if positions is not None:
        snapshot["positions"] = positions
    extra = {}
    if kv_cache is not None:
        if slot_mapping is None or slot_mapping.numel() < BOUNDARY_TOKENS:
            raise ValueError("boundary cache probe needs all valid prompt slots")
        slots = slot_mapping[:BOUNDARY_TOKENS]
        main_count = 1 if owner.qk_rope_head_dim == 0 or owner.uses_packed_sfa_main_cache else 2
        extra["cache_info"] = [tensor_info(cache) for cache in kv_cache[:main_count]]
        extra["cache_rows"] = list(range(BOUNDARY_TOKENS))
        extra["cache_slots"] = slots.detach().cpu().clone()
        extra["main_cache"] = [read_slots(cache, slots) for cache in kv_cache[:main_count]]
    save_boundary(
        owner,
        owner.layer_name,
        stage,
        metadata,
        layout,
        snapshot,
        dict(
            input_is_sequence_parallel=input_is_sequence_parallel,
            gather_full_o_proj=gather_full_o_proj,
            reduce_results=owner.o_proj.reduce_results,
            local_num_heads=owner.local_num_heads,
            tp_size=owner.tp_size,
            preprocess_type=str(owner.preprocess_type),
            qk_rope_head_dim=owner.qk_rope_head_dim,
            q_lora_rank=owner.q_lora_rank,
            scale=owner.scale,
        ),
        extra,
    )

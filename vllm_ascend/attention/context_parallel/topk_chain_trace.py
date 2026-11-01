"""Bounded producer Top-K lifecycle observations; no inference data is changed."""

import hashlib
import os
import re
from pathlib import Path

import torch

from vllm_ascend import envs
from vllm_ascend.attention.context_parallel.kv_boundary_trace import (
    BOUNDARY_TOKENS,
    admitted_request,
    current_context,
    layer_number,
)
from vllm_ascend.attention.context_parallel.kv_trace import local_ranks, tensor_info

TRACE_TP_SIZE = 4
TRACE_LOCAL_TOKENS = BOUNDARY_TOKENS // TRACE_TP_SIZE
TRACE_TOPK_LAYERS = frozenset({38, 40, 41})


def tp_world_size():
    from vllm.distributed import get_tp_group

    return get_tp_group().world_size


def _save(owner, request_id, stage, layer, tensors, metadata=None):
    if tp_world_size() != TRACE_TP_SIZE:
        return
    state = getattr(owner, "_topk_chain_state", None)
    if state is None:
        state = dict(request_id=request_id, stages=set())
        owner._topk_chain_state = state
    key = (stage, layer)
    if state["request_id"] != request_id or key in state["stages"]:
        return
    state["stages"].add(key)
    ranks = local_ranks()
    local_start = ranks["tp_rank"] * TRACE_LOCAL_TOKENS
    infos = {
        name: dict(**tensor_info(value), data_ptr=value.data_ptr())
        for name, value in tensors.items()
        if value is not None
    }
    copies = {name: value.detach().cpu().clone() for name, value in tensors.items() if value is not None}
    payload = dict(
        phase="p_topk_chain",
        stage=stage,
        layer=layer,
        request_id=request_id,
        pid=os.getpid(),
        ranks=ranks,
        num_tokens=BOUNDARY_TOKENS,
        expected_local_prefix_rows=TRACE_LOCAL_TOKENS,
        expected_prefix_global_rows=list(range(local_start, local_start + TRACE_LOCAL_TOKENS)),
        prefix_mapping_status="expected_TP4_layout_pending_cross_stage_validation",
        tensors=copies,
        tensor_info=infos,
        metadata=metadata or {},
    )
    root = Path(envs.VLLM_ASCEND_KV_TRACE_DIR)
    root.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(request_id.encode()).hexdigest()[:16]
    safe_layer = re.sub(r"[^a-zA-Z0-9_.-]", "_", layer)
    torch.save(payload, root / f"{digest}-{os.getpid()}-topk-chain-{stage}-{safe_layer}.pt")


def trace_topk_backend(owner, stage, metadata, topk):
    if not envs.VLLM_ASCEND_KV_TRACE or layer_number(owner.layer_name) not in TRACE_TOPK_LAYERS:
        return
    request_id = admitted_request(metadata)
    if request_id is None:
        return
    state = getattr(owner, "_topk_chain_state", None)
    if state is not None and (state["request_id"] != request_id or (stage, owner.layer_name) in state["stages"]):
        return
    cp = metadata.dsa_cp_context
    buffer = owner.topk_indices_buffer
    _save(
        owner,
        request_id,
        stage,
        owner.layer_name,
        dict(topk=topk, buffer=buffer[:BOUNDARY_TOKENS] if buffer is not None else None),
        dict(
            local_start=cp.local_start,
            local_end=cp.local_end,
            seq_q=cp.actual_seq_lengths_query.detach().cpu().clone(),
            seq_k=cp.actual_seq_lengths_key.detach().cpu().clone(),
            skip_topk=owner.skip_topk,
            use_index_cache=owner.use_index_cache,
            input_is_sequence_parallel=current_context().input_is_sequence_parallel
            if hasattr(current_context(), "input_is_sequence_parallel")
            else None,
        ),
    )


def trace_topk_model(owner, stage, positions, intermediate=None):
    if not envs.VLLM_ASCEND_KV_TRACE or positions.shape[0] != BOUNDARY_TOKENS:
        return
    if not (owner.receive_pp_topk_indices if stage == "pp_model_receive" else owner.send_pp_topk_indices):
        return
    layer = owner.start_layer if stage == "pp_model_receive" else owner.end_layer - 1
    all_metadata = current_context().attn_metadata
    if not isinstance(all_metadata, dict):
        return
    selected = [
        metadata for name, metadata in all_metadata.items() if layer_number(name) == layer and ".indexer." not in name
    ]
    if len(selected) != 1:
        return
    request_id = admitted_request(selected[0])
    if request_id is None:
        return
    tensors = dict(buffer=owner.topk_indices_buffer[:BOUNDARY_TOKENS], positions=positions)
    if intermediate is not None:
        tensors.update(
            {
                f"incoming_{key}": value[:BOUNDARY_TOKENS]
                for key, value in intermediate.items()
                if "pp_transport_topk_indices_" in key
            }
        )
    _save(owner, request_id, stage, f"layers.{layer}", tensors)


def trace_topk_copy(owner, stage, num_tokens, incoming, stored):
    # Runner preprocessing happens before a forward context / KV connector
    # window exists. Admit using its real input-batch state instead.
    if not envs.VLLM_ASCEND_KV_TRACE or num_tokens != BOUNDARY_TOKENS:
        return
    config = owner.vllm_config.kv_transfer_config
    batch = owner.input_batch
    if (
        config is None
        or not config.is_kv_producer
        or len(batch.req_ids) != 1
        or batch.num_prompt_tokens[0] != BOUNDARY_TOKENS
        or batch.num_computed_tokens_cpu[0] != 0
        or getattr(owner, "in_profile_run", False)
    ):
        return
    tensors = {}
    for label, source in (("incoming", incoming), ("stored", stored)):
        tensors.update(
            {
                f"{label}_{key}": value[:BOUNDARY_TOKENS]
                for key, value in source.items()
                if "pp_transport_topk_indices_" in key
            }
        )
    if not tensors:
        return
    _save(
        owner,
        batch.req_ids[0],
        stage,
        "pp_runner",
        tensors,
        dict(
            sync_self=True,
            num_prompt_tokens=int(batch.num_prompt_tokens[0]),
            num_computed_tokens=int(batch.num_computed_tokens_cpu[0]),
            preprocess_owner=f"{type(owner)._preprocess.__module__}.{type(owner)._preprocess.__qualname__}",
        ),
    )

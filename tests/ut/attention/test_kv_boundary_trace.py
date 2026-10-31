"""CPU coverage for the bounded, observation-only first-NaN probes."""

import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm_ascend.attention.context_parallel import kv_boundary_trace as trace


class TestKVBoundaryTrace(unittest.TestCase):
    def setUp(self):
        self.cp = SimpleNamespace(local_start=5, local_end=10, local_end_with_pad=10, num_tokens=20, num_tokens_pad=20)
        self.metadata = SimpleNamespace(dsa_cp_context=self.cp, num_actual_tokens=20)
        self.context = SimpleNamespace(cudagraph_runtime_mode="NONE")
        self.owner = SimpleNamespace(
            layer_name="model.layers.41.self_attn.attn",
            qk_rope_head_dim=64,
            uses_packed_sfa_main_cache=False,
            o_proj=SimpleNamespace(reduce_results=False),
            local_num_heads=16,
            tp_size=4,
            preprocess_type="NATIVE",
            q_lora_rank=1536,
            scale=0.1,
        )
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.directory = self.stack.enter_context(tempfile.TemporaryDirectory())
        for obj, name, value in (
            (trace.envs, "VLLM_ASCEND_KV_TRACE", True),
            (trace.envs, "VLLM_ASCEND_KV_TRACE_DIR", self.directory),
            (trace, "current_context", lambda: self.context),
            (trace, "real_request_ids", lambda: ["probe-one"]),
            (trace, "local_ranks", lambda: {"tp_rank": 1, "pp_rank": 1}),
        ):
            self.stack.enter_context(patch.object(obj, name, value))

    def snapshots(self):
        return [torch.load(path, weights_only=False) for path in Path(self.directory).glob("*.pt")]

    def save(self, stage, tensors, layout="local"):
        trace.save_boundary(self.owner, self.owner.layer_name, stage, self.metadata, layout, tensors)

    def test_explicit_layout_maps_local_and_replicated_rows(self):
        self.assertEqual(trace.row_mapping("local", 5, self.cp), list(range(5, 10)))
        self.assertEqual(trace.row_mapping("replicated", 20, self.cp), list(range(20)))
        for layout, count in (("local", 20), ("replicated", 5), ("unknown", 5)):
            with self.assertRaises(ValueError):
                trace.row_mapping(layout, count, self.cp)

    def test_disabled_has_no_context_or_cache_reads(self):
        with (
            patch.object(trace.envs, "VLLM_ASCEND_KV_TRACE", False),
            patch.object(trace, "current_context") as context,
            patch.object(trace, "read_slots") as read,
        ):
            trace.trace_decoder(object(), "entry", None, None, None, "local")
            trace.trace_attention(
                object(), "input", None, "local", {}, input_is_sequence_parallel=False, gather_full_o_proj=False
            )
            self.save("input", {"hidden": torch.zeros(5, 2)})
        context.assert_not_called()
        read.assert_not_called()
        self.assertEqual(self.snapshots(), [])

    def test_admission_rejects_capture_profile_draft_full_and_wrong_load(self):
        self.assertEqual(trace.admitted_request(self.metadata), "probe-one")
        for name in ("capturing", "in_profile_run", "is_draft_model"):
            setattr(self.context, name, True)
            self.assertIsNone(trace.admitted_request(self.metadata))
            setattr(self.context, name, False)
        self.context.cudagraph_runtime_mode = "FULL"
        self.assertIsNone(trace.admitted_request(self.metadata))
        self.context.cudagraph_runtime_mode = "NONE"
        for metadata in (
            SimpleNamespace(dsa_cp_context=None, num_actual_tokens=20),
            SimpleNamespace(dsa_cp_context=self.cp, num_actual_tokens=19),
        ):
            self.assertIsNone(trace.admitted_request(metadata))
        self.cp.num_tokens = 19
        self.assertIsNone(trace.admitted_request(self.metadata))
        self.cp.num_tokens = 20
        for ids in ([], ["one", "two"]):
            with patch.object(trace, "real_request_ids", return_value=ids):
                self.assertIsNone(trace.admitted_request(self.metadata))

    def test_snapshot_is_immediate_and_stage_and_request_are_bounded(self):
        residual = torch.ones(5, 3)
        self.save("entry", {"hidden": residual, "residual": residual, "positions": torch.arange(20)})
        residual.fill_(float("nan"))
        self.save("entry", {"hidden": residual})
        with patch.object(trace, "real_request_ids", return_value=["probe-two"]):
            self.save("exit", {"hidden": residual})
        (data,) = self.snapshots()
        self.assertTrue(torch.isfinite(data["tensors"]["residual"]).all())
        self.assertEqual(data["global_rows"]["hidden"], list(range(5, 10)))
        self.assertEqual(data["tensors"]["positions"].tolist(), list(range(20)))

    def test_sparse_probe_copies_complete_topk_metadata_and_valid_cache(self):
        cache = torch.arange(2 * 16 * 3).reshape(2, 16, 3)
        slots = torch.arange(20)
        topk = torch.arange(5 * 2048).reshape(5, 2048)
        seq_q = torch.tensor([5])
        tensors = dict(
            ql_nope=torch.zeros(5, 16, 512),
            q_pe=torch.zeros(5, 16, 64),
            topk=topk,
            seq_q=seq_q,
            seq_k=torch.tensor([20]),
            block_table=torch.tensor([[0, 1]]),
            query_start_loc=torch.tensor([0, 5]),
        )
        self.context._kv_boundary_positions = torch.arange(20)
        kwargs = dict(
            input_is_sequence_parallel=True, gather_full_o_proj=False, kv_cache=(cache, cache + 1), slot_mapping=slots
        )
        trace.trace_attention(self.owner, "sparse", self.metadata, "local", tensors, **kwargs)
        with patch.object(trace, "read_slots") as read:
            trace.trace_attention(self.owner, "sparse", self.metadata, "local", tensors, **kwargs)
            with patch.object(trace, "real_request_ids", return_value=["probe-two"]):
                trace.trace_attention(self.owner, "other", self.metadata, "local", tensors, **kwargs)
            read.assert_not_called()
        (data,) = self.snapshots()
        torch.testing.assert_close(data["tensors"]["topk"], topk)
        self.assertEqual(data["global_rows"]["topk"], list(range(5, 10)))
        self.assertEqual(data["extra"]["cache_rows"], list(range(20)))
        torch.testing.assert_close(data["extra"]["main_cache"][0], cache[slots // 16, slots % 16])
        self.assertEqual(data["flags"]["qk_rope_head_dim"], 64)

    def test_decoder_resolves_main_metadata_and_carries_explicit_flags(self):
        self.owner.layer_idx = 41
        self.owner.input_is_sequence_parallel = True
        self.owner.gather_sequence_parallel_output = False
        self.owner.use_sequence_parallel_moe = True
        self.context.attn_metadata = {
            self.owner.layer_name: self.metadata,
            "model.layers.41.self_attn.indexer.k_cache": self.metadata,
        }
        trace.trace_decoder(self.owner, "entry", torch.ones(5, 3), None, torch.arange(20), "local")
        (data,) = self.snapshots()
        self.assertTrue(data["flags"]["input_is_sequence_parallel"])
        self.assertNotIn("residual", data["tensors"])
        self.assertEqual(self.context._kv_boundary_positions.tolist(), list(range(20)))


if __name__ == "__main__":
    unittest.main()

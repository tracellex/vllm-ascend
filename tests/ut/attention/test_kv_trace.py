"""CPU tests for bounded diagnostics; no NPU execution is required."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm_ascend.attention.context_parallel import kv_trace


class TestKVTrace(unittest.TestCase):
    def test_slot_resolution_preserves_noncontiguous_pages_and_components(self):
        full = torch.arange(5 * 4 * 2 * 8).reshape(5, 4, 2, 8)
        cache = full[1:, :, :1, 2:6]
        self.assertFalse(cache.is_contiguous())
        slots = torch.tensor([0, 3, 4, 15])
        actual = kv_trace.read_slots(cache, slots)
        expected = torch.stack([full[1, 0, :1, 2:6], full[1, 3, :1, 2:6], full[2, 0, :1, 2:6], full[4, 3, :1, 2:6]])
        torch.testing.assert_close(actual, expected)
        for width in (1, 7, 128):
            packed = torch.arange(4 * 4 * width).reshape(4, 4, width)
            torch.testing.assert_close(kv_trace.read_slots(packed, slots), packed[slots // 4, slots % 4])
        for invalid in (torch.tensor([-1]), torch.tensor([16])):
            with self.assertRaises(ValueError):
                kv_trace.read_slots(cache, invalid)
        with self.assertRaises(ValueError):
            kv_trace.read_slots(torch.zeros(16, 4), slots)

    def test_selection_handles_partial_layers_and_ignores_mtp(self):
        for index in (0, 39, 40):
            self.assertTrue(kv_trace.selected_layer(f"model.layers.{index}.self_attn.attn"))
            self.assertTrue(kv_trace.selected_layer(f"layers.{index}.self_attn.indexer.k_cache"))
        for name in ("model.layers.78.attn", "model.layers.1.attn", "draft.mtp.attn", "model.layer.0"):
            self.assertFalse(kv_trace.selected_layer(name))
        for count in (1, 2, 5, 20, 8192):
            rows = kv_trace.sample_rows(count)
            self.assertIn(count - 1, rows)
            self.assertLessEqual(len(rows), kv_trace.MAX_TRACE_ROWS)
            self.assertTrue(all(0 <= row < count for row in rows))

    def test_real_request_gate_rejects_dummy_capture_and_consumers(self):
        context = SimpleNamespace(attn_metadata={}, cudagraph_runtime_mode="NONE")
        connector = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(is_kv_producer=True),
            _connector_metadata=SimpleNamespace(reqs_in_batch={"probe-one"}),
        )
        modules = {
            "vllm.distributed.kv_transfer": SimpleNamespace(get_kv_transfer_group=lambda: connector),
            "vllm.forward_context": SimpleNamespace(get_forward_context=lambda: context),
        }
        with patch.dict(sys.modules, modules):
            self.assertEqual(kv_trace.real_request_ids(), ["probe-one"])
            context.attn_metadata = None
            self.assertEqual(kv_trace.real_request_ids(), [])
            context.attn_metadata = {}
            context.cudagraph_runtime_mode = "FULL"
            self.assertEqual(kv_trace.real_request_ids(), [])
            context.cudagraph_runtime_mode = "NONE"
            connector.kv_transfer_config.is_kv_producer = False
            self.assertEqual(kv_trace.real_request_ids(), [])

    def test_disabled_or_missing_request_has_no_cache_reads(self):
        with patch.object(kv_trace.envs, "VLLM_ASCEND_KV_TRACE", False), patch.object(kv_trace, "read_slots") as read:
            kv_trace.trace_p(object(), "layers.0.attn", "p_main_cache", None, None)
            read.assert_not_called()
        with (
            patch.object(kv_trace.envs, "VLLM_ASCEND_KV_TRACE", True),
            patch.object(kv_trace, "real_request_ids", return_value=[]),
            patch.object(kv_trace, "read_slots") as read,
        ):
            kv_trace.trace_p(object(), "layers.0.attn", "p_main_cache", None, None)
            read.assert_not_called()

    def test_per_request_phase_limit_and_negative_padding(self):
        owner = SimpleNamespace()
        cache = torch.arange(2 * 4 * 3).reshape(2, 4, 3)
        slots = torch.tensor([1, 4, -1])
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(kv_trace.envs, "VLLM_ASCEND_KV_TRACE", True),
            patch.object(kv_trace.envs, "VLLM_ASCEND_KV_TRACE_DIR", directory),
            patch.object(kv_trace, "local_ranks", return_value={"tp_rank": 0, "pp_rank": 0}),
            patch.object(kv_trace, "real_request_ids", return_value=["probe-one"]) as ids,
        ):
            for _ in range(3):
                kv_trace.trace_p(owner, "layers.0.attn", "p_main_cache", slots, (cache,))
            ids.return_value = ["probe-two"]
            kv_trace.trace_p(owner, "layers.0.attn", "p_main_cache", slots, (cache,))
            files = list(Path(directory).glob("*.pt"))
            self.assertEqual(len(files), 1)
            data = torch.load(files[0], weights_only=False)
            self.assertEqual(data["slots"].tolist(), [1, 4])
            torch.testing.assert_close(data["cache"][0], cache[torch.tensor([0, 1]), torch.tensor([1, 0])])

    def test_pull_record_limit_is_explicit(self):
        owner = SimpleNamespace(_kv_diag_trace=kv_trace.KVTrace())
        request = dict(request_id="d-one", remote_request_id="p-one", remote_handshake_port=31003)
        with patch.object(kv_trace.envs, "VLLM_ASCEND_KV_TRACE", True), patch.object(kv_trace, "MAX_PULL_RECORDS", 2):
            for _ in range(4):
                kv_trace.record_pull(owner, request, "model.layers.0.attn", {}, [1], [8], "host:123", 0)
        self.assertEqual(len(owner._kv_diag_trace.pulls["d-one"]), 2)
        self.assertIn("d-one", owner._kv_diag_trace.pull_truncated)

    def test_receiver_records_partial_spec_and_snapshots_after_completion(self):
        owner = SimpleNamespace(
            kv_caches={"model.layers.40.attn": (torch.arange(3 * 4 * 2).reshape(3, 4, 2),)},
            tp_rank=3,
            local_handshake_port=30003,
            _kv_diag_trace=kv_trace.KVTrace(),
        )
        request = dict(request_id="d-one", remote_request_id="p-one", remote_handshake_port=31003)
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(kv_trace.envs, "VLLM_ASCEND_KV_TRACE", True),
            patch.object(kv_trace.envs, "VLLM_ASCEND_KV_TRACE_DIR", directory),
        ):
            kv_trace.record_pull(
                owner, request, "model.layers.40.attn", {"block_size": 4}, [1, 2], [8, 9], "host:123", 2
            )
            self.assertEqual(list(Path(directory).glob("*.pt")), [])
            # Simulate final reformat before the completion hook.
            owner.kv_caches["model.layers.40.attn"][0][1:].fill_(42)
            kv_trace.trace_d_complete(owner, "d-one")
            kv_trace.trace_d_complete(owner, "d-one")
            files = list(Path(directory).glob("*.pt"))
            self.assertEqual(len(files), 1)
            data = torch.load(files[0], weights_only=False)
            self.assertEqual(data["blocks"], [1, 2])
            self.assertTrue((data["cache"][0] == 42).all())
            self.assertEqual(data["pulls"][0]["remote_blocks"], [8, 9])


if __name__ == "__main__":
    unittest.main()

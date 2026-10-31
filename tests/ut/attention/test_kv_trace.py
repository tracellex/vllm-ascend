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
        for index in range(78):
            self.assertTrue(kv_trace.selected_layer(f"model.layers.{index}.self_attn.attn"))
            self.assertTrue(kv_trace.selected_layer(f"layers.{index}.self_attn.indexer.k_cache"))
        for name in ("model.layers.78.attn", "model.layers.82.attn", "draft.mtp.attn", "model.layer.0"):
            self.assertFalse(kv_trace.selected_layer(name))
        for count in (1, 2, 5, 20, 32):
            rows = kv_trace.sample_rows(count)
            self.assertIn(count - 1, rows)
            self.assertLessEqual(len(rows), kv_trace.MAX_TRACE_ROWS)
            self.assertTrue(all(0 <= row < count for row in rows))
            self.assertEqual(rows, list(range(count)))
        for count in (0, 33, 8192):
            self.assertEqual(kv_trace.sample_rows(count), [])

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
            kv_trace.trace_p(object(), "layers.0.attn", "p_main_cache", torch.tensor([1]), None)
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

    def test_actual_twenty_rows_excludes_thirty_two_row_gather_padding(self):
        owner = SimpleNamespace()
        cache = torch.arange(32 * 3).reshape(1, 32, 3)
        gathered = torch.arange(32 * 3).reshape(32, 3)
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(kv_trace.envs, "VLLM_ASCEND_KV_TRACE", True),
            patch.object(kv_trace.envs, "VLLM_ASCEND_KV_TRACE_DIR", directory),
            patch.object(kv_trace, "local_ranks", return_value={"tp_rank": 0, "pp_rank": 0}),
            patch.object(kv_trace, "real_request_ids", return_value=["probe-one"]),
        ):
            kv_trace.trace_p(owner, "layers.0.attn", "p_main_gathered", torch.arange(20), (cache,), (gathered,))
            data = torch.load(next(Path(directory).glob("*.pt")), weights_only=False)
        self.assertEqual(data["rows"], list(range(20)))
        self.assertEqual(data["slot_count"], 20)
        self.assertEqual(data["values"][0].shape, (20, 3))
        torch.testing.assert_close(data["values"][0], gathered[:20])

    def test_long_producer_chunk_does_not_consume_request_budget(self):
        owner = SimpleNamespace()
        with (
            patch.object(kv_trace.envs, "VLLM_ASCEND_KV_TRACE", True),
            patch.object(kv_trace, "real_request_ids") as ids,
        ):
            kv_trace.trace_p(owner, "layers.0.attn", "p_main_cache", torch.arange(33), ())
            ids.assert_not_called()
        self.assertFalse(hasattr(owner, "_kv_diag_trace"))

    def test_receiver_rejects_long_prefix_and_missing_request_lengths(self):
        owner = SimpleNamespace(_kv_diag_trace=kv_trace.KVTrace())
        base = dict(
            request_id="d-one",
            remote_request_id="p-one",
            remote_handshake_port=31003,
            prompt_tokens=20,
            num_computed_tokens=0,
        )
        with patch.object(kv_trace.envs, "VLLM_ASCEND_KV_TRACE", True):
            for update in ({"prompt_tokens": 33}, {"prompt_tokens": 0}, {"num_computed_tokens": 1}):
                kv_trace.record_pull(owner, dict(base, **update), "model.layers.0.attn", {}, [1], [8], "host:123", 0)
        self.assertEqual(owner._kv_diag_trace.requests, set())
        self.assertEqual(owner._kv_diag_trace.pulls, {})

    def test_pull_record_limit_is_explicit(self):
        owner = SimpleNamespace(_kv_diag_trace=kv_trace.KVTrace())
        request = dict(
            request_id="d-one",
            remote_request_id="p-one",
            remote_handshake_port=31003,
            prompt_tokens=4,
            num_computed_tokens=0,
        )
        with patch.object(kv_trace.envs, "VLLM_ASCEND_KV_TRACE", True), patch.object(kv_trace, "MAX_PULL_RECORDS", 2):
            for _ in range(4):
                kv_trace.record_pull(owner, request, "model.layers.0.attn", {}, [1], [8], "host:123", 0)
        self.assertEqual(len(owner._kv_diag_trace.pulls["d-one"]), 2)
        self.assertIn("d-one", owner._kv_diag_trace.pull_truncated)

    def test_all_configured_glm_cache_records_fit_budget(self):
        owner = SimpleNamespace(_kv_diag_trace=kv_trace.KVTrace())
        request = dict(
            request_id="d-one",
            remote_request_id="p-one",
            remote_handshake_port=31003,
            prompt_tokens=20,
            num_computed_tokens=0,
        )
        full_indexers = (0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62, 66, 70, 74)
        layers = [f"model.layers.{index}.attn" for index in range(78)]
        layers += [f"model.layers.{index}.indexer.k_cache" for index in full_indexers]
        with patch.object(kv_trace.envs, "VLLM_ASCEND_KV_TRACE", True):
            for layer in layers:
                kv_trace.record_pull(owner, request, layer, {}, [1], [8], "host:123", 0)
        self.assertEqual(len(owner._kv_diag_trace.pulls["d-one"]), 99)
        self.assertNotIn("d-one", owner._kv_diag_trace.pull_truncated)

    def test_receiver_records_partial_spec_and_snapshots_after_completion(self):
        owner = SimpleNamespace(
            kv_caches={"model.layers.40.attn": (torch.arange(3 * 4 * 2).reshape(3, 4, 2),)},
            tp_rank=3,
            local_handshake_port=30003,
            _kv_diag_trace=kv_trace.KVTrace(),
        )
        request = dict(
            request_id="d-one",
            remote_request_id="p-one",
            remote_handshake_port=31003,
            prompt_tokens=4,
            num_computed_tokens=0,
        )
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
            self.assertEqual(data["registered_layers"], ["model.layers.40.attn"])
            self.assertTrue((data["cache"][0] == 42).all())
            self.assertEqual(data["pulls"][0]["remote_blocks"], [8, 9])


if __name__ == "__main__":
    unittest.main()

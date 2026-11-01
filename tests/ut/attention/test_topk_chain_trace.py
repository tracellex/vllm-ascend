"""CPU tests for real-request Top-K lifetime snapshots."""

import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm_ascend.attention.context_parallel import topk_chain_trace as trace


class Runner:
    def _preprocess(self):
        pass


class TestTopKChainTrace(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.directory = self.stack.enter_context(tempfile.TemporaryDirectory())
        self.cp = SimpleNamespace(
            local_start=5,
            local_end=10,
            actual_seq_lengths_query=torch.tensor([5]),
            actual_seq_lengths_key=torch.tensor([10]),
        )
        self.metadata = SimpleNamespace(dsa_cp_context=self.cp)
        self.context = SimpleNamespace(attn_metadata={"model.layers.40.attn": self.metadata})
        for obj, name, value in (
            (trace.envs, "VLLM_ASCEND_KV_TRACE", True),
            (trace.envs, "VLLM_ASCEND_KV_TRACE_DIR", self.directory),
            (trace, "admitted_request", lambda metadata: "p-one"),
            (trace, "current_context", lambda: self.context),
            (trace, "tp_world_size", lambda: 4),
            (trace, "local_ranks", lambda: dict(tp_rank=1, pp_rank=1)),
        ):
            self.stack.enter_context(patch.object(obj, name, value))

    def snapshots(self):
        return [torch.load(path, weights_only=False) for path in Path(self.directory).glob("*.pt")]

    def test_disabled_reads_no_context_or_batch(self):
        with patch.object(trace.envs, "VLLM_ASCEND_KV_TRACE", False), patch.object(trace, "current_context") as context:
            trace.trace_topk_backend(object(), "selector_output", None, None)
            trace.trace_topk_model(object(), "pp_model_receive", None)
            trace.trace_topk_copy(object(), "runner_before_copy", 20, None, None)
        context.assert_not_called()
        self.assertEqual(self.snapshots(), [])

    def test_backend_snapshots_full_topk_pointer_and_valid_prefix_mapping(self):
        buffer = torch.full((32, 2048), -1, dtype=torch.int32)
        topk = buffer[:5].unsqueeze(1)
        topk[:, :, 0] = 7
        owner = SimpleNamespace(
            layer_name="model.layers.38.attn", topk_indices_buffer=buffer, skip_topk=False, use_index_cache=True
        )
        trace.trace_topk_backend(owner, "selector_output", self.metadata, topk)
        topk.fill_(-1)
        trace.trace_topk_backend(owner, "selector_output", self.metadata, topk)
        with patch.object(trace, "admitted_request", return_value="p-two"):
            trace.trace_topk_backend(owner, "selector_cached", self.metadata, topk)
        (data,) = self.snapshots()
        self.assertEqual(data["tensors"]["topk"].shape, (5, 1, 2048))
        self.assertTrue((data["tensors"]["topk"][:, :, 0] == 7).all())
        self.assertEqual(data["tensor_info"]["topk"]["data_ptr"], buffer.data_ptr())
        self.assertEqual(data["expected_prefix_global_rows"], list(range(5, 10)))
        self.assertEqual(data["tensors"]["buffer"].shape, (20, 2048))

    def test_other_tp_size_does_not_claim_fixed_prefix_provenance(self):
        with patch.object(trace, "tp_world_size", return_value=8):
            trace._save(object(), "p-one", "stage", "layers.38", {"topk": torch.zeros(5, 2048)})
        self.assertEqual(self.snapshots(), [])

    def runner(self):
        owner = Runner()
        owner.vllm_config = SimpleNamespace(kv_transfer_config=SimpleNamespace(is_kv_producer=True))
        owner.input_batch = SimpleNamespace(req_ids=["p-one"], num_prompt_tokens=[20], num_computed_tokens_cpu=[0])
        return owner

    def test_runner_captures_fresh_received_tensor_and_aliased_copy_destination(self):
        owner = self.runner()
        key = "pp_transport_topk_indices_0"
        received = torch.full((20, 2048), 11, dtype=torch.int32)
        buffer = torch.zeros(32, 2048, dtype=torch.int32)
        incoming, stored = {key: received}, {key: buffer}
        trace.trace_topk_copy(owner, "runner_before_copy", 20, incoming, stored)
        stored[key][:20].copy_(received)
        trace.trace_topk_copy(owner, "runner_after_copy", 20, incoming, stored)
        data = {item["stage"]: item for item in self.snapshots()}
        before, after = data["runner_before_copy"], data["runner_after_copy"]
        self.assertTrue((before["tensors"][f"stored_{key}"] == 0).all())
        self.assertTrue((after["tensors"][f"stored_{key}"] == 11).all())
        self.assertEqual(after["tensor_info"][f"stored_{key}"]["data_ptr"], buffer.data_ptr())
        self.assertNotEqual(after["tensor_info"][f"incoming_{key}"]["data_ptr"], buffer.data_ptr())

    def test_runner_rejects_dummy_consumers_cached_multi_and_wrong_tokens(self):
        key = "pp_transport_topk_indices_0"
        tensor = torch.ones(20, 2048, dtype=torch.int32)
        for field in ("consumer", "cached", "multi", "length", "dummy", "profile"):
            owner = self.runner()
            count = 20
            if field == "consumer":
                owner.vllm_config.kv_transfer_config.is_kv_producer = False
            elif field == "cached":
                owner.input_batch.num_computed_tokens_cpu[0] = 1
            elif field == "multi":
                owner.input_batch.req_ids.append("p-two")
            elif field == "length":
                owner.input_batch.num_prompt_tokens[0] = 19
            elif field == "dummy":
                count = 32
            else:
                owner.in_profile_run = True
            trace.trace_topk_copy(owner, "runner_before_copy", count, {key: tensor}, {key: tensor})
        self.assertEqual(self.snapshots(), [])

    def test_model_records_real_incoming_and_buffer_before_shared_consumer(self):
        buffer = torch.zeros(20, 2048, dtype=torch.int32)
        payload = torch.ones_like(buffer)
        owner = SimpleNamespace(
            start_layer=40,
            end_layer=78,
            topk_indices_buffer=buffer,
            receive_pp_topk_indices=True,
            send_pp_topk_indices=False,
        )
        trace.trace_topk_model(owner, "pp_model_receive", torch.arange(20), {"pp_transport_topk_indices_0": payload})
        (data,) = self.snapshots()
        self.assertEqual(data["layer"], "layers.40")
        self.assertTrue((data["tensors"]["buffer"] == 0).all())
        self.assertTrue((data["tensors"]["incoming_pp_transport_topk_indices_0"] == 1).all())


if __name__ == "__main__":
    unittest.main()

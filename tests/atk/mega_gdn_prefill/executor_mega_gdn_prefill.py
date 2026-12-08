"""ATK executor for device, same-precision control and FP64 reference nodes."""
import torch
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi

from model_inputs import model_inputs
from reference import benchmark_outputs


@register("executor_mega_gdn_prefill")
class MegaGdnPrefill(BaseApi):
    def init_by_input_data(self, input_data):
        case = input_data.kwargs
        lengths = [int(case["length"])]
        if "packed_requests" in case:
            # Profiling publishes N and total tokens, but not the individual
            # offsets. Align interior splits to 64 to reproduce the chunk count.
            requests = int(case["packed_requests"])
            total = lengths[0]
            if requests < 1 or total < 64 * requests:
                raise ValueError("profiling fixture requires at least 64 tokens per request")
            aligned = total // (64 * requests) * 64
            lengths = [aligned] * (requests - 1) + [total - aligned * (requests - 1)]
        elif int(case["prefix"]):
            lengths.insert(0, int(case["prefix"]))
            if "middle" in case:
                lengths.insert(1, int(case["middle"]))
        model = {35: "35B", 27: "27B", 397: "397B"}[int(case["model"])]
        self.inputs, self.attrs = model_inputs(
            model, lengths, seed=int(case["seed"]), mask=int(case["mask"]),
            layout="interleaved" if int(case["interleaved"]) else "flat",
            cache_slots=int(case["cache_slots"]) if "cache_slots" in case else None,
            cache_length=int(case.get("cache_length", 6)),
        )
        self.golden = bool(self.task_result.is_benchmark_task)
        self.dut = self.device == "npu" and self.name != "gold" and not self.golden
        role = "cpu_fp64" if self.golden else ("npu_dut" if self.dut else "cpu_same_precision")
        print(f"mega_gdn_prefill case={self.task_result.case_config.id} role={role}", flush=True)
        if self.dut:
            device = f"npu:{self.device_id}"
            self.device_inputs = tuple(t.to(device) if t is not None else None for t in self.inputs)
            # Repeated profiling and determinism calls start with the same state.
            self.conv = self.device_inputs[11].clone()
            self.ssm = self.device_inputs[12].clone()
            # Only the selected trailing slots change in the large profiling pools.
            self.reset_slots = slice(-len(lengths), None) if "cache_slots" in case else slice(None)
        elif not self.golden and self.name != "gold":
            raise ValueError(f"unexpected ATK reference node {self.name!r}")

    def __call__(self, input_data, with_output=False):
        if not self.dut:
            return benchmark_outputs(*self.inputs, **self.attrs, high_precision=self.golden)
        from fla_npu.ops.ascendc import mega_gdn_prefill

        self.conv[self.reset_slots].copy_(self.device_inputs[11][self.reset_slots])
        self.ssm[self.reset_slots].copy_(self.device_inputs[12][self.reset_slots])
        args = (*self.device_inputs[:11], self.conv, self.ssm, *self.device_inputs[13:])
        att = mega_gdn_prefill(*args, **self.attrs)
        if not with_output:
            return None
        slots = self.inputs[13].long()
        conv = self.conv.cpu()
        ssm = self.ssm.cpu()
        unused = torch.ones(conv.shape[0], dtype=torch.bool)
        unused[slots] = False
        for actual, expected in ((conv[:, 3:], self.inputs[11][:, 3:]),
                                 (conv[unused], self.inputs[11][unused]), (ssm[unused], self.inputs[12][unused])):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        outputs = att.cpu(), conv[slots, :3], ssm[slots]
        for name, tensor in zip(("attention_out", "conv_cache", "ssm_cache"), outputs):
            if not tensor.isfinite().all():
                raise AssertionError(f"{name} contains a non-finite value on finite model inputs")
        return outputs

"""Profile the public kernel or the separate vLLM operators using identical fixture values."""
import argparse
from pathlib import Path
import sys

import torch
import torch_npu
from torch_npu.profiler import ProfilerActivity, profile, tensorboard_trace_handler

CASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_DIR))
from model_inputs import model_inputs


def main():
    import json
    from statistics import median

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("kernel32", "vllm64"))
    parser.add_argument("cases", nargs="+", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, required=True)
    opts = parser.parse_args()
    torch.npu.set_device(opts.device)
    if opts.backend == "vllm64":
        import mega_gdn_prefill_golden as golden

        # This process measures the supported pre-existing A2 composite backend.
        golden._FLA_CHUNK_SIZE = 64
        torch.npu.config.allow_internal_format = True
    else:
        from fla_npu.ops.ascendc import mega_gdn_prefill

    configs = json.loads((CASE_DIR / "atk_mega_gdn_prefill_perf.json").read_text())
    for index in opts.cases:
        cfg = {arg["name"]: arg["range_values"] for arg in configs[index]["inputs"]}
        model = f'{cfg["model"]}B'
        src, attrs = model_inputs(model, [cfg["length"]], seed=cfg["seed"], mask=cfg["mask"],
                                  cache_slots=cfg["cache_slots"], cache_length=cfg["cache_length"])
        args = [x.npu() if x is not None else None for x in src]
        del src
        if opts.backend == "vllm64":
            for i in (1, 3, 9):
                if args[i].dtype == torch.int8:
                    args[i] = torch_npu.npu_format_cast(args[i], 29)
            weights = golden.GDNBlockWeights(*args[1:4], *args[5:11], ba_scale=args[4])

            def call():
                return golden.mega_gdn_prefill_vllm(args[0], weights, *args[11:], **attrs).attention_out
        else:
            def call():
                return mega_gdn_prefill(*args, **attrs)

        caches = [x[-1:] for x in args[11:13]]
        initial = [x.clone() for x in caches]

        def reset():
            for cache, values in zip(caches, initial):
                cache.copy_(values)
            torch.npu.synchronize()

        location = opts.output.resolve() / str(index)
        location.mkdir(parents=True, exist_ok=True)
        timings = []
        for repeat in range(7):
            reset()
            start, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
            start.record()
            y = call()
            end.record()
            end.synchronize()
            if repeat >= 2:
                timings.append(start.elapsed_time(end) * 1000)
            del y
        reset()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
                     on_trace_ready=tensorboard_trace_handler(str(location))) as prof:
            y = call()
            torch.npu.synchronize()
            prof.step()
        assert torch.isfinite(y).all().item()
        result = dict(backend=opts.backend, case=index, model_name=model, **cfg,
                      median_stream_us=median(timings), stream_samples_us=timings)
        (location / "timing.json").write_text(json.dumps(result, indent=2))
        print(result, flush=True)
        del args, caches, initial, y

if __name__ == "__main__":
    main()

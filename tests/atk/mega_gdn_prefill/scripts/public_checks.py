"""Run validation failures before a launch, or time the public model-shape matrix."""
import argparse
import json
from pathlib import Path
from statistics import median
import sys

import torch
import torch_npu

from fla_npu.ops.ascendc import mega_gdn_prefill

CASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_DIR))
from model_inputs import model_inputs


def device_inputs(model, lengths, device, **options):
    src, attrs = model_inputs(model, lengths, **options)
    return [t.to(device) if t is not None else None for t in src], attrs


def invalid(device):
    args, attrs = device_inputs("397B", [1, 3], device)
    original = [t.clone() for t in args[11:13]]
    cases = []

    def change(name, index, value):
        changed = list(args)
        changed[index] = value
        cases.append((name, changed, attrs))

    for name, index, values in (
        ("state_indices", 13, [1, 1]), ("state_indices", 13, [-1, 0]),
        ("state_indices", 13, [1, args[11].shape[0]]),
        ("query_start_loc", 15, [1, 2, 4]), ("query_start_loc", 15, [0, 0, 4]),
        ("query_start_loc", 15, [0, 2, 3]),
    ):
        change(name, index, torch.tensor(values, dtype=torch.int32, device=device))
    for name, value in (("num_v_heads", 16), ("head_k_dim", 64), ("head_v_dim", 64),
                        ("qkvz_layout", "bad"), ("eps", 0), ("eps", float("nan"))):
        cases.append((name, args, attrs | {name: value}))

    change("x", 0, args[0].float())
    change("x", 0, None)
    change("qkvz_weight", 1, None)
    # Old QKV-only width and a scale that omits Z must both fail before launch.
    conv_width = args[5].shape[1]
    change("qkvz_weight", 1, args[1][:conv_width])
    short_scale = list(args)
    short_scale[1] = args[1].T.contiguous().to(torch.int8)
    short_scale[2] = torch.ones(conv_width, dtype=torch.bfloat16, device=device)
    cases.append(("qkvz_scale", short_scale, attrs))
    cases.append(("z_weight", args, attrs | {"z_weight": args[1]}))
    change("conv_cache", 11, None)
    change("state_indices", 13, None)
    cases.append(("chunk_size", args, attrs | {"chunk_size": 64}))
    change("conv_weight", 5, args[5][:3])
    change("conv_cache", 11, args[11][:, :2])
    change("ssm_cache", 12, args[12].transpose(-1, -2))
    change("state_indices", 13, args[13].long())
    change("has_initial_state", 14, args[14].cpu())
    change("query_start_loc", 15, args[15].view(1, -1))
    change("qkvz_weight", 1, args[1].to(torch.int8))
    change("qkvz_scale", 1, args[1].T.contiguous().to(torch.int8))

    for name, inputs, options in cases:
        try:
            mega_gdn_prefill(*inputs, **options)
        except (TypeError, ValueError) as error:
            assert name in str(error), (name, error)
        else:
            raise AssertionError(f"expected rejection for {name}")
    for cache, saved in zip(args[11:13], original):
        torch.testing.assert_close(cache.cpu(), saved.cpu(), atol=0, rtol=0)
    print(f"{len(cases)} invalid requests rejected, both caches unchanged")


def check_physical_pools(device):
    for model, count, history in (("35B", 627, 6), ("27B", 1255, 7),
                                  ("27B", 1317, 7), ("397B", 1805, 6)):
        lengths = [1, 33]
        compact, attrs = device_inputs(model, lengths, device)
        source, _ = model_inputs(model, lengths, cache_slots=count, cache_length=history)
        physical = list(compact)
        for i in (11, 12, 13):
            physical[i] = source[i].to(device)
        expected = mega_gdn_prefill(*compact, **attrs)
        actual = mega_gdn_prefill(*physical, **attrs)
        torch.testing.assert_close(actual.cpu(), expected.cpu(), atol=0, rtol=0)
        selected = len(lengths)
        torch.testing.assert_close(physical[11][-selected:, :3].cpu(), compact[11][-selected:, :3].cpu(),
                                   atol=0, rtol=0)
        torch.testing.assert_close(physical[12][-selected:].cpu(), compact[12][-selected:].cpu(), atol=0, rtol=0)
        torch.testing.assert_close(physical[11][:, 3:].cpu(), source[11][:, 3:], atol=0, rtol=0)
        for i in (11, 12):
            for first in range(0, count - selected, 32):
                end = min(first + 32, count - selected)
                assert torch.equal(physical[i][first:end].cpu(), source[i][first:end]), (model, i, first)
        print(model, (count, history), "pool-tail outputs and both caches PASS", flush=True)
        del source, physical, compact, actual, expected


def check_decay(device):
    args, attrs = device_inputs("397B", [1], device)
    for tensor in args[:13]:
        if tensor is not None:
            tensor.zero_()
    k = attrs["num_k_heads"]
    args[0][0, 0] = 1
    args[1][0, 0] = args[1][k * 128, 0] = 1
    args[1][(2 * k + attrs["num_v_heads"]) * 128, 0] = args[9][0, 0] = 1
    args[5][-1].fill_(1)
    args[8].fill_(1)
    slot = 1
    args[12][slot, 0, 0, 0] = 1
    y = mega_gdn_prefill(*args, **attrs)
    attention, state = y[0, 0].item(), args[12][slot, 0, 0, 0].item()
    assert attention == 7.375, attention
    # The device exponential and normalized key can round a few FP32 ulps.
    assert abs(state - 0.25) <= 4 * torch.finfo(torch.float32).eps * 0.25, state
    # A cold request must never read the previous contents of its slot.
    args[11][slot, :3].fill_(float("nan"))
    args[11][slot, 3:].fill_(19)
    args[12][slot].fill_(float("nan"))
    args[14].fill_(False)
    y = mega_gdn_prefill(*args, **attrs)
    assert torch.count_nonzero(y.cpu()).item() == 0
    assert torch.count_nonzero(args[12][slot].cpu()).item() == 0
    assert (args[11][slot, 3:].cpu() == 19).all().item()
    print(f"warm attention={attention} state={state:.10g}, cold NaN slot and suffix PASS")


def timing(device):
    path = CASE_DIR / "atk_mega_gdn_prefill_perf.json"
    for case in json.loads(path.read_text()):
        cfg = {arg["name"]: arg["range_values"] for arg in case["inputs"]}
        model, size = f"{cfg['model']}B", cfg["length"]
        args, attrs = device_inputs(model, [size], device, mask=cfg["mask"], seed=cfg["seed"],
                                    cache_slots=cfg["cache_slots"], cache_length=cfg["cache_length"])
        write_slots = [tensor[-1:] for tensor in args[11:13]]
        caches = [slot.clone() for slot in write_slots]
        samples = []
        for repeat in range(6):
            for cache, saved in zip(write_slots, caches):
                cache.copy_(saved)
            torch.npu.synchronize()
            begin, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
            begin.record()
            output = mega_gdn_prefill(*args, **attrs)
            end.record()
            end.synchronize()
            if repeat:
                samples.append(begin.elapsed_time(end) * 1000)
            del output
        print(model, size, cfg["mask"], "public_stream_us", median(samples), samples, flush=True)
        del args, caches, write_slots


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("invalid", "cache", "decay", "timing"))
    parser.add_argument("--device", default="npu:0")
    options = parser.parse_args()
    with torch.npu.device(options.device):
        {"invalid": invalid, "cache": check_physical_pools, "decay": check_decay, "timing": timing}[options.action](options.device)

"""Cache model-length CPU controls on disk and verify all three outputs with ATK."""
import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_inputs import model_inputs
from reference import benchmark_outputs


def compare(case, actual, sources, slots):
    from atk.common.connection import RemoteManager
    from atk.configs.case_config import CaseConfig
    from atk.configs.nodes_config import Node
    from atk.tasks.post_process.cv_fused_double_benchmark_compare import CvFusedDoubleBenchmarkAccuracyCompare

    attention, conv, ssm = (x.cpu() for x in actual)
    if not torch.equal(conv[:, 3:], sources[11][:, 3:]):
        raise AssertionError("convolution cache history rows beyond the three updates changed")
    begin = 0
    for active in [*sorted(slots.tolist()), conv.shape[0]]:
        if begin < active:
            for result, source in ((conv, sources[11]), (ssm, sources[12])):
                if not torch.equal(result[begin:active], source[begin:active]):
                    raise AssertionError(f"inactive cache slots [{begin}, {active}) changed")
        begin = active + 1
    limits = dict(max_re_ratio=5, avg_re_ratio=1.5, root_mean_squared_ratio=1.5)
    config = CaseConfig(id=0, name="mega_gdn_prefill", api="pytorch", inputs=[],
                        standard={"acc": {"cv_fused_double_benchmark": limits}, "perf": "not_key", "mem": 1.1})
    comparator = CvFusedDoubleBenchmarkAccuracyCompare(config, **limits)
    comparator.remote_manager = RemoteManager(config, Node(name="device", backend="npu"),
                                               Node(name="control", backend="cpu"))
    comparator.bm_path = str(case.resolve())
    ok = True
    for i, output in enumerate((attention, conv[slots, :3], ssm[slots])):
        name = f"golden-{i}.pt"
        control = torch.load(case / f"control-{i}.pt", weights_only=True)
        golden = torch.load(case / name, weights_only=True)
        for role, tensor in (("device", output), ("control", control), ("FP64", golden)):
            if not tensor.isfinite().all():
                raise AssertionError(f"{case.name} output {i} contains a non-finite {role} value")
        result = comparator._compute_accuracy(output.flatten(), control.flatten(), golden.flatten(), name)
        print(case.name, i, result.result, result.error_info, flush=True)
        ok &= bool(result.result)
    if not ok:
        raise AssertionError(f"{case.name} failed the double benchmark")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("35B", "27B", "397B"))
    parser.add_argument("length", type=int)
    parser.add_argument("mask", type=int)
    parser.add_argument("stage", choices=("cpu", "npu"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--request-lengths", nargs="+", type=int,
                        help="packed request lengths, which must sum to length")
    parser.add_argument("--seed", type=int, default=833)
    parser.add_argument("--cache-slots", type=int, help="use the physical cache pool size recorded in profiling")
    parser.add_argument("--cache-length", type=int, default=6, help="physical convolution history rows per slot")
    args = parser.parse_args()
    lengths = args.request_lengths or [args.length]
    if sum(lengths) != args.length or min(lengths) <= 0:
        parser.error("positive request lengths must sum to length")
    case = args.output / f"{args.model}-{args.length}-{args.mask}"
    if args.request_lengths or args.seed != 833:
        case = case.with_name(case.name + "-packed-" + "_".join(map(str, lengths)) + f"-seed{args.seed}")
    case.mkdir(parents=True, exist_ok=True)
    sources, attrs = model_inputs(args.model, lengths, seed=args.seed, mask=args.mask,
                                 cache_slots=args.cache_slots, cache_length=args.cache_length)
    print(f"{case.name} {args.stage} seed={args.seed} request_lengths={lengths} "
          f"conv_pool={tuple(sources[11].shape)} ssm_pool={tuple(sources[12].shape)} "
          f"slots={sources[13].tolist()}", flush=True)
    if args.stage == "cpu":
        for name, high in (("control", False), ("golden", True)):
            outputs = benchmark_outputs(*sources, **attrs, high_precision=high)
            for i, tensor in enumerate(outputs):
                torch.save(tensor.contiguous(), case / f"{name}-{i}.pt")
        return
    import torch_npu
    from fla_npu.ops.ascendc import mega_gdn_prefill

    with torch.npu.device(args.device):
        tensors = [x.npu() if x is not None else None for x in sources]
        att = mega_gdn_prefill(*tensors, **attrs)
        torch.npu.synchronize()
        compare(case, (att, tensors[11], tensors[12]), sources, sources[13].long())


if __name__ == "__main__":
    main()

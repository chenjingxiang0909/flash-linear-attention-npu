"""Compare device task medians with original model profiling segments (microseconds)."""
import argparse
import csv
from decimal import Decimal
from pathlib import Path
from statistics import median

# Each case ID refers to atk_mega_gdn_prefill_model.json. Some sheet names
# describe the prefix-cache context rather than the actual GDN token count.
SCENARIOS = (
    ("35B-128K_prefixcache", 4095, 1),
    ("35B-64K_prefixcache", 8192, 1),
    ("35B-16K", 16383, 1),
    ("35B-64k", 32768, 1),
    ("27B", 32435, 6),
    ("397B", 16000, 1),
)


def original_segment(sheet, expected_tokens, requests):
    records = iter(sheet.values)
    names = next(records)
    rows = [(number, dict(zip(names, values))) for number, values in enumerate(records, 2)]
    entry, = [i for i, r in rows if r["Type"] == "AddRmsNorm"]
    residual, = [i for i, r in rows if r["Type"] == "Add"]
    selected = [(i, r) for i, r in rows if entry < i < residual]
    first, last = selected[0][1], selected[-1][1]
    if first["Type"] not in {"DynamicQuant", "MatMulV3"} or last["Type"] not in {"MatMulV3", "QuantBatchMatmulV3"}:
        raise ValueError(f"{sheet.title} has an unexpected projection boundary")
    conv, = [r for _, r in selected if r["Type"] == "CausalConv1d"]
    inputs = str(conv["Input Shapes"]).split(";")
    tokens, _ = map(int, inputs[0].split(","))
    if tokens != expected_tokens or int(inputs[5]) != requests:
        raise ValueError(f"{sheet.title} has unexpected convolution inputs: {inputs}")
    if any(not r["Name"] or r["Duration(us)"] is None for _, r in selected):
        raise ValueError(f"{sheet.title} contains an unidentified or untimed task")
    return selected


def device_tasks(path, tokens, requests, rows):
    conv, = [r for _, r in rows if r["Type"] == "CausalConv1d"]
    gather, = [r for _, r in rows if r["Type"] == "_gather_ssm_states_kernel"]
    cache_shape = str(conv["Input Shapes"]).split(";")[3]
    state_shape = str(gather["Input Shapes"]).split(";")[0]
    projections = [r for _, r in rows if r["Type"] in {"MatMulV3", "MatMulV2", "QuantBatchMatmulV3"}]
    first, ba, output = projections
    hidden = str(first["Input Shapes"]).split(";")[0].split(",")[1]
    expected = f"{tokens},{hidden}"
    expected_weights = ["INT8" if r["Type"] == "QuantBatchMatmulV3" else "DT_BF16"
                        for r in (first, ba, output)]
    _, v_heads, head_dim, _ = map(int, state_shape.split(","))
    conv_width = int(cache_shape.split(",")[-1])
    packed_width = conv_width + v_heads * head_dim
    packed_shape = f"{hidden},{packed_width}" if expected_weights[0] == "INT8" else f"{packed_width},{hidden}"
    with path.open(encoding="utf-8-sig") as stream:
        tasks = [r for r in csv.DictReader(stream) if r["OP Type"] == "MegaGdnPrefill"]
    if len(tasks) != 20:
        raise ValueError(f"{path} contains {len(tasks)} MegaGdnPrefill samples, expected 20")
    for task in tasks:
        shapes = task["Input Shapes"].strip('"').split(";")
        types = task["Input Data Types"].split(";")
        if (len(shapes) != 16 or shapes[0] != expected or shapes[1] != packed_shape
                or task["Output Shapes"].strip('"') != expected
                or shapes[11:16] != [cache_shape, state_shape, str(requests), str(requests), str(requests + 1)]
                or [types[i] for i in (1, 3, 9)] != expected_weights or task["Task Type"] != "MIX_AIC"):
            raise ValueError(f"{path} does not match the model trace for S={tokens}, N={requests}")
    return [Decimal(r["Task Duration(us)"]) for r in tasks]


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def main():
    from openpyxl import load_workbook

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("profile", type=Path, help="directory with six exported op_summary files named 0.csv to 5.csv")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    book = load_workbook(args.workbook, read_only=True, data_only=True)
    totals, details = [], []
    for case_id, (title, tokens, requests) in enumerate(SCENARIOS):
        rows = original_segment(book[title], tokens, requests)
        for number, row in rows:
            details.append(dict(sheet=title, excel_row=number, task_id=row["Task ID"], stream=row["Stream ID"],
                                op=row["Name"], duration_us=row["Duration(us)"], input_shapes=row["Input Shapes"]))
        total = sum(Decimal(str(r["Duration(us)"])) for _, r in rows)
        elapsed = median(device_tasks(args.profile / f"{case_id}.csv", tokens, requests, rows))
        totals.append(dict(case_id=case_id, sheet=title, tokens=tokens, requests=requests,
                           first_row=rows[0][0], last_row=rows[-1][0], task_count=len(rows),
                           segment_us=total, target_2x_us=total/2, fused_us=elapsed,
                           speedup=round(total/elapsed, 4), over_target_us=elapsed-total/2))
    book.close()
    write_csv(args.output / "profiling-tasks.csv", details)
    write_csv(args.output / "model-targets.csv", totals)


if __name__ == "__main__":
    main()

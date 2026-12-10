"""Evaluate a local Laya checkpoint (PyTorch or ONNX) across multi-slice eval JSONL files.

Reuses `training/evaluate.py` scoring (`score`, `majority_predictions`) and adds per-slice,
per-language, 10-core-head, and optional-head summaries. Importing this module never loads
torch or Laya.
"""
import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import majority_predictions, read_rows, score, write_json  # noqa: E402

CORE_HEADS = [
    "task_type",
    "difficulty",
    "web_search",
    "input_modality",
    "document_read",
    "media_output",
    "project_access",
    "run_commands",
    "browser_use",
    "executor_intent",
]


def subset_row(row, heads):
    return {
        **row,
        "questions": {h: row["questions"][h] for h in heads if h in row["questions"]},
        "expected": {h: row["expected"][h] for h in heads if h in row["expected"]},
    }


def subset_pred(pred, heads):
    return {
        "id": pred["id"],
        "predicted": {h: pred.get("predicted", {}).get(h) for h in heads},
    }


def score_slices(rows, predictions, train_rows=None):
    all_heads = list(rows[0]["expected"])
    core_heads = [h for h in CORE_HEADS if h in all_heads]
    optional_heads = [h for h in all_heads if h not in CORE_HEADS]

    overall = score(rows, predictions)
    core_rows = [subset_row(r, core_heads) for r in rows]
    core_preds = [subset_pred(p, core_heads) for p in predictions]
    overall["core_10"] = score(core_rows, core_preds) if core_heads else None

    if optional_heads:
        opt_rows = [subset_row(r, optional_heads) for r in rows]
        opt_preds = [subset_pred(p, optional_heads) for p in predictions]
        overall["optional_heads"] = score(opt_rows, opt_preds)

    slices = {}
    slice_names = sorted({r.get("slice", "default") for r in rows})
    pred_by_id = {p["id"]: p for p in predictions}
    for sname in slice_names:
        srows = [r for r in rows if r.get("slice", "default") == sname]
        spreds = [pred_by_id[r["id"]] for r in srows]
        s_all = score(srows, spreds)
        s_core = score([subset_row(r, core_heads) for r in srows], [subset_pred(p, core_heads) for p in spreds])
        entry = {
            "rows": len(srows),
            "mean_head_accuracy_all": s_all["mean_head_accuracy"],
            "all_heads_exact_match": s_all["all_heads_exact_match"],
            "mean_head_accuracy_core10": s_core["mean_head_accuracy"],
            "core10_exact_match": s_core["all_heads_exact_match"],
            "heads": {h: {"accuracy": s_all["heads"][h]["accuracy"], "macro_f1_supported": s_all["heads"][h]["macro_f1_supported"]} for h in all_heads},
            "languages": s_all["languages"],
        }
        if optional_heads:
            s_opt = score([subset_row(r, optional_heads) for r in srows], [subset_pred(p, optional_heads) for p in spreds])
            entry["mean_head_accuracy_optional"] = s_opt["mean_head_accuracy"]
        slices[sname] = entry
    overall["slices"] = slices

    if train_rows:
        shared_heads = [h for h in all_heads if h in train_rows[0]["expected"]]
        if shared_heads:
            s_rows = [subset_row(r, shared_heads) for r in rows]
            s_train = [subset_row(r, shared_heads) for r in train_rows if all(h in r["expected"] for h in shared_heads)]
            if s_train:
                overall["majority_baseline_shared"] = score(s_rows, majority_predictions(s_rows, s_train))
    return overall


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--onnx-path", default=None, help="If set, evaluate with laya.onnx_agent.ONNXAgent")
    parser.add_argument("--providers", default=None, help="Comma-separated ORT providers for --onnx-path")
    parser.add_argument("--core-only", action="store_true", help="Evaluate only the 10 core heads")
    parser.add_argument("--train-data", default=None)
    args = parser.parse_args()

    rows = read_rows(args.data)
    if args.core_only:
        rows = [subset_row(r, CORE_HEADS) for r in rows]
    checkpoint = Path(args.model_dir).resolve()
    if not (checkpoint / "rl_agent_config.json").is_file():
        raise ValueError("Use an already downloaded local Laya checkpoint directory")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "predictions.jsonl").exists():
        raise FileExistsError("Choose a fresh output directory to preserve evidence")

    start = perf_counter()
    if args.onnx_path:
        import onnxruntime as ort
        from laya.onnx_agent import ONNXAgent

        agent = ONNXAgent(str(checkpoint), onnx_path=str(Path(args.onnx_path).resolve()))
        if args.providers:
            providers = [p.strip() for p in args.providers.split(",") if p.strip()]
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            agent.session = ort.InferenceSession(str(Path(args.onnx_path).resolve()), sess_options=opts, providers=providers)
        active_device = "onnx:" + ",".join(agent.session.get_providers())
    else:
        import laya
        import torch

        agent = laya.load(str(checkpoint), device=args.device, compile=False)
        if args.device == "mps":
            agent.model.float()
            agent.amp_enabled = False
            agent.dtype = torch.float32
        active_device = args.device
    load_seconds = perf_counter() - start

    predictions = []
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for idx, row in enumerate(rows, 1):
            t0 = perf_counter()
            try:
                raw = agent.predict(row["state"], row["questions"])
                if not args.onnx_path and args.device == "mps":
                    import torch
                    torch.mps.synchronize()
                answers = raw.get("answers", {})
                predicted = {}
                for h, q in row["questions"].items():
                    answer = answers.get(h, {})
                    value = answer.get("choice") if isinstance(answer, dict) else None
                    predicted[h] = value if value in q["criteria"] and answer.get("abstention") != "abstained" else None
                item = dict(id=row["id"], predicted=predicted, raw=raw, error=None)
            except Exception as exc:
                item = dict(id=row["id"], predicted={}, raw=None, error=f"{type(exc).__name__}: {exc}")
            item["predict_ms"] = round((perf_counter() - t0) * 1000, 3)
            predictions.append(item)
            stream.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
            if idx % 20 == 0 or idx == len(rows):
                print(f"{idx}/{len(rows)} ({item['predict_ms']} ms)", flush=True)

    train_rows = read_rows(args.train_data) if args.train_data else None
    report = score_slices(rows, predictions, train_rows=train_rows)
    times = [p["predict_ms"] for p in predictions if not p["error"]]
    report.update(
        data_sha256=hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
        model_dir=checkpoint.name,
        device=active_device,
        load_seconds=round(load_seconds, 3),
        failures=sum(bool(p["error"]) for p in predictions),
        first_case_ms=predictions[0]["predict_ms"],
        successful_p50_ms=round(statistics.median(times), 2) if times else None,
        successful_p95_ms=round(sorted(times)[max(0, math.ceil(0.95 * len(times)) - 1)], 2) if times else None,
    )
    write_json(out / "report.json", report)
    with (out / "mistakes.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "slice", "language", "head", "expected", "predicted", "message", "error"])
        for row, pred in zip(rows, predictions):
            for h, expected in row["expected"].items():
                actual = pred["predicted"].get(h)
                if actual != expected:
                    writer.writerow([row["id"], row.get("slice", ""), row["language"], h, expected, actual, row["state"]["message"], pred["error"]])

    summary = {
        "rows": report["rows"],
        "mean_all": round(report["mean_head_accuracy"] * 100, 2),
        "core10_mean": round(report["core_10"]["mean_head_accuracy"] * 100, 2) if report.get("core_10") else None,
        "core10_exact": round(report["core_10"]["all_heads_exact_match"] * 100, 2) if report.get("core_10") else None,
        "opt2_mean": round(report["optional_heads"]["mean_head_accuracy"] * 100, 2) if report.get("optional_heads") else None,
        "slices_core10": {k: round(v["mean_head_accuracy_core10"] * 100, 2) for k, v in report["slices"].items()},
        "p50_ms": report["successful_p50_ms"],
        "p95_ms": report["successful_p95_ms"],
        "failures": report["failures"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

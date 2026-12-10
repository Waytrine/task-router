"""Train and post-hoc calibrate Task Router v6 from the pinned multilingual base checkpoint.

Reproducible on CUDA (Colab/L4/A100) or Apple Silicon MPS (e.g. M5 Ultra unified memory).
Uses Laya's exact soft cross-entropy objective, disables internal row-straddling calibration,
uses 64-token aligned padding + length-grouped shuffled micro-batches to prevent MPS Metal
buffer fragmentation, and fits post-hoc temperature scaling on an independent family-disjoint
calibration JSONL split (`data/calibration_v6.jsonl`).
"""
import argparse
import gc
import hashlib
import json
import math
import os
import platform
import random
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_epoch_batches(items, micro_batch: int, seed: int, window_batches: int = 16):
    """Shuffle items, length-group within local windows, then shuffle micro-batch order."""
    rng = random.Random(seed)
    shuffled = list(items)
    rng.shuffle(shuffled)
    window = micro_batch * window_batches
    batches = []
    for start in range(0, len(shuffled), window):
        chunk = shuffled[start : start + window]
        chunk.sort(key=lambda it: len(it["state_ids"]))
        for bstart in range(0, len(chunk), micro_batch):
            batches.append(chunk[bstart : bstart + micro_batch])
    rng.shuffle(batches)
    return batches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", required=True, type=Path)
    parser.add_argument("--calib-data", required=True, type=Path)
    parser.add_argument("--base-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--questions-core", required=True, type=Path)
    parser.add_argument("--questions-v6", required=True, type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--micro-batch", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--encoder-lr", type=float, default=2.5e-5)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20261026)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Output directory already exists and is non-empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    import torch
    import torch.nn.functional as F
    from laya.calibrate import fit_abstention_thresholds, fit_temperature_map
    from laya.common import collate_items
    from laya.train import (
        calibration_records,
        calibration_report,
        encode_item,
        evaluate_records,
        items_from_rows,
        load_checkpoint,
        read_jsonl,
        resolve_device,
        save_checkpoint,
        soft_ce_loss,
    )

    dev = resolve_device(args.device)
    model, tok, saved_cfg = load_checkpoint(str(args.base_dir.resolve()))
    max_len = saved_cfg.get("max_len", 1024)
    head_max_len = saved_cfg.get("head_max_len", 256)

    train_rows = read_jsonl(str(args.train_data.resolve()))
    train_items, train_skipped = items_from_rows(tok, train_rows, max_len, head_max_len, label_smoothing=0.0)
    if not train_items:
        raise ValueError("No training items loaded")

    use_cuda_amp = dev.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (use_cuda_amp and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    use_grad_ckpt = True
    if dev.type == "cuda":
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if vram_gb >= 22.0:
            use_grad_ckpt = False
    if use_grad_ckpt and hasattr(model.encoder, "gradient_checkpointing_enable"):
        model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.head_checkpointing = use_grad_ckpt
    model.to(dev).train()

    scaler = torch.amp.GradScaler("cuda") if (use_cuda_amp and amp_dtype == torch.float16) else None

    groups = [
        {"params": [p for n, p in model.named_parameters() if n.startswith("encoder.") and p.requires_grad], "lr": args.encoder_lr},
        {"params": [p for n, p in model.named_parameters() if not n.startswith("encoder.") and p.requires_grad], "lr": args.head_lr},
    ]
    params = [p for g in groups for p in g["params"]]
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)

    steps_per_epoch = math.ceil(len(train_items) / args.micro_batch)
    total_updates = math.ceil(steps_per_epoch / args.grad_accum) * args.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_updates, eta_min=args.min_lr)

    print(
        f"[train_v6] device={dev} | amp={amp_dtype if use_cuda_amp else 'fp32'} | grad_ckpt={use_grad_ckpt} | "
        f"items={len(train_items)} (skipped={train_skipped}) | "
        f"epochs={args.epochs} | mb={args.micro_batch}x{args.grad_accum} | updates={total_updates} | seed={args.seed}",
        flush=True,
    )

    torch.manual_seed(args.seed)
    t0 = time.perf_counter()
    epoch_losses = []

    for epoch in range(args.epochs):
        ep_start = time.perf_counter()
        batches = build_epoch_batches(train_items, args.micro_batch, args.seed + epoch)
        total_loss = 0.0
        n_steps = 0
        optimizer.zero_grad(set_to_none=True)

        for idx, raw_chunk in enumerate(batches):
            encoded = [encode_item(tok, it, max_len, head_max_len) for it in raw_chunk]
            batch = collate_items([encoded], tok.pad_token_id)
            if dev.type == "mps":
                # Align sequence lengths to 64-token buckets so Metal allocator reuses ~5 pools instead of 200+.
                seq_len = batch["input_ids"].shape[1]
                pad_to = ((seq_len + 63) // 64) * 64
                if pad_to > seq_len:
                    extra = pad_to - seq_len
                    batch["input_ids"] = F.pad(batch["input_ids"], (0, extra), value=tok.pad_token_id)
                    batch["attention_mask"] = F.pad(batch["attention_mask"], (0, extra), value=0)

            inp_ids = batch["input_ids"].to(dev)
            att_mask = batch["attention_mask"].to(dev)
            mpos = batch["marker_pos"].to(dev)
            mmask = batch["marker_mask"].to(dev)
            qtype = batch["qtype"].to(dev)
            target = batch["target"].to(dev)

            if use_cuda_amp:
                with torch.autocast("cuda", dtype=amp_dtype):
                    logits, _ = model(inp_ids, att_mask, mpos, mmask, qtype)
            else:
                logits, _ = model(inp_ids, att_mask, mpos, mmask, qtype)
            loss = soft_ce_loss(logits.float(), target, mmask)

            window_start = (n_steps // args.grad_accum) * args.grad_accum
            window_size = min(args.grad_accum, len(batches) - window_start)
            scaled = loss / window_size
            if scaler is not None:
                scaler.scale(scaled).backward()
            else:
                scaled.backward()
            n_steps += 1

            if n_steps % args.grad_accum == 0 or idx + 1 == len(batches):
                if scaler is not None:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            total_loss += float(loss.item())
            if n_steps % 100 == 0 or idx + 1 == len(batches):
                if dev.type == "mps":
                    torch.mps.synchronize()
                    mem_info = f" | mps={torch.mps.driver_allocated_memory()/1e9:.2f}GB"
                else:
                    mem_info = ""
                dt = time.perf_counter() - ep_start
                print(
                    f"epoch {epoch + 1}/{args.epochs} step {n_steps}/{len(batches)} "
                    f"loss={loss.item():.4f} avg={total_loss / n_steps:.4f} elapsed={dt:.1f}s{mem_info}",
                    flush=True,
                )

        mean_loss = total_loss / max(1, n_steps)
        epoch_losses.append(round(mean_loss, 6))
        print(f"[epoch {epoch + 1}/{args.epochs}] mean_loss={mean_loss:.4f} ({time.perf_counter() - ep_start:.1f}s)", flush=True)
        if dev.type == "mps":
            torch.mps.empty_cache()
        elif dev.type == "cuda":
            torch.cuda.empty_cache()

    train_seconds = time.perf_counter() - t0
    model.eval()
    del optimizer, scheduler
    gc.collect()
    if dev.type == "mps":
        torch.mps.empty_cache()
    elif dev.type == "cuda":
        torch.cuda.empty_cache()

    # Save weights immediately after training before calibration so a post-hoc error can never lose trained weights.
    saved_cfg["fine_tuned"] = True
    save_checkpoint(model, tok, saved_cfg, str(out_dir))
    shutil.copy2(args.questions_core, out_dir / "questions.json")
    shutil.copy2(args.questions_v6, out_dir / "questions_v6.json")

    # Post-hoc temperature scaling on independent family-disjoint calibration split
    print(f"[train_v6] fitting post-hoc temperature on {args.calib_data}", flush=True)
    calib_rows = read_jsonl(str(args.calib_data.resolve()))
    calib_items, calib_skipped = items_from_rows(tok, calib_rows, max_len, head_max_len, label_smoothing=0.0)
    records = calibration_records(model, tok, calib_items, dev, max_len, head_max_len, batch_size=16)

    before_cal = evaluate_records(records, temperature=[1.0, 1.0, 1.0])
    fitted = fit_temperature_map(records)
    after_cal = evaluate_records(
        records,
        temperature=fitted["temperature"],
        temperature_by_options=fitted["temperature_by_options"],
    )
    cal_rep = calibration_report(records, fitted["temperature"])
    abstain = fit_abstention_thresholds(
        records,
        temperature=fitted["temperature"],
        temperature_by_options=fitted["temperature_by_options"],
        target_error=0.1,
        min_bucket_n=10,
    )

    saved_cfg["temperature"] = fitted["temperature"]
    if fitted.get("temperature_by_options"):
        saved_cfg["temperature_by_options"] = fitted["temperature_by_options"]
    else:
        saved_cfg.pop("temperature_by_options", None)
    saved_cfg["fine_tuned"] = True
    saved_cfg["training"] = {
        "updates": total_updates,
        "epochs_completed": args.epochs,
        "train_seconds": round(train_seconds, 2),
        "device": str(dev),
        "platform": platform.platform(),
        "loss": "soft-ce",
        "micro_batch": args.micro_batch,
        "grad_accum": args.grad_accum,
        "encoder_lr": args.encoder_lr,
        "head_lr": args.head_lr,
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "seed": args.seed,
        "train_data_sha256": sha256_file(args.train_data),
        "calib_data_sha256": sha256_file(args.calib_data),
        "epoch_loss": epoch_losses,
        "laya_train_calibration": cal_rep,
        "abstention_thresholds": abstain,
        "train_report": {
            "eval_source": f"{args.calib_data.name} (independent family-disjoint split)",
            "eval_mode": "held_out",
            "is_held_out": True,
            "eval_items": len(records),
            "calibration": cal_rep,
            "abstention_thresholds": abstain,
            "before_calibration": before_cal,
            "after_calibration": after_cal,
        },
    }

    tmp_cfg = out_dir / "rl_agent_config.json.tmp"
    tmp_cfg.write_text(json.dumps(saved_cfg, indent=2) + "\n", encoding="utf-8")
    tmp_cfg.replace(out_dir / "rl_agent_config.json")

    model_sha = sha256_file(out_dir / "model.safetensors")
    summary = {
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(dev),
        "train_seconds": round(train_seconds, 2),
        "train_items": len(train_items),
        "epoch_loss": epoch_losses,
        "calib_items": len(records),
        "calib_skipped": calib_skipped,
        "temperature": fitted["temperature"],
        "temperature_by_options": fitted.get("temperature_by_options"),
        "before_calibration": before_cal,
        "after_calibration": after_cal,
        "abstention_thresholds": abstain,
        "model_safetensors_sha256": model_sha,
    }
    (out_dir / "v6_train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

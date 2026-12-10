# `wyt.si/task-router/` Sync Pack — Task Router v6

Prepared for owner review before publishing Task Router v6 weights or updating `https://wyt.si/task-router/` and `https://wyt.si/task-router/api/`. No live websites, DNS zones, or model endpoints were modified; live copy below was diffed against read-only HTTP snapshots of `https://wyt.si/task-router/` and `https://wyt.si/task-router/api/`.

> **Rollout gate note:** Task Router v6 (`pugport-laya-v6`) is trained strictly on synthetic data (unlike v5's 75 private real rows) and has been evaluated on the frozen 160-row 4-slice multilingual synthetic held-out eval, all synthetic regression splits, post-hoc calibration (in-sample on `calibration_v6.jsonl`), and FP32 ONNX parity. Real-traffic performance on the private 30-item sealed holdout (where published v4 scored `72.0%` and v5 scored `91.0%`) is pending and not yet proven above v5; run `training/evaluate.py` offline on the host that stores that sealed split (command below) before live production rollout.

---

## 1. Verified Metrics JSON

All numbers below come directly from the checked-in reports under [`eval/v6/`](eval/v6/) and the published v4/v5 aggregates in [`eval/REAL_TRAFFIC.md`](eval/REAL_TRAFFIC.md).

```json
{
  "model": {
    "version": "task-router-v6",
    "pugport_id": "pugport-laya-v6",
    "base_model": "convaiinnovations/laya-multilingual",
    "base_revision": "1720e3e3357cfe1e281542e223f8273b0890ca34",
    "encoder": "jhu-clsp/mmBERT-base",
    "parameters": 321908998,
    "laya_commit": "b9fe351ce81e2d974bca2bf219c1e4030c0a05ea",
    "model_safetensors_sha256": "a8d2094d9ea54f1a124c65f741826782d2eb97570a0c69d71c84476e709204d0",
    "huggingface_repo": "Waytrine/task-router",
    "huggingface_v6_revision": "a9814b527b7bd9f0f1fd082f9be36f7ba5fef3da",
    "huggingface_v6_tag": "v6",
    "huggingface_v4_tag": "v4",
    "huggingface_onnx_subdir": "onnx-fp32",
    "languages": ["zh", "en", "fr", "zh/en/fr code-switching"],
    "core_heads": 10,
    "optional_advisory_heads": ["orchestration", "schedule_intent"]
  },
  "training": {
    "hardware": "NVIDIA L4 (Google Colab Pro+)",
    "precision": "bfloat16",
    "epochs": 4,
    "seed": 20261026,
    "train_rows": 1259,
    "train_items": 13668,
    "train_seconds": 1039.13,
    "epoch_loss": [0.336867, 0.111777, 0.030531, 0.004098],
    "calibration_rows": 150,
    "calibration_items": 1680,
    "temperature": [3.141249418258667, 1.0, 1.0],
    "calibration_before_in_sample": { "ece": 0.0736, "loss": 0.5774, "brier": 0.1487, "accuracy": 0.9214 },
    "calibration_after_in_sample": { "ece": 0.0249, "loss": 0.2464, "brier": 0.1241, "accuracy": 0.9214 }
  },
  "eval_v6_slices_160_zero_overlap": {
    "data_sha256": "613ba816fa2eb254d484b475f3e37f1d2c443c72f3e455b90c239d07e5276372",
    "rows": 160,
    "families": 106,
    "majority_baseline_core10_pct": 74.62,
    "untuned_base": { "core10_mean_pct": 44.0, "core10_exact_pct": 0.0, "opt2_mean_pct": 54.69, "all12_mean_pct": 45.78 },
    "v4": {
      "core10_mean_pct": 90.0,
      "core10_exact_pct": 40.0,
      "opt2_mean_pct": 60.62,
      "all12_mean_pct": 85.1,
      "per_slice_core10_pct": {
        "everyday_general": 91.0,
        "french_codeswitch": 88.75,
        "pug_pack_vs_direct": 91.5,
        "bot_routine_intent": 88.75
      },
      "per_lang_core10_pct": { "en": 92.14, "zh": 91.43, "fr": 87.33, "cs": 90.62 }
    },
    "v6": {
      "core10_mean_pct": 96.31,
      "core10_exact_pct": 66.88,
      "opt2_mean_pct": 97.81,
      "all12_mean_pct": 96.56,
      "all12_exact_pct": 64.38,
      "per_slice_core10_pct": {
        "everyday_general": 96.0,
        "french_codeswitch": 96.75,
        "pug_pack_vs_direct": 97.25,
        "bot_routine_intent": 95.25
      },
      "per_lang_core10_pct": { "en": 96.9, "zh": 95.48, "fr": 96.33, "cs": 96.88 },
      "optional_heads_detail": {
        "orchestration": { "accuracy_pct": 97.5, "macro_f1": 0.971 },
        "schedule_intent": { "accuracy_pct": 98.12, "macro_f1": 0.957 }
      }
    }
  },
  "synthetic_regression": {
    "test_60": {
      "v4": { "mean_pct": 97.83, "exact_pct": 78.33 },
      "v6": { "mean_pct": 99.17, "exact_pct": 91.67 }
    },
    "blind_test_20": {
      "v4": { "mean_pct": 99.5, "exact_pct": 95.0 },
      "v6": { "mean_pct": 99.5, "exact_pct": 95.0 }
    },
    "validation_60": {
      "v6": { "mean_pct": 99.67, "exact_pct": 96.67 }
    }
  },
  "sealed_real_traffic_30": {
    "v4_published_mean_pct": 72.0,
    "v5_published_mean_pct": 91.0,
    "v6_status": "pending_offline_eval_on_private_sealed_host"
  },
  "runtime_and_onnx_apple_m5_ultra": {
    "pytorch_mps_fp32": {
      "short_10h_p50_ms": 38.83,
      "short_10h_p95_ms": 40.17,
      "medium_10h_p50_ms": 64.38,
      "medium_10h_p95_ms": 71.86,
      "test_60_10h_p50_ms": 44.02,
      "test_60_10h_p95_ms": 53.45,
      "eval_160_12h_p50_ms": 56.33,
      "eval_160_12h_p95_ms": 69.49
    },
    "onnx_fp32_cpu": {
      "bundle_mib": 1263.3,
      "combined_core10_agreement_pct": 100.0,
      "eval_all12_agreement_pct": 100.0,
      "passes_99_5_gate": true,
      "short_10h_p50_ms_range": [259.9, 327.36],
      "short_10h_p95_ms_range": [280.6, 334.82],
      "test_60_10h_p50_ms": 368.38,
      "eval_160_12h_p50_ms": 460.49
    },
    "onnx_int8_per_tensor_cpu": {
      "bundle_mib": 915.0,
      "combined_core10_agreement_pct": 99.318,
      "eval_all12_agreement_pct": 99.115,
      "passes_99_5_gate": false,
      "short_10h_p50_ms_range": [278.6, 338.03],
      "short_10h_p95_ms_range": [286.9, 347.29]
    },
    "onnx_coreml_note": "MLProgram fails dynamic-axis init on mmBERT-base; default NeuralNetwork runs 2.6x-7x slower than CPUExecutionProvider (816 ms p50 / 2,672 ms p95 short 10-head). Default macOS ONNX provider is CPUExecutionProvider."
  }
}
```

---

## 2. Exact Copy Diff for `https://wyt.si/task-router/`

### Page 1: `https://wyt.si/task-router/` (Case Study)

```diff
--- a/wyt.si/task-router/ (live snapshot)
+++ b/wyt.si/task-router/ (proposed v6 update, after sealed-30 offline check)
@@ Hero metadata @@
-Training data   Chinese and English
-Status          v4 in production; v5 evaluated, rolling out next
+Training data   Chinese, English, French, and ZH/EN/FR code-switching (v6)
+Status          v4 in production; v5 evaluated on private real traffic; v6 evaluated on multilingual 4-slice benchmark & ONNX (pending sealed-30 check)

@@ Ten decisions, one pass @@
 Task Router reads a bounded state of five parts: the message, recent context, quoted
 reference text, attachment metadata (kind, name and type, never the contents) and the
 candidate executors. It answers ten single-choice questions in one forward pass.
+Task Router v6 keeps all ten core heads unchanged (100% drop-in compatible) and adds
+two optional advisory heads (`orchestration`: direct / single_agent / swarm;
+`schedule_intent`: none / once / recurring) queried via `questions_v6.json`. Both are
+advisory only and never auto-enable Pug Pack, widen permissions, or create schedules.

@@ Held-out synthetic test, 60 rows @@
 | v4 | 720 | 97.8% | 78.3% |
+| v6 | 1,259 | 99.2% | 91.7% |

+@@ New section: Multilingual 4-slice eval & ONNX runtime (v6) @@
+A frozen 160-row, 4-slice multilingual held-out eval (zero family overlap with training)
+tests everyday general tasks, French and ZH/EN/FR code-switching, Pug Pack vs direct
+reply, and bot/routine scheduling. Core-10 mean accuracy rose from 90.0% (v4) to 96.3%
+(v6), all-10 exact match from 40.0% to 66.9%, French Core-10 from 87.3% to 96.3%
+(+9.0 pp), and the two optional heads reached 97.8% (up from 60.6% zero-shot). Post-hoc
+temperature scaling (T = 3.141 on 150 family-disjoint calibration rows) lowered
+calibration ECE from 0.0736 to 0.0249.
+
+FP32 ONNX matches PyTorch on 100.0% of 2,200 Core-10 and 1,920 All-12 decisions. On
+Apple M5 Ultra, PyTorch MPS FP32 runs at 38.8 ms p50 / 40.2 ms p95 (short 10-head) and
+56.3 ms p50 / 69.5 ms p95 (160-row 12-head eval); PyTorch-free FP32 ONNX on CPU runs at
+260–327 ms p50 (short 10-head).

@@ Next @@
-Roll out v5, trained and evaluated. Then run inference on the device itself.
+Score v6 on the private 30-item sealed real-traffic holdout, then ship on-device
+inference (PyTorch MPS on Apple Silicon; manifest-verified FP32 ONNX across desktop
+platforms).
```

### Page 2: `https://wyt.si/task-router/api/` (API Reference)

```diff
--- a/wyt.si/task-router/api/ (live snapshot)
+++ b/wyt.si/task-router/api/ (proposed v6 update — matches service/app.py)
@@ Response fields @@
-modelVersion   Checkpoint name. pugport-laya-v4 is the internal name of Task Router v4.
+modelVersion   Checkpoint name (`pugport-laya-v4` for Task Router v4; `pugport-laya-v6` for Task Router v6).
 device         mps or cpu.
 raw.answers    One object per head: type: "choice", the choice, and probabilities over every option.
+               Note: PugPort's local on-device worker additionally supports manifest-verified
+               ONNX Runtime (`onnx:cpu`, `onnx:coreml`, `onnx:dml`, `onnx:cuda`) and optional
+               v6 advisory heads (`orchestration`, `schedule_intent`) when queried with
+               `questions_v6.json`. Do not serve 12-head v6 responses on the legacy cloud
+               `/v1/judge` endpoint used by ≤0.0.40 clients without versioned routing.

@@ Design decisions -> Strict in, packed to fit @@
 A state longer than the model's token budget is packed field by field, keeping both ends
 of the message and the tail of the context, and raw.usage says what was cut.
+Packing caches per-field token counts and runs under a dedicated tokenizer lock outside
+the inference lock so CPU tokenization does not serialize behind an active model pass.
```

---

## 3. Model Card Updates Summary

Updated in [`MODEL_CARD.md`](MODEL_CARD.md) and [`eval/README.md`](eval/README.md):

- Added `task-router-v6` (`pugport-laya-v6`, `model.safetensors` SHA-256 `a8d2094d9ea54f1a124c65f741826782d2eb97570a0c69d71c84476e709204d0`) metadata, ZH/EN/FR/code-switching coverage, and optional advisory heads (`orchestration`, `schedule_intent`).
- Documented `data/train_v6.jsonl` (1,259 rows / 13,668 items), `data/calibration_v6.jsonl` (150 rows / 1,680 items, `T = 3.141`, calibration ECE `0.0736 -> 0.0249`), and `data/eval_v6_slices.jsonl` (160 rows, 106 families, SHA-256 `613ba816...`).
- Added full v4 vs v6 comparison tables across all 4 slices, all 4 languages, all 12 heads, and the v4 synthetic regression splits (`test.jsonl`, `blind_test_v4.jsonl`, `validation.jsonl`).
- Added empirical Apple M5 Ultra latency & ONNX parity results (`eval/v6/v6_onnx_benchmark.json`), including the honest `CoreMLExecutionProvider` dynamic-shape caveat and why FP32 ONNX (100.0% agreement) is recommended over per-tensor dynamic QInt8 (99.318%).

---

## 4. Trilingual Release Summary Snippets (`en`, `zh-CN`, `fr`)

### English (`en`)

**Task Router v6: multilingual routing and two advisory heads, core contract unchanged**

Task Router v6 is a 322M-parameter mmBERT-base classifier fine-tuned from `convaiinnovations/laya-multilingual@1720e3e` on 1,259 synthetic Chinese, English, French, and code-switching rows, with 150 family-disjoint rows reserved for calibration. All 10 core routing heads remain schema-compatible with v4, and two optional advisory heads are new: `orchestration` (`direct` / `single_agent` / `swarm`) and `schedule_intent` (`none` / `once` / `recurring`). They are advice only and never widen permissions, auto-enable Pug Pack, or create schedules.

- **Held-out multilingual synthetic eval** (4 slices, 160 rows, zero family overlap with training): Core-10 mean accuracy rose from 90.0% (v4) to 96.3%, and exact 10-head match rose from 40.0% to 66.9%. French Core-10 rose from 87.3% to 96.3% (+9.0 pp). The 2 optional heads reached 97.8%, up from 60.6% zero-shot.
- **No synthetic regressions:** the 60-row test rose from 97.8% to 99.2% (exact match 78.3% to 91.7%), and the 20-row blind set held at 99.5%. Post-hoc temperature scaling (T = 3.141) lowered in-sample calibration ECE on `calibration_v6.jsonl` from 0.0736 to 0.0249.
- **Sealed real-traffic holdout pending:** v6 is trained on synthetic data only (unlike v5's 75 private real rows) and has not yet been scored on the private 30-item sealed real-traffic holdout (v4: 72.0%, v5: 91.0%). That offline check is required before rollout.
- **Runtime:** FP32 ONNX agrees with PyTorch on 100.0% of 2,200 Core-10 and 1,920 All-12 decisions. On Apple M5 Ultra, PyTorch MPS FP32 runs at 38.8 ms p50 / 40.2 ms p95 (short request, 10-head) and 56.3 ms p50 / 69.5 ms p95 (160-row 12-head eval); PyTorch-free FP32 ONNX on CPU runs at 260–327 ms p50 (short request, 10-head).

### 简体中文 (`zh-CN`)

**Task Router v6：多语言扩展与两个建议头，核心路由契约不变**

Task Router v6 是一个 322M 参数的 mmBERT-base 分类器，基于 `convaiinnovations/laya-multilingual@1720e3e` 微调，仅使用 1,259 条中文、英文、法文及语码混用合成样本训练，并独立划分 150 条与训练集按 family 隔离的样本用于校准。10 个核心路由头与 v4 保持契约兼容；同时新增两个可选建议头：`orchestration`（`direct` / `single_agent` / `swarm`）和 `schedule_intent`（`none` / `once` / `recurring`）。二者仅提供建议，绝不扩大权限、不会自动开启 Pug Pack，也不会创建定时任务。

- **多语言合成留出评测**（4 个切片，160 条样本，与训练集零 family 重叠）：Core-10 平均准确率从 90.0%（v4）提升至 96.3%，10 头完全一致率从 40.0% 提升至 66.9%；法语 Core-10 平均准确率从 87.3% 提升至 96.3%（+9.0 个百分点）；2 个可选头达到 97.8%（零样本基线 60.6%）。
- **合成回归集无退化**：60 条测试集从 97.8% 升至 99.2%（完全一致率从 78.3% 升至 91.7%），20 条盲测集保持 99.5%；事后温度缩放（T = 3.141）将 `calibration_v6.jsonl` 上的样本内校准 ECE 从 0.0736 降至 0.0249。
- **封存真实流量集待离线评分**：v6 仅在合成数据上训练（不同于包含 75 条私有真实样本的 v5），私有的 30 条封存真实流量留出集（v4：72.0%，v5：91.0%）尚未对 v6 评分，需在存放该封存集的主机上完成离线评测后再上线。
- **运行时表现**：FP32 ONNX 在 2,200 个 Core-10 决策与 1,920 个 All-12 决策上与 PyTorch 达成 100.0% 一致。在 Apple M5 Ultra 上，PyTorch MPS FP32 短请求 10 头延迟为 p50 38.8 ms / p95 40.2 ms（160 条 12 头评测 p50 56.3 ms / p95 69.5 ms）；不依赖 PyTorch 的 FP32 ONNX CPU 短请求 10 头 p50 为 260–327 ms。

### Français (`fr`)

**Task Router v6 : routage multilingue et deux têtes consultatives, contrat principal inchangé**

Task Router v6 est un classifieur mmBERT-base de 322 M de paramètres, affiné à partir de `convaiinnovations/laya-multilingual@1720e3e` sur 1 259 lignes synthétiques en chinois, anglais, français et alternance codique, avec 150 lignes disjointes par famille réservées à la calibration. Les 10 têtes de routage principales restent compatibles avec le schéma v4. Deux têtes consultatives optionnelles s'y ajoutent : `orchestration` (`direct` / `single_agent` / `swarm`) et `schedule_intent` (`none` / `once` / `recurring`). Elles fournissent uniquement des recommandations et n'élargissent jamais les permissions, n'activent pas Pug Pack automatiquement et ne créent aucune planification.

- **Évaluation multilingue synthétique réservée** (4 tranches, 160 lignes, aucun recouvrement de famille avec l'entraînement) : la précision moyenne Core-10 passe de 90,0 % (v4) à 96,3 %, et la correspondance exacte des 10 têtes de 40,0 % à 66,9 %. Le Core-10 en français passe de 87,3 % à 96,3 % (+9,0 points). Les 2 têtes optionnelles atteignent 97,8 %, contre 60,6 % en zero-shot.
- **Aucune régression synthétique** : le test de 60 lignes passe de 97,8 % à 99,2 % (correspondance exacte de 78,3 % à 91,7 %) et le jeu à l'aveugle de 20 lignes se maintient à 99,5 %. La mise à l'échelle de température a posteriori (T = 3,141) ramène l'ECE de calibration (mesuré sur `calibration_v6.jsonl`) de 0,0736 à 0,0249.
- **Jeu scellé de trafic réel en attente** : entraîné uniquement sur des données synthétiques (contrairement à v5 et ses 75 requêtes réelles privées), v6 n'a pas encore été évalué sur le jeu privé scellé de 30 requêtes réelles (v4 : 72,0 %, v5 : 91,0 %). Cette évaluation hors ligne est requise avant toute mise en production.
- **Exécution** : l'ONNX FP32 concorde à 100,0 % avec PyTorch sur 2 200 décisions Core-10 et 1 920 décisions All-12. Sur Apple M5 Ultra, PyTorch MPS FP32 atteint 38,8 ms p50 / 40,2 ms p95 (requête courte, 10 têtes) et 56,3 ms p50 / 69,5 ms p95 (évaluation 160 lignes, 12 têtes) ; l'ONNX FP32 sur CPU sans PyTorch tourne à 260–327 ms p50 (requête courte, 10 têtes).

---

## 5. Offline Sealed-30 Verification Command (Before Live Rollout)

Run on the host holding the private 30-item sealed real-traffic holdout:

```sh
python training/evaluate.py run /path/to/sealed_real_30.jsonl \
  --model-dir /path/to/task-router-v6-checkpoint \
  --out runs/v6-sealed-real-30 \
  --train-data data/train_v6.jsonl \
  --device mps   # or cuda / cpu
```

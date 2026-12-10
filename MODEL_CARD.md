# Model card: Task Router

Task Router is a 322M-parameter multi-head classifier that answers ten routing questions about one request to a multi-agent assistant, in one forward pass. This card covers what it is for, how it is built and trained, how it scores on synthetic and real requests, and where it falls short. For the service that runs it, see [`service/API.md`](service/API.md).

**Contents:** [Model details](#model-details) · [Intended use](#intended-use) · [Architecture](#architecture) · [Training data](#training-data) · [Training procedure](#training-procedure) · [Evaluation](#evaluation) · [Limitations and risks](#limitations-and-risks) · [License and attribution](#license-and-attribution)

## Model details

- **Name:** Task Router (versions v1-v6). Production runs v4; v5 is evaluated on private real traffic; v6 expands multilingual coverage (ZH/EN/FR/code-switching), everyday/Pug Pack/bot intents, post-hoc calibration, and ONNX Runtime deployment.
- **Type:** a multi-head classifier that answers ten core single-choice routing questions (plus two optional advisory v6 heads: `orchestration` and `schedule_intent`) about one user request, in one forward pass.
- **Built with:** the [Laya framework](https://github.com/NandhaKishorM/laya) (commit `b9fe351ce81e2d974bca2bf219c1e4030c0a05ea`), fine-tuned from [`convaiinnovations/laya-multilingual`](https://huggingface.co/convaiinnovations/laya-multilingual) (revision `1720e3e3357cfe1e281542e223f8273b0890ca34`), whose encoder is [`jhu-clsp/mmBERT-base`](https://huggingface.co/jhu-clsp/mmBERT-base).
- **Languages:** v1-v5: Chinese and English; v6: Chinese, English, French, and ZH/EN/FR code-switching.
- **Developer:** Waytrine.
- **Weights:** published on Hugging Face at [`Waytrine/task-router`](https://huggingface.co/Waytrine/task-router) (Apache-2.0): `main` and tag `v6` (`a9814b527b7bd9f0f1fd082f9be36f7ba5fef3da`) hold **v6** (`pugport-laya-v6`, `model.safetensors` SHA-256 `a8d2094d9ea54f1a124c65f741826782d2eb97570a0c69d71c84476e709204d0`, plus verified 100%-parity FP32 ONNX under `onnx-fp32/`); tag `v4` (`1cb2b9a7cd56111ab9f8755454ab9c567fb867da`) preserves **v4**. v5 is not published because its training data includes private real requests. v6 is trained strictly on synthetic data in [`data/`](data/) (unlike v5's 75 private real rows) and is evaluated across the 4-slice multilingual synthetic benchmark and synthetic regression sets; offline scoring on the private 30-item sealed real-traffic holdout is pending and v6 is not yet proven above v5 (`91.0%`) on real traffic.

## Intended use

Task Router reads a request to a multi-agent assistant and returns routing features: what kind of task it is, how hard it is, and which capabilities it needs. It is the routing classifier in [PugPort](https://pugport.com), a multi-agent desktop app, where:

- `difficulty` picks the model tier and effort;
- `task_type` picks the routing category;
- `project_access`, `run_commands`, `browser_use` and `media_output` decide whether a message gets a direct reply or becomes a task.

The output is advice. It never grants a permission: explicit user pins, approved rules, quotas, budgets and read-only limits always win, conflicts are recorded and the advice is dropped. When the service misses its deadline or errors, the app falls back to rule-based routing.

**Out of scope:** choosing a specific account or model ID; authorising tools, file writes or spending; auto-enabling multi-agent Pug Pack or creating background schedules from optional v6 hints; understanding attachment contents (it sees attachment kind, name and MIME type only); languages outside Chinese, English and French; use as a general-purpose text classifier without retraining on the target label conventions.

## Architecture

The encoder is `jhu-clsp/mmBERT-base` (ModernBERT architecture: 22 layers, hidden size 768, 12 attention heads, vocabulary 256,000).

| Part | Parameters |
|---|---:|
| Encoder | 306,939,648 |
| Decision heads | 14,175,744 |
| Scorer | 592,897 |
| Action head | 198,402 |
| **Total** (counted from the v4 safetensors header) | **321,908,998 (322M)** |

Weights are stored in FP16 (614 MiB) and served in FP32.

**Input** is a bounded state of five parts: the message, recent context, quoted reference text, attachment metadata (kind, name, MIME type; never contents) and the candidate executors. The token limit is 1024; the service packs long input to fit, keeping both ends of the message.

**Output**, ten heads, each a probability distribution over its labels:

| Head | Labels |
|---|---|
| `task_type` (10) | conversation, coding, research, writing, translation, data_analysis, media, automation, mixed, unclear |
| `difficulty` (4) | simple, standard, complex, unclear |
| `web_search`, `document_read`, `run_commands`, `browser_use` | yes, no, unclear |
| `input_modality` (6) | text, image, audio, video, mixed, unclear |
| `media_output` (9) | none, image_create, image_edit, speech, music, video_generate, video_render, mixed, unclear |
| `project_access` (4) | none, read, write, unclear |
| `executor_intent` (6) | none, assign, exclude, reassign, mention_only, unclear |

Optional v6 advisory heads (queried via [`data/questions_v6.json`](data/questions_v6.json); querying [`data/questions.json`](data/questions.json) keeps v6 100% drop-in compatible with the ten-head contract):

| Optional v6 head | Labels | Policy note |
|---|---|---|
| `orchestration` (3) | direct, single_agent, swarm | Advice only; never auto-enables Pug Pack or widens delegation limits |
| `schedule_intent` (3) | none, once, recurring | Advice only; never creates background jobs or timers |

## Training data

- **v1-v4:** the synthetic dataset `pugport-routing-synthetic-v1` in [`data/`](data/): bilingual Chinese/English requests written by an AI assistant and reviewed by a second agent. 200 scenarios x 2 languages = 400 base rows in 169 families, split by family with zero cross-split overlap (train 240 / validation 60 / calibration 40 / test 60). Training rows per round: v1 240, v2 400, v3 520, v4 720.
- **v5:** the v4 synthetic rows plus 75 reviewed real requests from the author's own PugPort usage (35 more for development). These real rows are private and not published. Credentials are redacted by pattern before storage and file paths are removed before anything is sent. Labels were assigned blind by AI agents with spot checks.
- **v6:** the v4 synthetic rows (720) plus 539 new multilingual ZH/EN/FR/code-switching synthetic rows covering everyday general tasks, French & code-switching, Pug Pack multi-step vs direct reply, and bot/routine scheduling (`data/train_v6.jsonl`: 1,259 rows / 13,668 Laya items; `data/calibration_v6.jsonl`: 150 family-disjoint rows / 1,680 items). Rebuilt deterministically by [`training/build_v6_dataset.py`](training/build_v6_dataset.py) with verified SHA-256 manifests (`data/manifest_v6.json`, `data/manifest_v6_eval.json`) and zero family, group, exact-message, or 4-gram Jaccard (>=0.55) overlap against any evaluation split (`tests/test_dataset_v6.py`).

## Training procedure

| Setting | Value |
|---|---|
| Loss | soft cross-entropy |
| Epochs | 4 |
| Batch | 8 x gradient accumulation 2 |
| Learning rate | encoder 2.5e-5, heads 1e-4 |
| Weight decay / gradient clip | 0.01 / 1.0 |
| Encoder | not frozen |
| Precision | bf16 mixed precision |
| Hardware | v1-v4: Google Colab GPU. v5 & v6: NVIDIA L4 (`bfloat16`; v6 1,039.1 s / ~17.3 min, seed `20261026`). |

- v4 has post-hoc temperature scaling fitted on a separate 60-row calibration split (T = 3.51; expected calibration error 0.040 to 0.015, measured on that same split, so it is not an independent estimate).
- v6 has post-hoc temperature scaling fitted on the 150-row family-disjoint `data/calibration_v6.jsonl` split (1,680 items; T = 3.141; in-sample calibration ECE reduced from `0.0736` to `0.0249`, NLL `0.5774` to `0.2464`, Brier `0.1487` to `0.1241`, accuracy unchanged at `92.14%`; measured on that same calibration split, so it is not an independent held-out calibration estimate).

The notebook and scripts in [`training/`](training/) reproduce both v1-v4 rounds and v6 (`training/train_v6.py`, `training/evaluate_slices.py`).

## Evaluation

Mean accuracy over the ten heads; "exact" = all ten heads right on a row. Details: [`eval/README.md`](eval/README.md) and [`eval/REAL_TRAFFIC.md`](eval/REAL_TRAFFIC.md).

### Synthetic held-out test (60 rows)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/synthetic-curve-dark.svg">
  <img src="docs/assets/synthetic-curve-light.svg" width="640" alt="Mean accuracy on the 60-row synthetic test by training rows: base 44.0% (0 rows), v1 79.8% (240), v2 83.7% (400), v3 96.2% (520), v4 97.8% (720). The same v4 scored 72.0% on 30 sealed real requests.">
</picture>

| Model | Mean | Exact |
|---|---:|---:|
| Untuned base | 44.0% | 0% |
| v1 (240 rows) | 79.8% | 21.7% |
| v2 (400 rows) | 83.7% | 31.7% |
| v3 (520 rows) | 96.2% | 70.0% |
| v4 (720 rows) | 97.8% | 78.3% |
| v6 (1,259 rows, ZH/EN/FR/CS) | 99.2% | 91.7% |

v4 on an independent 24-item synthetic set frozen before inference: 93.3% (224/240 decisions). On the 20-row blind regression set (`data/blind_test_v4.jsonl`), v6 holds 99.5% mean / 95.0% exact (matching v4 on the same split), and scores 99.7% mean / 96.7% exact on `data/validation.jsonl`.

### Multilingual 4-slice held-out eval (160 rows, zero family overlap)

Frozen in [`data/eval_v6_slices.jsonl`](data/eval_v6_slices.jsonl) (40 rows per slice, 106 families, blind-reviewed, SHA-256 `613ba816fa2eb254d484b475f3e37f1d2c443c72f3e455b90c239d07e5276372`). Reports in [`eval/v6/`](eval/v6/).

| Model | Core-10 mean | Core-10 exact | Everyday | French/CS | Pug Pack vs direct | Bot/routine | French Core-10 | Optional 2 heads | All-12 mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Untuned base (`1720e3e`) | 44.0% | 0.0% | 42.5% | 46.8% | 37.0% | 49.8% | 43.8% | 54.7% | 45.8% |
| v4 (720 rows, ZH/EN) | 90.0% | 40.0% | 91.0% | 88.8% | 91.5% | 88.8% | 87.3% | 60.6% (zero-shot) | 85.1% |
| **v6 (1,259 rows, ZH/EN/FR/CS)** | **96.3%** | **66.9%** | **96.0%** | **96.8%** | **97.3%** | **95.3%** | **96.3%** | **97.8%** | **96.6%** |

Every single one of the 12 heads improved in both accuracy and macro-F1 from v4 to v6 (largest Core-10 gains: `task_type` 75.0% → 91.9%, `web_search` 85.6% → 98.1%, `project_access` 86.3% → 98.8%, `run_commands` 93.8% → 99.4%, `difficulty` 75.6% → 80.0%). Optional heads: `orchestration` 97.5% (macro-F1 0.971), `schedule_intent` 98.1% (macro-F1 0.957).

### Sealed real-traffic holdout (30 items, 300 decisions)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/sealed-per-head-dark.svg">
  <img src="docs/assets/sealed-per-head-light.svg" width="880" alt="Per-head accuracy on 30 sealed real requests, v4 to v5, ordered by gain: project_access 26.7% to 96.7%, run_commands 40.0% to 96.7%, difficulty 33.3% to 80.0%, executor_intent 73.3% to 80.0%, task_type 86.7% to 93.3%, document_read 70.0% to 73.3%; media_output 100%, web_search, input_modality and browser_use 96.7% unchanged. Mean 72.0% to 91.0%.">
</picture>

| Model | Mean | difficulty | project_access | run_commands |
|---|---:|---:|---:|---:|
| v4 | 72.0% | 33.3% | 26.7% | 40.0% |
| v5, best of three variants | 91.0% | 80.0% | 96.7% | 96.7% |

The other two v5 variants scored 89.3% and 90.3%. On the same 30 items and schema: fine-tuned Intern-Decision-0.8B 93.0%, H2O-Lightning-4B with LoRA 94.0%, elephant-1 9B zero-shot 90.3%, fine-tuned GLiNER2.5-multi 83.0%.

### Latency and ONNX verification

- **v4 reference:** Median on Apple silicon (MPS, FP32): 37 ms short / 68 ms medium / 140 ms long. On an RTX 4060 laptop GPU: warm median 82 ms, p95 107 ms (73 calls).
- **v6 on Apple M5 Ultra (macOS, full report [`eval/v6/v6_onnx_benchmark.json`](eval/v6/v6_onnx_benchmark.json)):**
  - **PyTorch MPS FP32:** short 10-head **38.8 ms p50 / 40.2 ms p95** (12-head: 46.1 / 47.7 ms); medium 10-head **64.4 / 71.9 ms**; `test.jsonl` (60 rows, 10-head) **44.0 / 53.5 ms**; `eval_v6_slices.jsonl` (160 rows, 12-head) **56.3 / 69.5 ms**; long 10-head 162.1 / 168.8 ms.
  - **FP32 ONNX (`laya.onnx`, 1,263 MiB, `CPUExecutionProvider`):** **100.000% agreement** with PyTorch MPS FP32 across 2,200 Core-10 decisions (`eval_v6_slices` + `test.jsonl`) and 1,920 All-12 decisions (`eval_v6_slices`); short 10-head 260–327 ms p50 (281–335 ms p95), `test.jsonl` 368 ms p50, `eval_v6_slices` 460 ms p50.
  - **Dynamic per-tensor QInt8 ONNX (`laya.onnx`, 915 MiB, `CPUExecutionProvider`):** 99.318% Core-10 agreement (2,185/2,200; 100.0% on `test.jsonl`, 99.06% on `eval_v6_slices`), slightly below the 99.5% parity gate and slightly slower than FP32 on Apple Silicon CPU (279–338 ms p50 short 10-head). **FP32 ONNX is recommended for ONNX deployment.**
  - **CoreML caveat:** On Apple Silicon, ONNX Runtime `CoreMLExecutionProvider` (`ModelFormat=MLProgram`) fails initialization on dynamic axes of `mmBERT-base`, and default `NeuralNetwork` runs 2.6x–7x slower than CPU (816 ms p50 / 2,672 ms p95 short 10-head) due to dynamic-shape subgraph partitioning. On macOS, use PyTorch MPS FP32 when PyTorch is available, or ONNX `CPUExecutionProvider` for PyTorch-free ONNX deployment. Windows `DirectML`/`CUDA` ONNX requires verification on a Windows host.

## Limitations and risks

- **Small real-traffic evaluation.** 30 sealed items; one item moves a head by 3.3 points. 26 of them are coding requests and none asks for media output.
- **Synthetic-to-real gap.** v4 scored 97.8% on synthetic test and 72.0% on real requests. The synthetic data under-represented long coding work that needs project write access and commands; v4 underrated the difficulty of real work (on 154 historical production judgments, its difficulty agreed with reviewers 24.0% of the time).
- **Reused and template-similar synthetic sets.** The synthetic test split was reused across rounds and some later training rows are close rewrites of evaluation rows, so v3/v4 synthetic scores are regression numbers.
- **Agent labels.** Labels were written or assigned by AI agents with review and spot checks, not by human annotators.
- **One user's traffic.** The real requests come from one author's use of one app.
- **Confidence.** Raw confidences are high even on wrong answers; the v4 temperature was fitted and measured on the same small split. Do not use a confidence threshold as the only safeguard.
- **Not compared end to end** with an LLM judge or with PugPort's rule-based router.

## License and attribution

- This repository: MIT License ([`LICENSE`](LICENSE)). Upstream work is credited in [`ATTRIBUTION.md`](ATTRIBUTION.md).
- Laya framework: Apache License 2.0.
- Base model `convaiinnovations/laya-multilingual`: Apache License 2.0. Encoder `jhu-clsp/mmBERT-base`: MIT License. The published v4 weights are a derivative of the base model and are released under Apache-2.0.

See [`ATTRIBUTION.md`](ATTRIBUTION.md).

<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/ytw-logo-simple-mono-white-transparent.svg">
    <img src="docs/assets/ytw-logo-simple-mono-black-transparent.svg" width="40" height="40" alt="Waytrine mark">
  </picture>
  Task Router
</h1>

**A 322M-parameter classifier and inference API that reads a request to an AI agent system and answers ten routing questions in one forward pass: what kind of task it is, how hard it is, and which tools it needs.** It routes requests in production in [PugPort](https://pugport.com), a multi-agent desktop app. A [Waytrine](https://wyt.si) project.

<a href="https://huggingface.co/Waytrine/task-router"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Waytrine%2Ftask--router-ffd21e" alt="Model weights on Hugging Face: Waytrine/task-router"></a> <a href="LICENSE"><img src="https://img.shields.io/badge/code-MIT-blue" alt="Code license: MIT"></a> <a href="https://huggingface.co/Waytrine/task-router"><img src="https://img.shields.io/badge/weights-Apache--2.0-blue" alt="Weights license: Apache-2.0"></a>

**[Model weights](https://huggingface.co/Waytrine/task-router)** · **[Case study](https://wyt.si/task-router/)** · **[API reference](https://wyt.si/task-router/api/)** · **[Model card](MODEL_CARD.md)** · **[Model & eval card](#model--eval-card)** · **[Code map](#code-map)**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/headline-dark.svg">
  <img src="docs/assets/headline-light.svg" width="880" alt="Sealed real requests: 72.0% to 91.0% (v4 to v5, mean of ten heads). Synthetic test set: 44.0% to 97.8% (untuned base to v4). 322M parameters, ten heads in one pass. 37 ms median latency on short requests, Apple silicon.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/sealed-per-head-dark.svg">
  <img src="docs/assets/sealed-per-head-light.svg" width="880" alt="Per-head accuracy on 30 sealed real requests, v4 to v5, ordered by gain: project_access 26.7% to 96.7%, run_commands 40.0% to 96.7%, difficulty 33.3% to 80.0%, executor_intent 73.3% to 80.0%, task_type 86.7% to 93.3%, document_read 70.0% to 73.3%; media_output 100%, web_search, input_modality and browser_use 96.7% unchanged. Mean 72.0% to 91.0%.">
</picture>

v4 was trained on synthetic data only and scored 97.8% on the synthetic test, but 72.0% on real requests: it underrated how hard real coding work is and missed when a request needs project write access and commands. Adding 75 reviewed real rows (v5) fixed exactly those heads. The sealed set is 30 real requests, one per task group, frozen before v5 training and scored once. On the same 30 items, v5 is 2-3 points behind fine-tuned models 2.5x and 12x its size and ahead of a 9B model used zero-shot ([details](eval/REAL_TRAFFIC.md)). Production runs v4; v5 is evaluated and rolling out next.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/request-flow-dark.svg">
  <img src="docs/assets/request-flow-light.svg" width="880" alt="PugPort sends a five-part request state to POST /v1/judge. The service runs one inference at a time with a queue of 8, and the encoder answers ten heads in one pass. PugPort uses difficulty for model tier and effort, task_type for the routing category, and project_access, run_commands, browser_use and media_output to decide between a reply and a task. A missed deadline or an error falls back to rule-based routing. A policy layer of user pins, approved rules, quotas, budgets and read-only limits always wins.">
</picture>

- **Input** is a bounded state of five parts: the message, recent context, quoted reference text, attachment metadata (kind, name, MIME type; never contents) and the candidate executors.
- **Output** is one label per head, with probabilities. Four heads describe the task (`task_type`, `difficulty`, `input_modality`, `media_output`), four the tools it needs (`web_search`, `document_read`, `run_commands`, `browser_use`), and two its scope (`project_access`, `executor_intent`). Every label is listed in the [model card](MODEL_CARD.md#architecture).
- **The answers are advice.** They can never widen a permission: explicit user pins, approved rules, quotas, budgets and read-only limits always win, and a conflict is recorded and the advice dropped.
- **The client never waits on it.** PugPort calls with a deadline, falls back to rule-based routing on a miss or error, backs off for 30 s after an error, and pins the model version and the SHA-256 of the weights that every response reports.

Fine-tuned with the [Laya](https://github.com/NandhaKishorM/laya) framework from `convaiinnovations/laya-multilingual` (encoder `jhu-clsp/mmBERT-base`). Chinese and English. The service design (single-flight queue, stale-job dropping, logs without request bodies) is explained in the [API reference](service/API.md#design-decisions).

## Model & eval card

The short version of the [model card](MODEL_CARD.md) and [evaluation notes](eval/README.md). Every number below is copied from [`eval/synthetic/v4_test_report.json`](eval/synthetic/v4_test_report.json) or [`eval/REAL_TRAFFIC.md`](eval/REAL_TRAFFIC.md).

| | |
|---|---|
| **Model** | `jhu-clsp/mmBERT-base` encoder (ModernBERT, 22 layers, hidden size 768), fine-tuned with Laya from `convaiinnovations/laya-multilingual`. 321,908,998 parameters (322M), counted from the v4 weights. |
| **Heads** | Ten single-choice questions answered in one encoder pass. Task: `task_type` (10 labels), `difficulty` (4), `input_modality` (6), `media_output` (9). Tools: `web_search`, `document_read`, `run_commands`, `browser_use` (yes / no / unclear). Scope: `project_access` (4), `executor_intent` (6). |
| **Training loss** | Soft cross-entropy (Laya `loss="soft-ce"`). Each (request, question) pair is one decision, scored only over that question's own labels; the loss is the mean over all decisions in a batch. 4 epochs, encoder not frozen, encoder LR 2.5e-5, head LR 1e-4. Full settings: [training configuration](training/README.md#recorded-training-configuration-v1-v4). |
| **Evaluation metrics** | Per-head accuracy, per-head macro-F1 over the labels present in the evaluated set, exact match (all ten heads right), and a majority-class baseline taken from the training labels and scored by the same code. Missing or invalid answers count as wrong. Code: [`score()`](training/evaluate.py#L24) and [`majority_predictions()`](training/evaluate.py#L57). |
| **Data** | v1-v4: synthetic bilingual rows (400 base rows in 169 families; family-grouped splits; up to 720 training rows). v5: v4 rows plus 75 reviewed real requests (private). Sealed holdout: 30 real requests, frozen with a SHA-256 manifest before v5 training and scored once. |
| **Serving** | Advice only; PugPort's policy layer always wins. Median 37 ms on short requests (Apple silicon, MPS, FP32); RTX 4060 laptop: median 82 ms, p95 107 ms. One inference at a time, queue of 8, waits over 2.5 s dropped, 30 requests per minute per client. |
| **In production** | v4. v5 is evaluated, not yet rolled out, and its weights are not published. |

Per head. The synthetic test has 60 rows; the sealed real set has 30 (one item = 3.3 points per head).

| Head | Labels | Synthetic test, majority: acc / macro-F1 | Synthetic test, v4: acc / macro-F1 | Sealed real, majority: acc | Sealed real, v4: acc | Sealed real, v5: acc |
|---|---:|---:|---:|---:|---:|---:|
| `task_type` | 10 | 30.0% / 0.05 | 98.3% / 0.96 | 86.7% | 86.7% | 93.3% |
| `difficulty` | 4 | 33.3% / 0.12 | 90.0% / 0.93 | 23.3% | 33.3% | 80.0% |
| `web_search` | 3 | 80.0% / 0.30 | 100.0% / 1.00 | 90.0% | 96.7% | 96.7% |
| `input_modality` | 6 | 76.7% / 0.14 | 100.0% / 1.00 | 96.7% | 96.7% | 96.7% |
| `document_read` | 3 | 86.7% / 0.31 | 100.0% / 1.00 | 66.7% | 70.0% | 73.3% |
| `media_output` | 9 | 66.7% / 0.09 | 100.0% / 1.00 | 100.0% | 100.0% | 100.0% |
| `project_access` | 4 | 70.0% / 0.21 | 96.7% / 0.93 | 10.0% | 26.7% | 96.7% |
| `run_commands` | 3 | 80.0% / 0.30 | 100.0% / 1.00 | 26.7% | 40.0% | 96.7% |
| `browser_use` | 3 | 86.7% / 0.31 | 100.0% / 1.00 | 96.7% | 96.7% | 96.7% |
| `executor_intent` | 6 | 86.7% / 0.19 | 93.3% / 0.59 | 80.0% | 73.3% | 80.0% |
| **Mean of ten** | | **69.7% / 0.20** | **97.8% / 0.94** | **67.7%** | **72.0%** | **91.0%** |
| **Exact (all ten right)** | | | **78.3%** | | **3.3%** | **40.0%** |

How to read it:

- **Accuracy alone hides rare labels.** `executor_intent` is 93.3% accurate on the synthetic test but its macro-F1 is 0.59: the rare labels (`assign`, `exclude`, `reassign`, `mention_only`, two rows each) carry the errors.
- **The synthetic test is a regression number.** It was reused across rounds; v4's 72.0% on real requests is the honest score for v4.
- **v5 fixed the heads that failed on real traffic** (`difficulty`, `project_access`, `run_commands`) with 75 reviewed real rows, and kept the synthetic scores (97.8% on the same test).
- **Not known from this repository:** macro-F1 on the sealed real set (only accuracy aggregates are published; per-item results stay private), human-label agreement, and end-to-end routing outcomes against an LLM judge or PugPort's rule-based router.

## Try it in two minutes

Python 3.11+ and the standard library only: no torch, no weights, no GPU.

```sh
git clone https://github.com/Waytrine/task-router.git
cd task-router
python -m unittest discover -s tests            # dataset integrity, scoring, service and API contract
python training/build_dataset.py --out runs/rebuild    # rebuilds the v1 splits byte for byte
python training/evaluate.py compare eval/synthetic/v3_test_report.json \
  eval/synthetic/v4_test_report.json --out runs/v3-vs-v4.md   # per-head table from the published reports
```

The service tests run the real ASGI app against a fake model, so they cover the queue, limits, error codes and log privacy without weights. Anything that runs the model needs a checkpoint. **Task Router v4 is on [Hugging Face](https://huggingface.co/Waytrine/task-router)** (v5 is not published: it was trained with private real requests):

| To do this | You need |
|---|---|
| Run the tests, rebuild the dataset, compare reports | Python standard library |
| Score a checkpoint with `training/evaluate.py run` | `laya` and a local checkpoint; the public base model works |
| Run the inference service | `laya` and a complete local checkpoint with the same ten questions |

<details>
<summary><b>Score the public base model on the synthetic test set</b></summary>

```sh
python -m pip install -r requirements.txt     # Laya at the pinned training commit
python -c "from huggingface_hub import snapshot_download as d; d('convaiinnovations/laya-multilingual', \
  revision='1720e3e3357cfe1e281542e223f8273b0890ca34', local_dir='models/base')"
python training/evaluate.py run data/test.jsonl --model-dir models/base --out runs/base-test \
  --train-data data/train_v4.jsonl --device cuda     # or cpu / mps
```

`runs/base-test/report.json` holds per-head accuracy, macro F1, per-label recall, per-language accuracy and a majority-class baseline; `mistakes.csv` lists every wrong answer. To train your own checkpoint, use [`training/task_router_colab.ipynb`](training/task_router_colab.ipynb).

</details>

<details>
<summary><b>Run the service with a checkpoint</b></summary>

```sh
python -m pip install -r service/requirements.txt
TASK_ROUTER_CHECKPOINT=/path/to/checkpoint TASK_ROUTER_DEVICE=cpu python service/app.py
curl http://127.0.0.1:8787/v1/judge -H 'Content-Type: application/json' --data \
  '{"state": {"message": "Translate hello to French.", "recent_context": "", "reference_text": "",
              "attachments": [], "candidate_executors": []}}'
```

Deployment, limits and privacy: [`service/README.md`](service/README.md). Contract: [`service/openapi.yaml`](service/openapi.yaml).

</details>

## Code map

| Question | Where to look |
|---|---|
| What are the ten questions and their labels? | [`data/questions.json`](data/questions.json) (wording and criteria the model reads); [`CHOICES` in `service/contract.py`](service/contract.py#L9) (the label sets the API accepts) |
| What reaches the model, and how is long input cut to fit? | [`valid_state()`](service/contract.py#L27) checks the five-part state; [`pack_state()`](service/contract.py#L44) fits it into the token budget and keeps both ends of the message |
| How is the model served without blocking the caller? | [`TaskRouterApp`](service/app.py#L187): [`_admit()`](service/app.py#L276) (one running plus a queue of 8, else 503), [`_run_queue()`](service/app.py#L237) (drops jobs that waited more than [`MAX_QUEUE_WAIT_SECONDS`](service/app.py#L43)), [`_rate_check()`](service/app.py#L296) (30 per rolling minute per client) |
| Which model version answered? | [`MODEL_VERSION`](service/app.py#L40), returned in every response with the weights' SHA-256 so the client can pin both |
| What is the training loss and configuration? | [`training/task_router_colab.ipynb`](training/task_router_colab.ipynb) (training cell: `loss="soft-ce"`); recorded values in [`training/README.md`](training/README.md#recorded-training-configuration-v1-v4) |
| How is a checkpoint scored? | [`score()`](training/evaluate.py#L24): per-head accuracy, macro-F1, exact match, per-language; [`majority_predictions()`](training/evaluate.py#L57): the baseline |
| How are evaluation rows kept out of training? | [`split_records()`](training/build_dataset.py#L74) splits by scenario family; [`test_no_family_group_or_message_crosses_from_training_into_evaluation`](tests/test_dataset.py#L60) checks every published file |
| Where are the published numbers? | [`eval/synthetic/`](eval/synthetic/) (per-round reports and mistake files), [`eval/REAL_TRAFFIC.md`](eval/REAL_TRAFFIC.md) (sealed real set and open-model comparison) |
| How does PugPort use the answers? | In the PugPort repository: [`laya-runtime.ts`](https://github.com/pugport/pugport/blob/main/src/server/laya-runtime.ts) (calls with a deadline, falls back to rules on any miss or error, 30 s cooldown, pins the model version and weight hash), [`laya-policy.ts`](https://github.com/pugport/pugport/blob/main/src/server/laya-policy.ts) (`layaPolicy()`: advice can never widen a permission; conflicts are recorded and the advice dropped), [`LAYA-ROUTING.md`](https://github.com/pugport/pugport/blob/main/docs/LAYA-ROUTING.md) |
| Tests | [`tests/`](tests/): 50 standard-library tests for the dataset, scoring, contract, service and docs (`python -m unittest discover -s tests`) |

Folders: [`MODEL_CARD.md`](MODEL_CARD.md) (architecture, labels, training, evaluation, limits) · [`data/`](data/) (synthetic dataset, splits, hashes, provenance, [label guide](data/LABEL_GUIDE.md)) · [`training/`](training/) · [`eval/`](eval/) · [`service/`](service/) ([API reference](service/API.md), [OpenAPI](service/openapi.yaml), deploy examples) · [`tests/`](tests/)

## Limits

- **The real-traffic holdout is small.** 30 sealed items; one item moves a head by 3.3 points. 26 of the 30 are coding requests and none asks for media output.
- **One user's traffic, agent labels.** The real requests come from the author's own use of PugPort and were labelled blind by AI agents with spot checks (69 cross-checked), not by human annotators.
- **The synthetic scores are regression numbers.** The 60-row synthetic test was reused across rounds and some later training rows are close rewrites of evaluation rows. The 72.0% v4 scored on real requests is the more honest measure of v4.
- **Label agreement only.** Task Router has not been compared end to end with an LLM judge or with PugPort's rule-based router.
- **Confidence is not a safeguard.** Raw confidences are high even on wrong answers.

How the splits, baselines and sealed set were built: [`eval/README.md`](eval/README.md).

## Attribution and license

Built on the [Laya framework](https://github.com/NandhaKishorM/laya) by Convai Innovations (Apache-2.0), the base model [`convaiinnovations/laya-multilingual`](https://huggingface.co/convaiinnovations/laya-multilingual) and the [`jhu-clsp/mmBERT-base`](https://huggingface.co/jhu-clsp/mmBERT-base) encoder. Task Router is an independent project, not a fork of Laya. The v4 weights are published on [Hugging Face](https://huggingface.co/Waytrine/task-router) under Apache-2.0, as a derivative of the Apache-2.0 base model; see [`ATTRIBUTION.md`](ATTRIBUTION.md).

The code in this repository is licensed under the [MIT License](LICENSE); the weights on Hugging Face under Apache-2.0.

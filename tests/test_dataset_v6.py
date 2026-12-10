"""Task Router v6 dataset integrity, anti-leakage, and slice-scoring tests (stdlib only)."""
import hashlib
import json
import re
import sys
import unicodedata
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "training"))
from evaluate_slices import CORE_HEADS, score_slices  # noqa: E402

STATE_KEYS = {"message", "recent_context", "reference_text", "attachments", "candidate_executors"}
FORBIDDEN = [
    re.compile(r"[A-Za-z0-9._%+-]+@(?:gmail|yahoo|outlook|hotmail|icloud)\.com|[A-Za-z0-9._%+-]+@[a-z0-9.-]+\.edu", re.I),
    re.compile(r"/Users/|C:\\\\Users\\\\|/home/[a-z]", re.I),
    re.compile(r"sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|AIza[A-Za-z0-9_-]{20,}"),
]


def norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def read_jsonl(name: str):
    return [json.loads(line) for line in (DATA / f"{name}.jsonl").read_text(encoding="utf-8-sig").splitlines() if line.strip()]


class V6DatasetTest(unittest.TestCase):
    def test_v6_manifests_match_bytes(self):
        for mname in ("manifest_v6_eval.json", "manifest_v6.json"):
            manifest = json.loads((DATA / mname).read_text(encoding="utf-8"))
            for rel, expected in manifest["sha256"].items():
                with self.subTest(manifest=mname, path=rel):
                    self.assertEqual(hashlib.sha256((ROOT / rel).read_bytes()).hexdigest(), expected)

    def test_ten_core_heads_unchanged_and_two_optional_heads_valid(self):
        q10 = json.loads((DATA / "questions.json").read_text(encoding="utf-8"))
        q12 = json.loads((DATA / "questions_v6.json").read_text(encoding="utf-8"))
        self.assertEqual(list(q10.keys()), CORE_HEADS)
        for head in CORE_HEADS:
            self.assertEqual(q12[head], q10[head], f"Core head {head} mutated in questions_v6.json")
        self.assertEqual(set(q12.keys()) - set(q10.keys()), {"orchestration", "schedule_intent"})
        self.assertEqual(set(q12["orchestration"]["criteria"].keys()), {"direct", "single_agent", "swarm"})
        self.assertEqual(set(q12["schedule_intent"]["criteria"].keys()), {"none", "once", "recurring"})

    def test_eval_v6_slices_structure_and_coverage(self):
        rows = read_jsonl("eval_v6_slices")
        self.assertEqual(len(rows), 160)
        slices = {}
        for row in rows:
            self.assertEqual(set(row["state"]), STATE_KEYS)
            self.assertIn(row["language"], {"zh", "en", "fr", "cs"})
            slices[row["slice"]] = slices.get(row["slice"], 0) + 1
        self.assertEqual(
            slices,
            {
                "everyday_general": 40,
                "french_codeswitch": 40,
                "pug_pack_vs_direct": 40,
                "bot_routine_intent": 40,
            },
        )

    def test_zero_overlap_between_train_v6_and_all_eval_and_calib_splits(self):
        train_v6 = read_jsonl("train_v6")
        train_fams = {r["family_id"] for r in train_v6}
        train_groups = {r["group_id"] for r in train_v6}
        train_msgs = {norm(r["state"]["message"]) for r in train_v6}

        for eval_name in ("validation", "calibration", "calibration_v4", "calibration_v6", "test", "blind_test_v4", "eval_v6_slices"):
            held = read_jsonl(eval_name)
            with self.subTest(eval=eval_name):
                self.assertFalse(train_fams & {r["family_id"] for r in held})
                self.assertFalse(train_groups & {r["group_id"] for r in held})
                self.assertFalse(train_msgs & {norm(r["state"]["message"]) for r in held})

    def test_no_secrets_personal_emails_or_paths_in_v6_data(self):
        paths = [DATA / "eval_v6_slices.jsonl", DATA / "train_v6.jsonl", DATA / "calibration_v6.jsonl"]
        paths.extend(sorted((DATA / "source" / "v6").glob("*.json")))
        for path in paths:
            text = path.read_text(encoding="utf-8")
            for pat in FORBIDDEN:
                with self.subTest(path=path.name, pattern=pat.pattern):
                    self.assertIsNone(pat.search(text))

    def test_score_slices_separates_core10_and_optional_heads(self):
        q12 = json.loads((DATA / "questions_v6.json").read_text(encoding="utf-8"))
        base_exp = {
            "task_type": "conversation", "difficulty": "simple", "web_search": "no",
            "input_modality": "text", "document_read": "no", "media_output": "none",
            "project_access": "none", "run_commands": "no", "browser_use": "no",
            "executor_intent": "none", "orchestration": "direct", "schedule_intent": "none",
        }
        gold = [
            {"id": "a", "slice": "s1", "language": "fr", "questions": q12, "expected": base_exp},
            {"id": "b", "slice": "s2", "language": "zh", "questions": q12, "expected": {**base_exp, "schedule_intent": "recurring"}},
        ]
        preds = [
            {"id": "a", "predicted": dict(base_exp)},
            {"id": "b", "predicted": {**base_exp, "schedule_intent": "none"}},
        ]
        rep = score_slices(gold, preds)
        self.assertEqual(rep["core_10"]["mean_head_accuracy"], 1.0)
        self.assertEqual(rep["optional_heads"]["heads"]["schedule_intent"]["accuracy"], 0.5)
        self.assertEqual(set(rep["slices"]), {"s1", "s2"})


if __name__ == "__main__":
    unittest.main()

"""Build and verify Task Router v6 multilingual training and calibration datasets.

Standard library only; no torch, no Laya, no network.
Reads v4's committed `data/train_v4.jsonl` and `data/calibration_v4.jsonl` plus
`data/source/v6/*.json`, enforces strict zero-leakage (family, group, exact message,
and character 4-gram similarity checks against every held-out eval split including
`data/eval_v6_slices.jsonl`), and emits `data/train_v6.jsonl`, `data/calibration_v6.jsonl`,
and `data/manifest_v6.json`.
"""
import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SOURCE_V6 = DATA / "source" / "v6"

TRAIN_BATCHES = [
    "everyday_zh_en",
    "everyday_fr",
    "french_coding_tools",
    "codeswitch_multilingual",
    "pug_pack_everyday",
    "pug_pack_coding_complex",
    "bots_recurring",
    "bots_once_and_negatives",
    "rare_labels_and_contrasts",
]
CALIB_BATCHES = ["calibration_v6_new"]

FORBIDDEN_PATTERNS = [
    re.compile(r"[A-Za-z0-9._%+-]+@(?:gmail|yahoo|outlook|hotmail|icloud)\.com|[A-Za-z0-9._%+-]+@[a-z0-9.-]+\.edu", re.I),
    re.compile(r"/Users/|C:\\\\Users\\\\|/home/[a-z]", re.I),
    re.compile(r"sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|AIza[A-Za-z0-9_-]{20,}"),
]

STATE_KEYS = {"message", "recent_context", "reference_text", "attachments", "candidate_executors"}


def norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def char_ngrams(text: str, n: int = 4) -> set:
    s = norm(text)
    if len(s) < n:
        return {s} if s else set()
    return {s[i : i + n] for i in range(len(s) - n + 1)}


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / (len(a) + len(b) - inter)


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def sha256_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_v6_row(row, questions_v6):
    for key in ("id", "group_id", "family_id", "language", "tags", "state", "expected"):
        if key not in row:
            raise ValueError(f"Row missing {key}: {row.get('id')}")
    if row["language"] not in ("zh", "en", "fr", "cs"):
        raise ValueError(f"Invalid language {row['language']} on {row['id']}")
    st = row["state"]
    if set(st) != STATE_KEYS:
        raise ValueError(f"Invalid state keys on {row['id']}: {set(st)}")
    for k in ("message", "recent_context", "reference_text"):
        if not isinstance(st[k], str):
            raise ValueError(f"state.{k} not str on {row['id']}")
    if not st["message"].strip():
        raise ValueError(f"Empty message on {row['id']}")
    for att in st["attachments"]:
        if not isinstance(att, dict) or not ({"kind", "name"} <= set(att)) or not (set(att) <= {"kind", "name", "mime_type"}):
            raise ValueError(f"Invalid attachment on {row['id']}: {att}")
    exp = row["expected"]
    if set(exp) != set(questions_v6):
        raise ValueError(f"Invalid expected heads on {row['id']}: {set(exp) ^ set(questions_v6)}")
    for head, label in exp.items():
        if label not in questions_v6[head]["criteria"]:
            raise ValueError(f"Invalid label {head}={label} on {row['id']}")
    blob = json.dumps(row, ensure_ascii=False)
    for pat in FORBIDDEN_PATTERNS:
        if pat.search(blob):
            raise ValueError(f"Forbidden pattern {pat.pattern} found in {row['id']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-data", type=Path, default=DATA)
    parser.add_argument("--max-ngram-jaccard", type=float, default=0.55)
    args = parser.parse_args()

    questions_v6 = json.loads((DATA / "questions_v6.json").read_text(encoding="utf-8"))

    # Collect all held-out eval rows (v1-v4 + frozen v6 eval slices)
    eval_files = ["validation.jsonl", "test.jsonl", "blind_test_v4.jsonl", "eval_v6_slices.jsonl"]
    eval_fams, eval_groups, eval_msgs, eval_grams = set(), set(), set(), []
    for fn in eval_files:
        for r in read_jsonl(DATA / fn):
            eval_fams.add(r["family_id"])
            eval_groups.add(r["group_id"])
            m = norm(r["state"]["message"])
            eval_msgs.add(m)
            eval_grams.append((r["id"], fn, char_ngrams(m)))

    calib_v4 = read_jsonl(DATA / "calibration_v4.jsonl")
    train_v4 = read_jsonl(DATA / "train_v4.jsonl")
    calib_v4_fams = {r["family_id"] for r in calib_v4}
    calib_v4_groups = {r["group_id"] for r in calib_v4}
    calib_v4_msgs = {norm(r["state"]["message"]) for r in calib_v4}

    new_train_rows = []
    new_calib_rows = []
    seen_ids = {r["id"] for r in train_v4} | {r["id"] for r in calib_v4}
    seen_msgs = {norm(r["state"]["message"]) for r in train_v4} | calib_v4_msgs
    dropped_similar = []

    def ingest(batch_name, split_name, target_list, extra_forbidden_fams, extra_forbidden_groups, extra_forbidden_msgs):
        src = SOURCE_V6 / f"{batch_name}.json"
        raw = json.loads(src.read_text(encoding="utf-8"))
        for r in raw:
            validate_v6_row(r, questions_v6)
            if r["id"] in seen_ids:
                raise ValueError(f"Duplicate id {r['id']}")
            m = norm(r["state"]["message"])
            if r["family_id"] in eval_fams or r["group_id"] in eval_groups or m in eval_msgs:
                raise ValueError(f"Eval leakage in {batch_name}/{r['id']}")
            if r["family_id"] in extra_forbidden_fams or r["group_id"] in extra_forbidden_groups or m in extra_forbidden_msgs:
                raise ValueError(f"Cross-split train/calib leakage in {batch_name}/{r['id']}")
            if m in seen_msgs:
                dropped_similar.append((r["id"], "duplicate_within_v6", 1.0))
                continue
            grams = char_ngrams(m)
            worst_sim, worst_ref = 0.0, ""
            for eid, efn, egrams in eval_grams:
                sim = jaccard(grams, egrams)
                if sim > worst_sim:
                    worst_sim, worst_ref = sim, f"{efn}:{eid}"
            if worst_sim >= args.max_ngram_jaccard:
                dropped_similar.append((r["id"], worst_ref, round(worst_sim, 3)))
                continue
            seen_ids.add(r["id"])
            seen_msgs.add(m)
            target_list.append({
                "id": r["id"],
                "group_id": r["group_id"],
                "family_id": r["family_id"],
                "category": r.get("category", batch_name),
                "language": r["language"],
                "tags": r["tags"],
                "split": split_name,
                "state": r["state"],
                "questions": questions_v6,
                "expected": r["expected"],
            })

    train_v4_fams = {r["family_id"] for r in train_v4}
    train_v4_groups = {r["group_id"] for r in train_v4}
    train_v4_msgs = {norm(r["state"]["message"]) for r in train_v4}

    # Ingest calibration first so train cannot share any family/group/message with calibration,
    # and new calibration rows cannot overlap with train_v4 either.
    for b in CALIB_BATCHES:
        ingest(b, "calibration_v6", new_calib_rows, train_v4_fams, train_v4_groups, train_v4_msgs)

    new_calib_fams = calib_v4_fams | {r["family_id"] for r in new_calib_rows}
    new_calib_groups = calib_v4_groups | {r["group_id"] for r in new_calib_rows}
    new_calib_msgs = calib_v4_msgs | {norm(r["state"]["message"]) for r in new_calib_rows}

    for b in TRAIN_BATCHES:
        ingest(b, "train_v6", new_train_rows, new_calib_fams, new_calib_groups, new_calib_msgs)

    # Combine with v4 splits (preserving v4's 10-head rows untouched)
    train_v6 = train_v4 + new_train_rows
    calib_v6 = calib_v4 + new_calib_rows

    # Enforce zero overlap across full merged train_v6 + calib_v6 against all eval splits
    # and enforce zero train_v6 <-> calib_v6 family/group/message overlap.
    eval_v6_rows = read_jsonl(DATA / "eval_v6_slices.jsonl")
    eval_v6_fams = {r["family_id"] for r in eval_v6_rows}
    eval_v6_groups = {r["group_id"] for r in eval_v6_rows}
    eval_v6_msgs = {norm(r["state"]["message"]) for r in eval_v6_rows}
    eval_v6_grams = [(r["id"], char_ngrams(norm(r["state"]["message"]))) for r in eval_v6_rows]
    for label, subset in [("train_v6", train_v6), ("calibration_v6", calib_v6)]:
        for r in subset:
            m = norm(r["state"]["message"])
            if r["family_id"] in eval_fams or r["group_id"] in eval_groups or m in eval_msgs:
                raise ValueError(f"Merged {label} overlaps held-out eval at {r['id']}")
            if r["family_id"] in eval_v6_fams or r["group_id"] in eval_v6_groups or m in eval_v6_msgs:
                raise ValueError(f"Merged {label} overlaps eval_v6_slices at {r['id']}")
            g = char_ngrams(m)
            for eid, eg in eval_v6_grams:
                if jaccard(g, eg) >= args.max_ngram_jaccard:
                    raise ValueError(f"Merged {label}/{r['id']} exceeds Jaccard threshold vs eval_v6_slices/{eid}")
    train_all_fams = {r["family_id"] for r in train_v6}
    train_all_groups = {r["group_id"] for r in train_v6}
    train_all_msgs = {norm(r["state"]["message"]) for r in train_v6}
    for r in calib_v6:
        if r["family_id"] in train_all_fams or r["group_id"] in train_all_groups or norm(r["state"]["message"]) in train_all_msgs:
            raise ValueError(f"Merged calibration_v6/{r['id']} overlaps merged train_v6")

    out_dir = args.out_data
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, subset in [("train_v6.jsonl", train_v6), ("calibration_v6.jsonl", calib_v6)]:
        with (out_dir / fname).open("w", encoding="utf-8", newline="\n") as f:
            for row in subset:
                f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    eval_manifest = json.loads((DATA / "manifest_v6_eval.json").read_text(encoding="utf-8"))
    manifest = {
        "dataset_version": "pugport-routing-synthetic-v6",
        "base_v4_train_rows": len(train_v4),
        "new_v6_train_rows": len(new_train_rows),
        "total_train_v6_rows": len(train_v6),
        "base_v4_calib_rows": len(calib_v4),
        "new_v6_calib_rows": len(new_calib_rows),
        "total_calib_v6_rows": len(calib_v6),
        "eval_v6_slices_rows": eval_manifest["rows"],
        "dropped_near_duplicates": dropped_similar,
        "train_v6_languages": dict(Counter(r["language"] for r in train_v6)),
        "calib_v6_languages": dict(Counter(r["language"] for r in calib_v6)),
        "new_train_head_distributions": {
            h: dict(Counter(r["expected"][h] for r in new_train_rows)) for h in questions_v6
        },
        "sha256": {
            "data/questions_v6.json": sha256_bytes(DATA / "questions_v6.json"),
            "data/eval_v6_slices.jsonl": sha256_bytes(DATA / "eval_v6_slices.jsonl"),
            "data/train_v6.jsonl": sha256_bytes(out_dir / "train_v6.jsonl"),
            "data/calibration_v6.jsonl": sha256_bytes(out_dir / "calibration_v6.jsonl"),
        },
    }
    (out_dir / "manifest_v6.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "train_v6_rows": len(train_v6),
        "new_train_rows": len(new_train_rows),
        "calib_v6_rows": len(calib_v6),
        "new_calib_rows": len(new_calib_rows),
        "dropped_near_duplicates": len(dropped_similar),
        "train_langs": manifest["train_v6_languages"],
        "calib_langs": manifest["calib_v6_languages"],
    }, indent=2))


if __name__ == "__main__":
    main()

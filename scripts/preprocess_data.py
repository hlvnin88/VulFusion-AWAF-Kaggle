#!/usr/bin/env python
import os
import argparse
import hashlib
import csv
from tqdm import tqdm
from src.utils import load_jsonl, write_jsonl, ensure_dir


def norm_lang(x):
    l = str(x or "unknown").lower().strip()
    if l in {"cpp", "c++", "cc", "cxx"}:
        return "cpp"
    if l == "c":
        return "c"
    return l


def process(rows):
    out, seen, conflicts = {}, {}, set()
    for r in tqdm(rows,desc='Preprocess samples'):
        code = str(r.get("code", "")).strip()
        if len(code) < 10:
            continue
        lang = norm_lang(r.get("language"))
        if lang not in {"c", "cpp"}:
            continue
        label = 1 if int(r.get("label", 0)) > 0 else 0
        h = hashlib.md5((lang + "::" + code).encode("utf-8")).hexdigest()
        if h in seen and seen[h] != label:
            conflicts.add(h)
        seen[h] = label
        out[h] = {"code": code, "label": label, "language": lang}
    print(f"Conflicting duplicate groups removed: {len(conflicts)}")
    return [r for h,r in out.items() if h not in conflicts]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/raw")
    ap.add_argument("--out_dir", default="data/processed")
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()

    ensure_dir(args.out_dir)
    counts = {}
    stats = []
    for name in ["juliet", "bigvul", "nvd"]:
        p = os.path.join(args.data_dir, f"{name}.jsonl")
        if not os.path.exists(p):
            print(f"[WARN] missing {p}")
            counts[name] = 0
            continue
        rows = process(load_jsonl(p))
        write_jsonl(os.path.join(args.out_dir, f"{name}.jsonl"), rows)
        counts[name] = len(rows)
        pos = sum(r["label"] == 1 for r in rows)
        stats.append([{"juliet":"Juliet", "bigvul":"Big-Vul", "nvd":"SecVulEval (NVD substitute)"}[name], pos, len(rows)-pos, len(rows)])
        print(f"[OK] {name}: {len(rows)}")

    if args.strict and any(v == 0 for v in counts.values()):
        raise SystemExit("[ERROR] empty processed datasets")
    ensure_dir("outputs")
    with open("outputs/table_2.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Dataset", "Vulnerable", "Non-vulnerable", "Total Samples"])
        w.writerows(stats)


if __name__ == "__main__":
    main()
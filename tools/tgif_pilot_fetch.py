"""Fetch the Phase-2 TGIF PILOT subset (reproducible, category-based).

    .venv\\Scripts\\python.exe tools\\tgif_pilot_fetch.py [--out data/tgif] [--splits training testing]

For each split: all masks; the FIRST category of each edited folder
(sd2-sp, sd2-fr, ps-sp, sdxl-fr) as it appears in the tar; then the originals of exactly
those categories. Every variant and both splits are covered while keeping disk use small.
"""
from __future__ import annotations
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from ai_detection_module.data.tgif_fetch import fetch, categories_in   # noqa: E402

EDITED = ["sd2-sp", "sd2-fr", "ps-sp", "sdxl-fr"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/tgif")
    ap.add_argument("--splits", nargs="+", default=["testing", "training"])
    a = ap.parse_args()
    plan = {}
    for split in ["training", "validation", "testing"]:
        if not categories_in(a.out, "masks", split):
            fetch(a.out, "masks", split)
    for split in a.splits:
        cats = set()
        for f in EDITED:
            if not categories_in(a.out, f, split):
                fetch(a.out, f, split, first_n_categories=1)
            cats |= set(categories_in(a.out, f, split))
        need = sorted(cats - set(categories_in(a.out, "orig", split)))
        if need:
            fetch(a.out, "orig", split, categories=need)
        plan[split] = {f: categories_in(a.out, f, split) for f in ["orig"] + EDITED}
    print(json.dumps(plan, indent=1))
    json.dump(plan, open(os.path.join(a.out, "_fetchlog", "pilot_plan.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

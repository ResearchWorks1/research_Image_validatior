"""Download a seeded sample of the SuSy TEST split (real COCO photos + 5 generators)
for out-of-distribution evaluation. Reads only the needed members from the remote
6 GB test.zip via HTTP range requests (no full download).

    .venv\\Scripts\\python.exe tools\\fetch_susy_sample.py [--real 300] [--per-gen 60]

Output (kept separate from CIFAKE):
    data/external/susy_test/real/coco/*.jpg
    data/external/susy_test/ai/<generator>/*
    data/external/susy_test/manifest.csv   (file, label, source, width, height, format)

Dataset: HPAI-BSC/SuSy-Dataset (https://huggingface.co/datasets/HPAI-BSC/SuSy-Dataset).
Licences differ per source (COCO CC BY 4.0, dalle-3-images MIT, diffusiondb CC0,
realisticSDXL OpenRAIL-M, midjourney images belong to their creators) -> research
evaluation only; do not redistribute.
"""
from __future__ import annotations
import argparse
import csv
import io
import os
import zipfile

import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "data", "external", "susy_test")
IMG_EXT = (".jpg", ".jpeg", ".png", ".webp")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", type=int, default=300)
    ap.add_argument("--per-gen", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    try:
        import truststore
        truststore.inject_into_ssl()          # this network intercepts TLS; use Windows trust store
    except ImportError:
        pass
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    f = fs.open("datasets/HPAI-BSC/SuSy-Dataset/data/test.zip", "rb", block_size=1 << 20)
    z = zipfile.ZipFile(f)
    by_src = {}
    for i in z.infolist():
        parts = i.filename.split("/")
        if len(parts) == 3 and parts[2].lower().endswith(IMG_EXT):
            by_src.setdefault(parts[1], []).append(i)
    rng = np.random.default_rng(a.seed)
    rows = []
    for src in sorted(by_src):
        items = sorted(by_src[src], key=lambda i: i.filename)
        real = src == "coco"
        n = min(a.real if real else a.per_gen, len(items))
        pick = [items[j] for j in sorted(rng.choice(len(items), n, replace=False))]
        d = os.path.join(OUT, "real" if real else "ai", src)
        os.makedirs(d, exist_ok=True)
        for k, info in enumerate(pick):
            data = z.read(info)
            name = os.path.basename(info.filename)          # never trust archive paths
            p = os.path.join(d, name)
            with open(p, "wb") as g:
                g.write(data)
            im = Image.open(io.BytesIO(data))
            rows.append({"file": os.path.relpath(p, OUT), "label": 0 if real else 1, "source": src,
                         "width": im.width, "height": im.height, "format": im.format})
            print(f"\r{src:20s} {k + 1}/{n}", end="", flush=True)
        print()
    with open(os.path.join(OUT, "manifest.csv"), "w", newline="") as g:
        w = csv.DictWriter(g, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", len(rows), "images to", OUT)


if __name__ == "__main__":
    main()

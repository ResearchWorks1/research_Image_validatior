"""Class F (fully AI-generated) from OpenSDI_train `entire/sd15`, with photo-id isolation, source verification
and same-source class A.

Source facts (Colab run 1 + local check, 2026-11-20):
  * entire/real = COCO train2017 photos (pixel-identical by id); entire/fake = SD1.5 images whose id is the
    COCO photo they were prompted from. Group id = coco:<id>, so a fake and its source photo share a group.
  * 4,888 of these COCO ids also occur in OpenSDI_test, which is a HELD-OUT test -> excluded here.

Pipeline:
  1. candidates(): paired ids (fake AND real exist) minus every held-out group, with per-reason exclusion counts.
  2. split_of(): stable hash of the group -> training / validation / testing_candidate. The F test part is a
     *candidate*: it is not added to the frozen test split without approval.
  3. fetch(): stream only the train shards holding entire rows, one row group at a time; keep wanted keys,
     original bytes unchanged, SHA-256 recorded.
  4. verify_pair(): the fake must not be pixel-related to its source photo (rules out img2img/partial edits).
  5. verify_coco(): a random subset of reals is compared with images.cocodataset.org/train2017/<id>.jpg.
  Rejections are recorded with reasons; nothing is silently dropped.
"""
from __future__ import annotations
import hashlib
import io
import os
import re

import cv2
import numpy as np
from PIL import Image

from . import opensdi

SPLIT_FRACTIONS = (("training", 0.70), ("validation", 0.15), ("testing_candidate", 0.15))
NCC_MAX = 0.60             # fake vs its source photo: above this the fake is treated as derived from the photo


def heldout_groups(index, external_ids, tgif_coco_ids):
    """{reason: set(group ids)} that may never enter F/A training data."""
    return {"opensdi_test_entire": {f"coco:{n}" for n in index["test_entire_ids"]},
            # flat test keys have no type; conservatively treat their numbers as COCO ids
            "opensdi_test_unstructured": {f"coco:{n}" for n in index["test_unstructured_nums"]},
            "tgif_any_split": {f"coco:{int(n)}" for s in tgif_coco_ids.values() for n in s},
            "cocoglide": {f"coco:{int(n)}" for n in external_ids.get("cocoglide_coco_ids", [])},
            "susy_sample": {f"coco:{int(n)}" for n in external_ids.get("susy_sample_coco_ids", [])}}


def candidates(index, heldout):
    fake = {n: s for s, ns in index["train_entire"]["fake"].items() for n in ns}
    real = {n: s for s, ns in index["train_entire"]["real"].items() for n in ns}
    excl = {"fake_without_real": len(set(fake) - set(real)), "real_without_fake": len(set(real) - set(fake))}
    keep = []
    for n in sorted(set(fake) & set(real)):
        g = f"coco:{n}"
        hit = [k for k, v in heldout.items() if g in v]
        if hit:
            for k in hit:
                excl[f"heldout:{k}"] = excl.get(f"heldout:{k}", 0) + 1
            continue
        keep.append({"num": n, "group_id": g, "fake_shard": fake[n], "real_shard": real[n]})
    return keep, excl


def split_of(group_id, salt="aawf_f_v1"):
    u = int(hashlib.sha256(f"{salt}|{group_id}".encode()).hexdigest()[:12], 16) / float(16 ** 12)
    acc = 0.0
    for name, frac in SPLIT_FRACTIONS:
        acc += frac
        if u < acc:
            return name
    return SPLIT_FRACTIONS[-1][0]


def select(keep, n_pairs, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(keep))[:n_pairs]
    out = [dict(keep[i], split=split_of(keep[i]["group_id"])) for i in sorted(idx)]
    return out


def _key(cls, num):
    return f"entire/sd15/{cls}/{num:012d}.jpg"


def _gray64(rgb, size=None):
    if size is not None:
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA)


def verify_pair(fake_rgb, real_rgb):
    """Normalised cross-correlation of 64x64 grey thumbnails (fake resized to the real's size first).
    Prompted-from-caption images are unrelated to the photo (NCC ~0); img2img or partial edits correlate strongly."""
    a = _gray64(fake_rgb, (real_rgb.shape[1], real_rgb.shape[0])); b = _gray64(real_rgb)
    a = (a - a.mean()) / (a.std() + 1e-6); b = (b - b.mean()) / (b.std() + 1e-6)
    ncc = float((a * b).mean())
    return {"ncc_fake_vs_source": round(ncc, 4), "fake_unrelated_to_source": ncc < NCC_MAX}


def fetch(selected, repo, out_dir, data_base, fs=None, shards=None, log=print):
    """Stream the shards that hold the selected keys; save original bytes. Returns (rows, rejects)."""
    want = {}
    for s in selected:
        want[_key("fake", s["num"])] = ("F", s)
        want[_key("real", s["num"])] = ("A", s)
    shard_list = sorted({s["fake_shard"] for s in selected} | {s["real_shard"] for s in selected}) if shards is None else shards
    got = {}
    for sh in shard_list:
        for rg in opensdi.iter_row_groups(repo, sh, ["key", "image"], fs=fs):
            for r in rg:
                if r["key"] in want and r["key"] not in got:
                    cls, s = want[r["key"]]
                    name = os.path.basename(r["key"])
                    if not re.match(r"^[0-9]+\.jpg$", name):
                        continue
                    d = os.path.join(out_dir, s["split"], "fake" if cls == "F" else "real")
                    os.makedirs(d, exist_ok=True)
                    p = os.path.join(d, name)
                    b = r["image"]["bytes"]
                    with open(p, "wb") as f:
                        f.write(b)
                    got[r["key"]] = {"path": p, "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest(), "shard": sh}
            if len(got) == len(want):
                break                                   # stop reading this shard early
        log(f"  {sh}: {len(got)}/{len(want)} files")
        if len(got) == len(want):
            break
    rows, rejects = [], []
    rel = lambda x: os.path.relpath(x, data_base).replace("\\", "/")
    for s in selected:
        kf, kr = _key("fake", s["num"]), _key("real", s["num"])
        if kf not in got or kr not in got:
            rejects.append({"group_id": s["group_id"], "split": s["split"], "stage": "fetch",
                            "reason": f"missing in shards: {[k for k in (kf, kr) if k not in got]}"})
            continue
        try:
            fi, ri = Image.open(got[kf]["path"]), Image.open(got[kr]["path"])
            f_rgb, r_rgb = np.asarray(fi.convert("RGB")), np.asarray(ri.convert("RGB"))
        except Exception as e:
            rejects.append({"group_id": s["group_id"], "split": s["split"], "stage": "decode", "reason": repr(e)}); continue
        v = verify_pair(f_rgb, r_rgb)
        md5 = {k: hashlib.md5(x.tobytes()).hexdigest() for k, x in (("F", f_rgb), ("A", r_rgb))}
        if md5["F"] == md5["A"]:
            v["fake_unrelated_to_source"] = False
        if not v["fake_unrelated_to_source"]:
            rejects.append({"group_id": s["group_id"], "split": s["split"], "stage": "source_relation",
                            "reason": f"fake correlates with its source photo (NCC {v['ncc_fake_vs_source']} >= {NCC_MAX})", **v})
            continue
        for cls, key, im, rgb in (("F", kf, fi, f_rgb), ("A", kr, ri, r_rgb)):
            g = got[key]
            rows.append({"dataset": "opensdi_train_entire", "split": s["split"], "category": None,
                         "variant": f"opensdi_entire/{'fake' if cls == 'F' else 'real'}", "image_class": cls,
                         "edit_kind": "fully_ai" if cls == "F" else "authentic",
                         "edit_family": "full_generation" if cls == "F" else "none",
                         "method": "opensdi:sd15:entire/" + ("fake" if cls == "F" else "real"),
                         "generator": "sd15" if cls == "F" else "none",
                         "source": "OpenSDI_train (SD1.5, prompted from COCO train2017)" if cls == "F" else "COCO train2017 via OpenSDI_train",
                         "group_id": s["group_id"], "coco_id": str(s["num"]), "sample_id": f"opensdi_train/{key}",
                         "image_path": rel(g["path"]), "width": int(rgb.shape[1]), "height": int(rgb.shape[0]),
                         "format": im.format, "file_bytes": g["bytes"], "sha256": g["sha256"], "pixel_md5": md5[cls],
                         "source_shard": g["shard"], "paired_with": _key("real" if cls == "F" else "fake", s["num"]),
                         "split_rule": "sha256(aawf_f_v1|group) 70/15/15", "pairing_status": "ok", "validation_path": "f_builder_v1",
                         **({"ncc_fake_vs_source": v["ncc_fake_vs_source"]} if cls == "F" else {}),
                         **({"frozen_test_status": "candidate_pending_approval"} if s["split"] == "testing_candidate" else {})})
    return rows, rejects


def verify_coco(rows, base, n=40, seed=0, timeout=30):
    """Compare a random subset of class-A rows with the COCO train2017 originals (pixel identity)."""
    import requests
    rng = np.random.default_rng(seed)
    A = [r for r in rows if r["image_class"] == "A"]
    out = {"checked": 0, "identical": 0, "different": [], "unreachable": 0}
    for i in rng.permutation(len(A))[:n]:
        r = A[i]
        u = f"http://images.cocodataset.org/train2017/{int(r['coco_id']):012d}.jpg"
        try:
            resp = requests.get(u, timeout=timeout)
            if resp.status_code != 200:
                out["different"].append({"coco_id": r["coco_id"], "reason": f"HTTP {resp.status_code}"}); out["checked"] += 1; continue
        except Exception:
            out["unreachable"] += 1; continue
        a = np.asarray(Image.open(os.path.join(base, r["image_path"])).convert("RGB"))
        b = np.asarray(Image.open(io.BytesIO(resp.content)).convert("RGB"))
        out["checked"] += 1
        if a.shape == b.shape and np.array_equal(a, b):
            out["identical"] += 1
        else:
            out["different"].append({"coco_id": r["coco_id"], "shape": [list(a.shape), list(b.shape)],
                                     "mean_abs": float(np.abs(a.astype(np.int16) - b).mean()) if a.shape == b.shape else None})
    out["verified"] = out["checked"] > 0 and out["identical"] == out["checked"]
    return out


def gate(auc):
    return "PASS" if auc <= 0.65 else ("WARN" if auc <= 0.75 else "FAIL")

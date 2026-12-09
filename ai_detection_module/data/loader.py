"""Manifest-driven tile loader for Phase-2 training (Colab T4 / laptop CPU).

* Reads only the images listed in a manifest from local disk (Colab: /content/...),
  so a run needs only the categories/splits it uses -- no full 70 GB mirror.
* Builds the pixel label map from (edit_kind, intended mask) via labels.py.
* Augmentation is CLASS-INDEPENDENT (same probabilities for A/N/P/F) and is applied
  BEFORE feature extraction: random rescale, JPEG re-encode, Gaussian blur. The label
  map follows geometric ops with nearest-neighbour; photometric ops leave it unchanged.
* Tiles of `tile` px (default 224 = 16x16 DINOv2 cells of 14 px); edited pixels are
  over-sampled with probability `p_edit_centre`. Cell targets = per-class fractions
  of non-ignored pixels (soft targets) + ignored fraction.
* torch is optional: `as_torch_dataset()` wraps the sampler if torch is installed.
"""
from __future__ import annotations
import io
import os
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

from .. import labels as L

CLASS_INDEX = {"A": 0, "N": 1, "P": 2, "F": 3}


@dataclass
class AugConfig:
    p_resize: float = 0.5
    scale_range: tuple = (0.5, 1.5)
    p_jpeg: float = 0.5
    jpeg_range: tuple = (60, 100)
    p_blur: float = 0.3
    sigma_max: float = 0.8
    held_out: tuple = ("webp", "blur>=1.0", "social_chain")   # documented: never used in training


@dataclass
class LoaderConfig:
    tile: int = 224
    cell: int = 14
    tiles_per_image: int = 2
    p_edit_centre: float = 0.6
    boundary_px: int = 4
    aug: AugConfig = field(default_factory=AugConfig)


def load_rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def load_sample(row, base):
    """(rgb uint8 HxWx3, label map uint8 HxW, class index)."""
    rgb = load_rgb(os.path.join(base, row["image_path"]))
    mask = None
    if row.get("mask_path"):
        with Image.open(os.path.join(base, row["mask_path"])) as m:
            mask = np.asarray(m.convert("L"))
    lab = L.pixel_label_map(rgb.shape[:2], row["edit_kind"], mask)
    return rgb, lab, CLASS_INDEX[row["image_class"]]


def augment(rgb, lab, rng, a: AugConfig):
    rec = {}
    if rng.random() < a.p_resize:
        s = float(rng.uniform(*a.scale_range))
        H, W = rgb.shape[:2]
        nh, nw = max(16, int(round(H * s))), max(16, int(round(W * s)))
        rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        lab = cv2.resize(lab, (nw, nh), interpolation=cv2.INTER_NEAREST)
        rec["scale"] = round(s, 3)
    if rng.random() < a.p_blur:
        sg = float(rng.uniform(0.2, a.sigma_max))
        rgb = cv2.GaussianBlur(rgb, (0, 0), sg)
        rec["blur_sigma"] = round(sg, 3)
    if rng.random() < a.p_jpeg:
        q = int(rng.integers(a.jpeg_range[0], a.jpeg_range[1] + 1))
        buf = io.BytesIO(); Image.fromarray(rgb).save(buf, "JPEG", quality=q)
        rgb = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
        rec["jpeg_q"] = q
    return np.ascontiguousarray(rgb), np.ascontiguousarray(lab), rec


def _pad(rgb, lab, t):
    H, W = lab.shape
    ph, pw = max(0, t - H), max(0, t - W)
    if ph or pw:
        rgb = cv2.copyMakeBorder(rgb, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
        lab = cv2.copyMakeBorder(lab, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=L.IGNORE)
    return rgb, lab


def sample_tiles(rgb, lab, rng, cfg: LoaderConfig):
    t = cfg.tile
    rgb, lab = _pad(rgb, lab, t)
    H, W = lab.shape
    edited = np.argwhere((lab == L.NON_AI_EDIT) | (lab == L.AI_GENERATED))
    out = []
    for _ in range(cfg.tiles_per_image):
        if edited.size and rng.random() < cfg.p_edit_centre:
            cy, cx = edited[rng.integers(len(edited))]
            y = int(np.clip(cy - t // 2 + rng.integers(-t // 4, t // 4 + 1), 0, H - t))
            x = int(np.clip(cx - t // 2 + rng.integers(-t // 4, t // 4 + 1), 0, W - t))
        else:
            y, x = int(rng.integers(0, H - t + 1)), int(rng.integers(0, W - t + 1))
        out.append((rgb[y:y + t, x:x + t], lab[y:y + t, x:x + t], (y, x)))
    return out


def cell_targets(lab_tile, cell):
    """[g, g, 4] class fractions over non-ignored pixels + [g, g] ignored fraction."""
    g = lab_tile.shape[0] // cell
    blk = lab_tile[:g * cell, :g * cell].reshape(g, cell, g, cell).transpose(0, 2, 1, 3).reshape(g, g, -1)
    valid = blk != L.IGNORE
    frac = np.stack([((blk == c) & valid).sum(-1) for c in range(L.N_PIXEL_CLASSES)], -1).astype(np.float32)
    n = valid.sum(-1, keepdims=True).astype(np.float32)
    return frac / np.maximum(n, 1), 1.0 - n[..., 0] / blk.shape[-1]


class TileSampler:
    """Iterate (tile, label_tile, cell_frac, cell_ignored, image_class, meta) over a manifest."""

    def __init__(self, rows, base, cfg: LoaderConfig | None = None, seed=0, augment_on=True):
        self.rows, self.base, self.cfg = list(rows), base, cfg or LoaderConfig()
        self.rng = np.random.default_rng(seed)
        self.augment_on = augment_on

    def __len__(self):
        return len(self.rows) * self.cfg.tiles_per_image

    def iter_epoch(self):
        order = self.rng.permutation(len(self.rows))
        for i in order:
            r = self.rows[i]
            rgb, lab, k = load_sample(r, self.base)
            rec = {}
            if self.augment_on:
                rgb, lab, rec = augment(rgb, lab, self.rng, self.cfg.aug)
            for tile, lt, pos in sample_tiles(rgb, lab, self.rng, self.cfg):
                frac, ign = cell_targets(lt, self.cfg.cell)
                yield {"tile": tile, "labels": lt, "cell_frac": frac, "cell_ignored": ign,
                       "image_class": k, "sample_id": r["sample_id"], "group_id": r["group_id"],
                       "pos": pos, "aug": rec}


def as_torch_dataset(rows, base, cfg=None, seed=0):
    import torch
    from torch.utils.data import IterableDataset

    class _DS(IterableDataset):
        def __iter__(self):
            info = torch.utils.data.get_worker_info()
            sub = rows if info is None else rows[info.id::info.num_workers]
            for s in TileSampler(sub, base, cfg, seed + (0 if info is None else info.id)).iter_epoch():
                yield (torch.from_numpy(s["tile"]).permute(2, 0, 1).float() / 255.0,
                       torch.from_numpy(s["labels"].astype(np.int64)),
                       torch.from_numpy(s["cell_frac"]), s["image_class"])
    return _DS()

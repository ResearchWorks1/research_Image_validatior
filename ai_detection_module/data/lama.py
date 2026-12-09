"""LaMa (big-lama) learned inpainting for the EXTERNAL-TEST-ONLY 'learned_inpainting' category.

Model: Carve/LaMa-ONNX `lama_fp32.onnx` (Apache-2.0; port of advimman/lama big-lama, Apache-2.0),
fixed 512x512 input. Used via onnxruntime (CPU or CUDA).

Labelling (Phase-2 plan v3, user decision):
  image class P (partially AI-modified), pixel class 2 (AI_GENERATED) inside the mask,
  edit_kind 'ai_spliced' because the prediction is COMPOSITED into the masked region only
  (outside pixels bit-identical, verified per image), edit_family 'learned_inpainting',
  external_test_only=True -> never in training, always reported as its own row.

Full-resolution handling: a square window around the mask (>= 512 px, mask bbox + margin)
is cropped, resized to 512 if larger (recorded as `lama_resample`), inpainted, resized back,
and composited with the mask's feathered alpha. The I/O convention is checked against the
model card's reference output before use (verify_reference).
"""
from __future__ import annotations
import hashlib
import os

import cv2
import numpy as np
from PIL import Image

from . import nonai

REPO, FILE = "Carve/LaMa-ONNX", "lama_fp32.onnx"
REVISION = "c3c0c9e468934d62e79c329e35d82dd09ff8c444"      # pinned 2026-11-21
TS_URL = "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt"
TS_MD5 = "e3aa4aaa15225a33ec84f9f4bc47e500"                 # as published in IOPaint (Apache-2.0) iopaint/model/lama.py


def psnr(a, b):
    mse = float(np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2))
    return 99.0 if mse == 0 else float(10 * np.log10(255 ** 2 / mse))


# I/O conventions. RUN12 = what runs 1 and 2 used (reference check 23.06 dB). RUN3 = the correction found by
# diagnose_reference() in run 2 (BGR channel order; reference mask dilated by a 15x15 kernel; bilinear
# resize of the reference image), 35.6 dB in that diagnosis. Kept as explicit, recorded parameters.
CONV_RUN12 = {"channel_order": "rgb", "mask_dilate": 0, "ref_resize": "pil_bicubic", "edit_mask_dilate": 5}
CONV_RUN3 = {"channel_order": "bgr", "mask_dilate": 15, "ref_resize": "pil_bilinear", "edit_mask_dilate": 0}


def dilate(mask, k):
    return cv2.dilate(mask, np.ones((k, k), np.uint8)) if k else mask


class LamaONNX:
    conv = CONV_RUN12          # class default = runs 1-2 behaviour (also for subclasses that skip __init__)

    def __init__(self, path=None, providers=None, conv=None, session=None):
        self.conv = dict(conv or CONV_RUN12)
        if session is not None:                                  # tests inject a fake session
            self.sess, self.inputs, self.output, self.out_scale = session, session.inputs_spec, "out", None
            return
        import onnxruntime as ort
        if path is None:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(REPO, FILE, revision=REVISION)
        avail = ort.get_available_providers()
        providers = providers or [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        self.sess = ort.InferenceSession(path, providers=providers)
        self.inputs = [(i.name, i.shape) for i in self.sess.get_inputs()]
        self.output = self.sess.get_outputs()[0].name
        self.out_scale = None          # set by verify_reference(): 1 (0..255 output) or 255 (0..1 output)

    def _raw_conv(self, img512_rgb, mask512):
        """Model call under self.conv: channel order in and out, mask dilation for the model input."""
        bgr = self.conv["channel_order"] == "bgr"
        x = img512_rgb[..., ::-1] if bgr else img512_rgb
        y = self._raw(np.ascontiguousarray(x), dilate(mask512, self.conv["mask_dilate"]))
        return y[..., ::-1] if bgr else y

    def _raw(self, img512, mask512):
        img = img512.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        m = (mask512 >= 128).astype(np.float32)[None, None]
        feeds = {}
        for name, shape in self.inputs:
            is_mask = "mask" in name.lower() or (len(shape) == 4 and shape[1] == 1)
            feeds[name] = m if is_mask else img
        return self.sess.run([self.output], feeds)[0][0].transpose(1, 2, 0)

    def _run(self, img512, mask512):
        if self.out_scale is None:
            raise RuntimeError("call verify_reference() first: it fixes the output scale from the model card example")
        return np.clip(self._raw_conv(img512, mask512) * self.out_scale, 0, 255).astype(np.uint8)

    def verify_reference(self):
        """Run the model card's example and compare with its published ONNX output (PSNR);
        the output scale (0..1 vs 0..255) is chosen by which matches the reference better."""
        from huggingface_hub import hf_hub_download
        rs = {"pil_bicubic": Image.BICUBIC, "pil_bilinear": Image.BILINEAR}[self.conv["ref_resize"]]
        img = np.asarray(Image.open(hf_hub_download(REPO, "image.jpg", revision=REVISION)).convert("RGB").resize((512, 512), rs))
        msk = np.asarray(Image.open(hf_hub_download(REPO, "mask.png", revision=REVISION)).convert("L").resize((512, 512), Image.NEAREST))
        ref = np.asarray(Image.open(hf_hub_download(REPO, "output_onnx_fp32.png", revision=REVISION)).convert("RGB"))
        if ref.shape[:2] != (512, 512):
            ref = cv2.resize(ref, (512, 512), interpolation=cv2.INTER_AREA)
        return self._score_reference(img, msk, ref)

    def _score_reference(self, img, msk, ref):
        """Full-image PSNR (the approved 30 dB rule) plus inside-/outside-mask PSNR (reported)."""
        raw = self._raw_conv(img, msk)
        inside = msk >= 128
        res, parts = {}, {}
        for scale in (1.0, 255.0):
            out = np.clip(raw * scale, 0, 255).astype(np.float32)
            res[scale] = psnr(out, ref)
            parts[scale] = {"inside_mask": psnr(out[inside], ref[inside]), "outside_mask": psnr(out[~inside], ref[~inside])}
        self.out_scale = max(res, key=res.get)
        return {"psnr_vs_reference_db": round(res[self.out_scale], 2), "psnr_inside_mask_db": round(parts[self.out_scale]["inside_mask"], 2),
                "psnr_outside_mask_db": round(parts[self.out_scale]["outside_mask"], 2), "output_scale": self.out_scale,
                "psnr_other_scale_db": round(res[1.0 if self.out_scale == 255.0 else 255.0], 2), "conventions": self.conv,
                "raw_output_range": [float(raw.min()), float(raw.max())], "inputs": self.inputs,
                "providers": self.sess.get_providers() if hasattr(self.sess, "get_providers") else None}

    def diagnose_reference(self):
        """Run 1 (Colab, 2026-11-20) gave 23.06 dB < 30 dB. Try the plausible I/O conventions and report PSNR
        over the whole image, outside and inside the mask, so the cause can be identified rather than guessed.
        Does not change self.out_scale. The 30 dB gate in the notebook still applies to verify_reference()."""
        from huggingface_hub import hf_hub_download
        src = Image.open(hf_hub_download(REPO, "image.jpg")).convert("RGB")
        msrc = Image.open(hf_hub_download(REPO, "mask.png")).convert("L")
        ref = np.asarray(Image.open(hf_hub_download(REPO, "output_onnx_fp32.png")).convert("RGB")).astype(np.float32)
        out = {"source_sizes": {"image": src.size, "mask": msrc.size, "reference": list(ref.shape[:2])}, "variants": []}
        if ref.shape[:2] != (512, 512):
            ref = cv2.resize(ref, (512, 512), interpolation=cv2.INTER_AREA)
        resizers = {"pil_bicubic": lambda im: np.asarray(im.resize((512, 512), Image.BICUBIC)),
                    "pil_bilinear": lambda im: np.asarray(im.resize((512, 512), Image.BILINEAR)),
                    "cv2_area": lambda im: cv2.resize(np.asarray(im), (512, 512), interpolation=cv2.INTER_AREA),
                    "cv2_linear": lambda im: cv2.resize(np.asarray(im), (512, 512), interpolation=cv2.INTER_LINEAR)}
        m = np.asarray(msrc.resize((512, 512), Image.NEAREST))
        for rname, rs in resizers.items():
            img = rs(src)
            for order in ("rgb", "bgr"):
                x = img if order == "rgb" else img[..., ::-1]
                for dil in (0, 15):
                    mk = cv2.dilate(m, np.ones((dil, dil), np.uint8)) if dil else m
                    raw = self._raw(x, mk)
                    for scale in (1.0, 255.0):
                        y = np.clip(raw * scale, 0, 255).astype(np.float32)
                        if order == "bgr":
                            y = y[..., ::-1]
                        inside = m >= 128

                        def psnr(sel):
                            mse = float(np.mean((y[sel] - ref[sel]) ** 2))
                            return 99.0 if mse == 0 else round(10 * np.log10(255 ** 2 / mse), 2)
                        out["variants"].append({"resize": rname, "channels": order, "mask_dilate": dil, "scale": scale,
                                                "psnr_all": psnr(np.ones_like(inside)), "psnr_outside": psnr(~inside),
                                                "psnr_inside": psnr(inside)})
        out["variants"].sort(key=lambda v: -v["psnr_all"])
        out["best"] = out["variants"][0]
        return out

    def edit(self, orig, mask_gray, margin=32):
        """Inpaint the masked region at full resolution; returns (edited, info)."""
        H, W = mask_gray.shape
        ys, xs = np.nonzero(mask_gray >= 128)
        if ys.size == 0:
            raise ValueError("empty mask")
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        side = int(min(max(512, max(y1 - y0, x1 - x0) + 2 * margin), min(H, W)))
        cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
        top = int(np.clip(cy - side // 2, 0, H - side)); left = int(np.clip(cx - side // 2, 0, W - side))
        crop = orig[top:top + side, left:left + side]; mcrop = mask_gray[top:top + side, left:left + side]
        if (mcrop >= 128).sum() < (mask_gray >= 128).sum():
            raise ValueError("mask does not fit in a square window of the image (non-square image, mask too wide)")
        resample = side != 512
        c512 = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_AREA) if resample else crop
        # model-input mask: runs 1-2 dilated by 5 px here; run 3 dilates inside _raw_conv (self.conv["mask_dilate"]).
        # Compositing below always uses the LABELLED mask's alpha, so labels and the outside-identical audit hold.
        mbin = (mcrop >= 128).astype(np.uint8) * 255
        k = self.conv.get("edit_mask_dilate", 5)
        m512 = cv2.resize(dilate(mbin, k), (512, 512), interpolation=cv2.INTER_NEAREST) if resample else dilate(mbin, k)
        pred = self._run(c512, m512)
        if resample:
            pred = cv2.resize(pred, (side, side), interpolation=cv2.INTER_CUBIC)
        fill = orig.copy(); fill[top:top + side, left:left + side] = pred
        edited = nonai._blend(fill, orig, nonai._alpha(mask_gray))
        return edited, {"window": [int(top), int(left), side], "lama_resample": bool(resample), "resample_factor": round(512 / side, 4)}


def lama_row(src_row, edited, info, out_path, base):
    """Manifest row for a LaMa edit derived from an accepted TGIF row (same original + mask)."""
    o = np.asarray(Image.open(os.path.join(base, src_row["orig_path"])).convert("RGB"))
    m = np.asarray(Image.open(os.path.join(base, src_row["mask_path"])).convert("L"))
    diff = np.abs(edited.astype(np.int16) - o.astype(np.int16)).max(2)
    alpha0 = nonai._alpha(m)[..., 0] == 0
    rel = lambda x: os.path.relpath(x, base).replace("\\", "/")
    return {"dataset": src_row["dataset"], "derived_by": "aawf_lama_v1", "split": src_row["split"],
            "category": src_row.get("category"), "variant": "lama:big-lama-onnx", "image_class": "P",
            "edit_kind": "ai_spliced", "edit_family": "learned_inpainting", "method": "lama:big-lama-onnx",
            "generator": "lama", "splice_mode": "spliced", "external_test_only": True,
            "coco_id": src_row.get("coco_id"), "group_id": src_row["group_id"], "mask_type": src_row.get("mask_type"),
            "sample_id": f"lama/{src_row['split']}/{src_row.get('category')}/{os.path.basename(out_path)[:-4]}",
            "matched_to": src_row["sample_id"], "image_path": rel(out_path), "orig_path": src_row["orig_path"],
            "mask_path": src_row["mask_path"], "width": int(edited.shape[1]), "height": int(edited.shape[0]),
            "format": "PNG", "file_bytes": os.path.getsize(out_path), **info,
            "outside_identical_fraction": float((diff[alpha0] == 0).mean()) if alpha0.any() else None,
            "changed_in_mask": float((diff[m >= 128] > 2).mean()),
            "pixel_md5": hashlib.md5(edited.tobytes()).hexdigest(),
            "pairing_status": "ok", "pairing_note": "generated (LaMa, composited into mask)", "validation_path": "generated"}


def audit(rows):
    """Labelling audit for LaMa rows: class/family/kind/composite checks. Returns (ok, problems)."""
    from .. import labels as L
    problems = []
    for r in rows:
        if r.get("edit_family") != "learned_inpainting":
            continue
        if r["image_class"] != "P": problems.append((r["sample_id"], "image_class != P"))
        if r["edit_kind"] != "ai_spliced": problems.append((r["sample_id"], "edit_kind != ai_spliced"))
        if not r.get("external_test_only"): problems.append((r["sample_id"], "not flagged external_test_only"))
        if r["split"] == "training": problems.append((r["sample_id"], "LaMa row in training split"))
        if (r.get("outside_identical_fraction") or 0) < 0.999: problems.append((r["sample_id"], f"outside not identical ({r.get('outside_identical_fraction')})"))
        if L.image_class(r["edit_kind"]) != "partially_ai_modified": problems.append((r["sample_id"], "label map class mismatch"))
    return not problems, problems


# ------------------------------------------------------------------------------------------------ run 3
class LamaTorchScript:
    """Independent implementation of the same big-lama weights: IOPaint's TorchScript export (Apache-2.0),
    downloaded from its release URL and MD5-verified before loading. IOPaint convention (iopaint/model/lama.py):
    RGB float [0,1] CHW, mask (m > 0) as float, output RGB [0,1]."""
    def __init__(self, path=None, device="cpu", model=None):
        import torch
        self.torch = torch
        if model is not None:
            self.model = model
        else:
            md5 = hashlib.md5(open(path, "rb").read()).hexdigest()
            if md5 != TS_MD5:
                raise ValueError(f"big-lama.pt MD5 {md5} != published {TS_MD5}: refusing to load")
            self.model = torch.jit.load(path, map_location=device).eval()
        self.device = device

    def run(self, img512_rgb, mask512):
        t = self.torch
        x = t.from_numpy(img512_rgb.astype(np.float32).transpose(2, 0, 1) / 255.0)[None].to(self.device)
        m = t.from_numpy((mask512 > 0).astype(np.float32))[None, None].to(self.device)
        with t.no_grad():
            y = self.model(x, m)
        return np.clip(y[0].permute(1, 2, 0).cpu().numpy() * 255, 0, 255).astype(np.uint8)


def download_torchscript(dst_dir):
    import requests
    os.makedirs(dst_dir, exist_ok=True)
    p = os.path.join(dst_dir, "big-lama.pt")
    if not os.path.exists(p):
        r = requests.get(TS_URL, timeout=300)
        r.raise_for_status()
        with open(p + ".part", "wb") as g:
            g.write(r.content)
        os.replace(p + ".part", p)
    return p, hashlib.md5(open(p, "rb").read()).hexdigest()


def window512(orig, mask_gray, margin=32):
    """The same 512x512 model window LamaONNX.edit() uses -> (img512, mask512) or None if the mask does not fit."""
    H, W = mask_gray.shape
    ys, xs = np.nonzero(mask_gray >= 128)
    if ys.size == 0:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    side = int(min(max(512, max(y1 - y0, x1 - x0) + 2 * margin), min(H, W)))
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    top = int(np.clip(cy - side // 2, 0, H - side)); left = int(np.clip(cx - side // 2, 0, W - side))
    crop, mcrop = orig[top:top + side, left:left + side], mask_gray[top:top + side, left:left + side]
    if (mcrop >= 128).sum() < (mask_gray >= 128).sum():
        return None
    if side != 512:
        crop = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_AREA)
        mcrop = cv2.resize(mcrop, (512, 512), interpolation=cv2.INTER_NEAREST)
    return np.ascontiguousarray(crop), ((mcrop >= 128) * 255).astype(np.uint8)


def multi_example_check(onnx_model, ts_model, examples, threshold_db=30.0, control_conv=None, min_examples=20):
    """L2: for each example the ONNX model (its current conventions) and the TorchScript model receive the
    SAME 512 window and the SAME (dilated) mask. Agreement is measured on the raw full frame, inside the
    mask (the edited region) and outside it, and after compositing into the labelled mask.
    L3 (control): the ONNX model with `control_conv` (the old RGB convention) on the same inputs.
    Rule (approved value, applied per example): full-frame raw PSNR >= threshold_db for EVERY example.
    Inside-mask agreement has no approved threshold and is reported; if both implementations return the input
    unchanged outside the mask, full-frame PSNR is inflated by those pixels - `outside_unchanged` says so."""
    rows = []
    for ex in examples:
        img, m = ex["img512"], ex["mask512"]
        md = dilate(m, onnx_model.conv["mask_dilate"])
        a = np.clip(onnx_model._raw_conv(img, m) * onnx_model.out_scale, 0, 255).astype(np.uint8)
        b = ts_model.run(img, md)
        inside = md >= 128
        alpha = (m >= 128)[..., None]
        comp_a, comp_b = np.where(alpha, a, img), np.where(alpha, b, img)
        r = {"example": ex["id"], "mask_fraction": round(float(inside.mean()), 4),
             "psnr_full_raw_db": round(psnr(a, b), 2),
             "psnr_inside_mask_db": round(psnr(a[inside], b[inside]), 2) if inside.any() else None,
             "psnr_outside_mask_db": round(psnr(a[~inside], b[~inside]), 2) if (~inside).any() else None,
             "psnr_composited_db": round(psnr(comp_a, comp_b), 2),
             "outside_unchanged": {"onnx": bool(np.abs(a[~inside].astype(int) - img[~inside].astype(int)).max(initial=0) <= 2),
                                   "torchscript": bool(np.abs(b[~inside].astype(int) - img[~inside].astype(int)).max(initial=0) <= 2)}}
        if control_conv is not None:
            saved = onnx_model.conv
            onnx_model.conv = dict(control_conv)
            c = np.clip(onnx_model._raw_conv(img, m) * onnx_model.out_scale, 0, 255).astype(np.uint8)
            onnx_model.conv = saved
            r["control_psnr_full_raw_db"] = round(psnr(c, b), 2)
            r["control_psnr_inside_mask_db"] = round(psnr(c[inside], b[inside]), 2) if inside.any() else None
        rows.append(r)
    full = [r["psnr_full_raw_db"] for r in rows]
    ins = [r["psnr_inside_mask_db"] for r in rows if r["psnr_inside_mask_db"] is not None]
    out = {"n_examples": len(rows), "min_examples": min_examples, "threshold_db": threshold_db,
           "rule": f"at least {min_examples} examples, and every example: full-frame raw PSNR >= threshold",
           "passed": len(rows) >= min_examples and min(full) >= threshold_db,
           "full_raw_db": {"min": min(full, default=None), "median": float(np.median(full)) if full else None},
           "inside_mask_db": {"min": min(ins, default=None), "median": float(np.median(ins)) if ins else None},
           "conventions": onnx_model.conv, "control_conventions": control_conv, "examples": rows}
    if control_conv is not None:
        cf = [r["control_psnr_full_raw_db"] for r in rows]
        out["control_full_raw_db"] = {"min": min(cf, default=None), "median": float(np.median(cf)) if cf else None}
        out["control_is_worse"] = bool(cf) and float(np.median(cf)) < float(np.median(full))
    return out

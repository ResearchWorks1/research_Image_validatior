"""R3-D10-b reconstruction distance. Real path: diffusers AutoencoderKL (fp32, one encode/decode, latent mode, no denoising) + LPIPS VGG16
layer 2 (AEROBLADE's LPIPS_2) at native resolution. Test path: clearly labelled STAND-INS (no downloads) with the same interface."""
from __future__ import annotations

import gc
import hashlib
import os

import numpy as np

from aawf_r3d10b import core as D


# ------------------------------------------------------------------------------------------------ real models (Colab T4)
def load_ae(name, cache_dir=None, token=None, device="cuda"):
    import torch
    from diffusers import AutoencoderKL
    spec = D.AES[name]
    vae = AutoencoderKL.from_pretrained(spec["repo"], subfolder=spec["subfolder"], revision=spec["revision"], torch_dtype=torch.float32,
                                        cache_dir=cache_dir, token=token).to(device).eval()
    return vae


def weights_sha256(name, cache_dir):
    """sha256 of the downloaded VAE weights file (integrity record; compared with the pinned value where known)."""
    spec = D.AES[name]
    root = os.path.join(cache_dir, "models--" + spec["repo"].replace("/", "--"), "snapshots", spec["revision"], spec["subfolder"])
    cands = [f for f in sorted(os.listdir(root)) if f.endswith(".safetensors")] if os.path.isdir(root) else []
    if not cands:
        return None
    h = hashlib.sha256()
    with open(os.path.join(root, cands[0]), "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def release(*objs):
    """free GPU memory between decoders."""
    for o in objs:
        del o
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


class LPIPS2:
    """LPIPS (VGG16, learned linear weights) restricted to the SECOND layer, with a spatial map (AEROBLADE uses LPIPS_2)."""
    def __init__(self, device="cuda"):
        import lpips
        self.m = lpips.LPIPS(net="vgg", spatial=True, verbose=False).to(device).eval()
        self.device = device
        self._lp = lpips

    def __call__(self, x0, x1):
        """x0, x1: torch (1, 3, H, W) in [-1, 1] -> spatial map (H, W) of the layer-2 distance."""
        import torch
        import torch.nn.functional as Fn
        with torch.no_grad():
            o0, o1 = self.m.net.forward(self.m.scaling_layer(x0)), self.m.net.forward(self.m.scaling_layer(x1))
            f0, f1 = self._lp.normalize_tensor(o0[1]), self._lp.normalize_tensor(o1[1])
            d = self.m.lins[1]((f0 - f1) ** 2)
            return Fn.interpolate(d, size=x0.shape[2:], mode="bilinear", align_corners=False)[0, 0].cpu().numpy()


def to_tensor(img, device):
    import torch
    x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None].float().to(device) / 127.5 - 1.0
    return x


def reconstruct(vae, img, device="cuda"):
    """one encode/decode at native resolution: reflect-pad to a multiple of 8, latent mode, crop back. -> tensor in [-1, 1]"""
    import torch
    import torch.nn.functional as Fn
    x = to_tensor(img, device); H, W = x.shape[2:]
    ph, pw = (-H) % 8, (-W) % 8
    xp = Fn.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
    with torch.no_grad():
        z = vae.encode(xp).latent_dist.mode()
        y = vae.decode(z).sample.clamp(-1, 1)
    return x, y[:, :, :H, :W]


MIN_SELFCHECK_PSNR = 18.0               # dB on a real photo crop; a correctly loaded fp32 VAE gives roughly 24-35 dB, broken weights / dtype < 12 dB


def ae_selfcheck(vae, img, device="cuda", metric=None, min_psnr=MIN_SELFCHECK_PSNR):
    """REAL decoder check (Colab, before any scoring): one encode/decode of a real photo crop must be finite with PSNR >= min_psnr
    (range [-1, 1], peak-to-peak 2); if an LPIPS-2 metric is given, its distance on the reconstruction must be finite and > 0."""
    import torch
    x, y = reconstruct(vae, img, device)
    fin = bool(torch.isfinite(y).all())
    mse = float(((x - y) ** 2).mean()) if fin else float("nan")
    psnr = float(10 * np.log10(4.0 / max(mse, 1e-12))) if fin else float("nan")
    rec = {"finite": fin, "psnr_db": round(psnr, 2) if fin else None, "min_psnr_db": min_psnr, "shape": list(img.shape)}
    if metric is not None and fin:
        d = float(metric(x, y).mean()); rec["lpips2_mean"] = round(d, 6); rec["lpips2_ok"] = bool(np.isfinite(d) and d > 0)
    rec["ok"] = bool(fin and psnr >= min_psnr and rec.get("lpips2_ok", True))
    return rec


def distance(vae, metric, img, device="cuda"):
    """-> (scalar mean layer-2 LPIPS over the image, 32x32 patch-mean map)"""
    x, y = reconstruct(vae, img, device)
    m = metric(x, y)
    return float(m.mean()), patch_means(m)


def patch_means(m, p=32):
    H, W = (m.shape[0] // p) * p, (m.shape[1] // p) * p
    if H == 0 or W == 0:
        return np.array([[float(m.mean())]], np.float32)
    return m[:H, :W].reshape(H // p, p, W // p, p).mean((1, 3)).astype(np.float32)


# ------------------------------------------------------------------------------------------------ STAND-INS (laptop tests only; never used for results)
class StandInAE:
    """SIMULATED autoencoder: down/up-sampling round trip with a decoder-specific smoothing strength. Not a VAE."""
    is_stand_in = True

    def __init__(self, strength):
        self.strength = strength


def stand_in_distance(ae, img):
    import cv2
    x = img.astype(np.float32)
    y = cv2.resize(cv2.resize(x, (max(8, x.shape[1] // 2), max(8, x.shape[0] // 2)), interpolation=cv2.INTER_AREA), (x.shape[1], x.shape[0]),
                   interpolation=cv2.INTER_CUBIC)
    y = cv2.GaussianBlur(y, (0, 0), ae.strength)
    m = np.abs(x - y).mean(2) / 255.0
    return float(m.mean()), patch_means(m)

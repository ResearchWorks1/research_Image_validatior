"""F2 generation: fully AI-generated images from COCO train2017 captions, one model at a time, on a free
Colab T4 (16 GB VRAM, ~12.7 GB RAM). Runs in the GPU notebook; laptop tests use tiny random pipelines.

Methodology
  * Models are pinned to exact Hugging Face commits (MODELS). Gated models need a read token, which is
    read from the environment (Colab Secrets -> HF_TOKEN) and never printed or stored.
  * Two phases per model ("encode, free, generate"): all prompts of a generator are encoded with its text
    encoders first and saved to disk; the encoders are deleted; only then the denoiser + VAE are loaded.
    This keeps T5-XXL (9.5 GB in fp16) and the denoiser from ever sharing the GPU.
  * Weights that would not fit the RAM in one shard are streamed tensor by tensor onto the GPU
    (`stream_load`): PixArt's fp32 T5 shards (10 GB) and FLUX's transformer shards (10 GB, quantised to NF4
    with bitsandbytes on the fly, because 12B parameters do not fit 16 GB VRAM in fp16).
  * Size policy (E1, "source-matched"): every image is generated at its source photo's size, rounded up to
    the model's multiple and centre-cropped back. SDXL is generated at ~0.79 MP (its quality collapses below
    ~0.6 MP) and downscaled with INTER_AREA; the factor is recorded and measured by the probe.
  * E1 encoding: the generated image is saved as JPEG with the SAME quantisation tables and chroma
    subsampling as its own source photo (read from the source file), so both are single-compressed with
    identical tables. The lossless PNG (native and source-size) is always kept as the research master.
  * Every row records model repo + commit, scheduler, steps, guidance, seed, prompt, caption index, sizes,
    crop/resize, dtype, library versions, GPU, seconds; measurements (VRAM peak, RSS peak, download bytes and
    rate, disk) are written per model.
Inputs: selection rows (fgen_select), source photos (downloaded with sha256). Outputs: images + rows + reports.
"""
from __future__ import annotations
import contextlib
import glob
import hashlib
import io
import json
import os
import shutil
import stat
import threading
import time
import types

import numpy as np
from PIL import Image

MODELS = {
    "sdxl_base_1_0": {
        "repo": "stabilityai/stable-diffusion-xl-base-1.0", "revision": "462165984030d82259a11f4367a4eed129e94a7b",
        "licence": "CreativeML Open RAIL++-M", "gated": False, "family": "UNet latent diffusion (SDXL)",
        "allow": ["model_index.json", "scheduler/*", "tokenizer/*", "tokenizer_2/*", "text_encoder/config.json",
                  "text_encoder/model.fp16.safetensors", "text_encoder_2/config.json", "text_encoder_2/model.fp16.safetensors",
                  "unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors", "vae/config.json",
                  "vae/diffusion_pytorch_model.fp16.safetensors"],
        "params": {"num_inference_steps": 30, "guidance_scale": 5.0}, "negative_prompt": "",
        "size": {"policy": "area", "area": 1024 * 768, "multiple": 64}},
    "pixart_sigma_512": {
        "repo": "PixArt-alpha/PixArt-Sigma-XL-2-512-MS", "revision": "76fb7eb5a9314bc1e4e479d2f13447517fca9be4",
        "aux_repo": "PixArt-alpha/pixart_sigma_sdxlvae_T5_diffusers", "aux_revision": "2c17b4e85261cd549b4068d086b7c2ba9d468e9f",
        "licence": "openrail++ (card: research use)", "gated": False, "family": "DiT (PixArt-Sigma), T5-XXL, SDXL-type VAE",
        "allow": ["transformer/*"],
        "aux_allow": ["model_index.json", "scheduler/*", "tokenizer/*", "text_encoder/*", "vae/*"],
        "params": {"num_inference_steps": 20, "guidance_scale": 4.5, "use_resolution_binning": False,
                   "max_sequence_length": 300}, "negative_prompt": "",
        "size": {"policy": "source", "multiple": 16}},
    "sd35_medium": {
        "repo": "stabilityai/stable-diffusion-3.5-medium", "revision": "b940f670f0eda2d07fbb75229e779da1ad11eb80",
        "licence": "Stability AI Community License", "gated": True, "family": "MMDiT rectified flow (SD3.5), CLIP-L/G + T5-XXL",
        "allow": ["model_index.json", "scheduler/*", "tokenizer/*", "tokenizer_2/*", "tokenizer_3/*",
                  "text_encoder/config.json", "text_encoder/model.fp16.safetensors", "text_encoder_2/config.json",
                  "text_encoder_2/model.fp16.safetensors", "text_encoder_3/config.json", "text_encoder_3/*fp16*",
                  "transformer/*", "vae/*"],
        "params": {"num_inference_steps": 40, "guidance_scale": 4.5, "max_sequence_length": 256}, "negative_prompt": "",
        "size": {"policy": "source", "multiple": 16}},
    "flux1_schnell": {
        "repo": "black-forest-labs/FLUX.1-schnell", "revision": "169573f54945f633efbe126a40a5676b4228363c",
        "licence": "Apache-2.0", "gated": True, "family": "rectified-flow transformer (FLUX.1), CLIP-L + T5-XXL",
        "allow": ["model_index.json", "scheduler/*", "tokenizer/*", "tokenizer_2/*", "text_encoder/*",
                  "text_encoder_2/*", "transformer/*", "vae/*"],
        "params": {"num_inference_steps": 4, "guidance_scale": 0.0, "max_sequence_length": 256}, "negative_prompt": None,
        "size": {"policy": "source", "multiple": 16}, "quantize_transformer": "nf4 (bitsandbytes, streamed)"},
}
CLIP_REPO, CLIP_REVISION = "openai/clip-vit-base-patch32", "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
UNIFORM_STD_MIN = 2.0          # grey std below this = empty/black/NaN output (rejected, recorded)


# ----------------------------------------------------------------------------------------- sizes
def _ceil(x, m):
    return int(-(-int(round(x)) // m) * m)


def generation_size(model_key, w, h):
    """-> (gen_w, gen_h, scale): generate at gen size, then resize by 1/scale (if != 1) and centre-crop to (w, h)."""
    s = MODELS[model_key]["size"]
    if s["policy"] == "area":
        k = max(1.0, (s["area"] / (w * h)) ** 0.5)
        return _ceil(w * k, s["multiple"]), _ceil(h * k, s["multiple"]), k
    return _ceil(w, s["multiple"]), _ceil(h, s["multiple"]), 1.0


def to_source_size(native: np.ndarray, w, h, scale):
    """Deterministic: INTER_AREA downscale by 1/scale (SDXL only), then centre crop to exactly (w, h)."""
    import cv2
    img = native
    if scale != 1.0:
        nh, nw = img.shape[:2]
        img = cv2.resize(img, (max(w, int(round(nw / scale))), max(h, int(round(nh / scale)))), interpolation=cv2.INTER_AREA)
    H, W = img.shape[:2]
    top, left = (H - h) // 2, (W - w) // 2
    return img[top:top + h, left:left + w], {"resize_factor": round(1 / scale, 6), "resize_interp": "cv2.INTER_AREA" if scale != 1 else None,
                                             "crop_offset": [int(top), int(left)], "pre_crop_size": [int(W), int(H)]}


# ----------------------------------------------------------------------------------------- E1 encoding
def source_jpeg_spec(path):
    """Quantisation tables, chroma subsampling and progressive flag of a source JPEG (None if not a 3-channel JPEG)."""
    from PIL import JpegImagePlugin
    with Image.open(path) as im:
        if im.format != "JPEG":
            return None, f"source format {im.format}"
        if im.mode != "RGB":
            return None, f"source mode {im.mode} (not RGB)"
        return {"qtables": {k: list(v) for k, v in im.quantization.items()},
                "subsampling": JpegImagePlugin.get_sampling(im),
                "progressive": bool(im.info.get("progressive") or im.info.get("progression"))}, None


def encode_e1(rgb: np.ndarray, spec: dict) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", qtables={int(k): v for k, v in spec["qtables"].items()},
                              subsampling=spec["subsampling"], progressive=spec["progressive"])
    return buf.getvalue()


def e1_identity(jpeg_bytes: bytes, spec: dict) -> bool:
    from PIL import JpegImagePlugin
    with Image.open(io.BytesIO(jpeg_bytes)) as im:
        return ({k: list(v) for k, v in im.quantization.items()} == {int(k): v for k, v in spec["qtables"].items()}
                and JpegImagePlugin.get_sampling(im) == spec["subsampling"])


def is_chroma_free(rgb: np.ndarray, tol=2.0) -> bool:
    """True for effectively greyscale images stored as RGB (a trivial colour shortcut against generated F)."""
    x = rgb.astype(np.int16)
    return float(np.abs(x[..., 0] - x[..., 1]).mean() + np.abs(x[..., 1] - x[..., 2]).mean()) < tol


# ----------------------------------------------------------------------------------------- measurement
class Meter:
    """Wall time, CUDA peak memory (allocated/reserved) and process RSS peak (sampled), for one block."""
    def __init__(self, label):
        self.label, self.res = label, {}

    def __enter__(self):
        import psutil
        self._p = psutil.Process(); self._stop = False; self._rss = self._p.memory_info().rss
        self._avail = psutil.virtual_memory().available
        def poll():
            while not self._stop:
                try:
                    self._rss = max(self._rss, self._p.memory_info().rss)
                    self._avail = min(self._avail, psutil.virtual_memory().available)
                except Exception:
                    pass
                time.sleep(0.25)
        self._t = threading.Thread(target=poll, daemon=True); self._t.start()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
        self._t0 = time.time()
        return self

    def __exit__(self, *exc):
        self._stop = True; self._t.join(timeout=2)
        r = {"label": self.label, "seconds": round(time.time() - self._t0, 2), "rss_peak_GB": round(self._rss / 1e9, 2),
             "ram_available_min_GB": round(self._avail / 1e9, 2)}
        try:
            import torch
            if torch.cuda.is_available():
                r.update(vram_alloc_peak_GB=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                         vram_reserved_peak_GB=round(torch.cuda.max_memory_reserved() / 1e9, 2))
        except Exception:
            pass
        self.res = r
        return False


def dir_bytes(p, follow_symlinks=False):
    """Bytes stored under p. Default (v10): each physical file once - symlinks are not followed, hard links counted once.
    Before v10 symlinks were followed, and the Hugging Face cache (shared Xet blob store <cache>/blobs/, the repo's
    blobs/<etag> link, the snapshots/ link) counted every large file up to 3 times: the v9 FLUX download was recorded as
    101.17 GB for 33.73 GB of files. follow_symlinks=True gives the logical size of a snapshot folder (made of links)."""
    if not os.path.isdir(p):
        return 0
    seen, n = set(), 0
    for a, _, fs in os.walk(p):
        for f in fs:
            q = os.path.join(a, f)
            try:
                st = os.stat(q) if follow_symlinks else os.lstat(q)
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            ident = (st.st_dev, st.st_ino, q if follow_symlinks else "")
            if st.st_ino and ident in seen:
                continue
            seen.add(ident); n += st.st_size
    return n


def download(model_key, cache_dir, token=None, which="main"):
    """snapshot_download of the pinned revision (only the needed files). -> (local path, measurement)."""
    from huggingface_hub import snapshot_download
    m = MODELS[model_key]
    repo, rev, allow = (m["repo"], m["revision"], m["allow"]) if which == "main" else (m["aux_repo"], m["aux_revision"], m["aux_allow"])
    before = dir_bytes(cache_dir); t0 = time.time()
    path = snapshot_download(repo, revision=rev, allow_patterns=allow, cache_dir=cache_dir, token=token)
    sec = time.time() - t0; got = dir_bytes(cache_dir) - before
    return path, {"repo": repo, "revision": rev, "bytes_downloaded": got, "bytes_counting": "physical files once (v10)",
                  "local_bytes": dir_bytes(path, follow_symlinks=True) if os.path.isdir(path) else None,
                  "seconds": round(sec, 1), "MB_per_s": round(got / 1e6 / max(sec, 1e-3), 1)}


def component_hashes(model_key, token=None, api=None):
    """LFS sha256 of each weight file of the pinned revision (gated repos need the token). Used to find
    components shared between generators (e.g. the same VAE or text encoder) - a model-family bias check."""
    from huggingface_hub import HfApi
    api = api or HfApi(token=token)
    out = {}
    for which in ("main", "aux"):
        m = MODELS[model_key]
        if which == "aux" and "aux_repo" not in m:
            continue
        repo, rev = (m["repo"], m["revision"]) if which == "main" else (m["aux_repo"], m["aux_revision"])
        for f in api.list_repo_tree(repo, revision=rev, recursive=True):
            p = getattr(f, "path", "")
            lfs = getattr(f, "lfs", None)
            if p.endswith(".safetensors") and lfs is not None:
                out[f"{repo}:{p}"] = {"sha256": getattr(lfs, "sha256", None) or (lfs.get("sha256") if isinstance(lfs, dict) else None),
                                      "size": getattr(f, "size", None)}
    return out


def shared_components(hashes_by_model: dict) -> list:
    inv = {}
    for mk, files in hashes_by_model.items():
        for name, rec in files.items():
            if rec.get("sha256"):
                inv.setdefault(rec["sha256"], []).append(f"{mk}:{name}")
    return [{"sha256": k, "files": v, "models": sorted({x.split(":")[0] for x in v})}
            for k, v in inv.items() if len({x.split(":")[0] for x in v}) > 1]


# ----------------------------------------------------------------------------------------- streamed loading
def _locate(model, key):
    mod = model
    *path, name = key.split(".")
    for p in path:
        mod = getattr(mod, p)
    return mod, name


def stream_load(model, shard_files, device, dtype, linear_hook=None, keep_fp32=()):
    """Fill a model created on the 'meta' device from safetensors shards, one tensor at a time (RAM stays at
    one tensor). `linear_hook(module, name, tensor) -> bool` may take over a tensor (e.g. NF4 quantisation).
    `keep_fp32`: module names (path components, e.g. 'wo') whose tensors stay float32, as transformers'
    from_pretrained does for `_keep_in_fp32_modules` (T5-XXL's feed-forward output overflows in fp16)."""
    import torch
    from safetensors import safe_open
    loaded, skipped, kept = 0, [], 0
    keep = set(keep_fp32 or ())
    for sf in shard_files:
        with safe_open(sf, framework="pt", device="cpu") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                try:
                    mod, name = _locate(model, k)
                except AttributeError:
                    skipped.append(k); del t; continue
                if linear_hook is not None and linear_hook(mod, name, t):
                    loaded += 1; del t; continue
                old = getattr(mod, name, None)
                fp32 = t.is_floating_point() and bool(keep) and any(c in keep for c in k.split(".")[:-1])
                kept += int(fp32)
                new = t.to(device=device, dtype=torch.float32 if fp32 else (dtype if t.is_floating_point() else t.dtype))
                if isinstance(old, torch.nn.Parameter) or name in dict(mod.named_parameters(recurse=False)):
                    setattr(mod, name, torch.nn.Parameter(new, requires_grad=False))
                else:
                    mod.register_buffer(name, new)
                loaded += 1; del t
    if hasattr(model, "tie_weights"):
        try:
            model.tie_weights()
        except Exception:
            pass
    meta = [n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.is_meta]
    if meta:
        raise RuntimeError(f"stream_load: {len(meta)} tensors still on meta, e.g. {meta[:5]}")
    return {"tensors_loaded": loaded, "keys_not_in_model": skipped[:20], "n_keys_not_in_model": len(skipped),
            "kept_fp32_modules": sorted(keep), "tensors_kept_fp32": kept}


def shard_files(folder):
    idx = [f for f in os.listdir(folder) if f.endswith(".index.json")]
    if idx:
        wm = json.load(open(os.path.join(folder, idx[0])))["weight_map"]
        return [os.path.join(folder, f) for f in sorted(set(wm.values()))]
    return sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".safetensors"))


T5_FP32_FALLBACK = ("wo",)        # transformers T5EncoderModel._keep_in_fp32_modules (checked at load time)


def stream_load_t5(path, subfolder, device, dtype, keep_fp32="auto"):
    """T5 encoder streamed tensor by tensor. keep_fp32='auto' keeps the model class's `_keep_in_fp32_modules`
    in float32 whenever dtype is float16 - exactly what from_pretrained(torch_dtype=float16) does. Run 3
    attempt 1 cast everything (including 'wo') to fp16, which overflowed (PixArt NaN/noise outputs).
    keep_fp32=() reproduces that old behaviour (diagnostics only)."""
    import torch
    from transformers import T5Config, T5EncoderModel
    cfg = T5Config.from_pretrained(os.path.join(path, subfolder))
    if keep_fp32 == "auto":
        keep_fp32 = tuple(getattr(T5EncoderModel, "_keep_in_fp32_modules", None) or T5_FP32_FALLBACK) if dtype == torch.float16 else ()
    with torch.device("meta"):
        model = T5EncoderModel(cfg)
    info = stream_load(model, shard_files(os.path.join(path, subfolder)), device, dtype, keep_fp32=keep_fp32)
    return model.eval(), info


def module_precision(m):
    """{'param_dtypes': {'Parameter:float16': n, ...}} for any torch module (D16: record real precision)."""
    dts = {}
    for prm in m.parameters():
        k = type(prm).__name__ + ":" + str(prm.dtype).replace("torch.", "")
        dts[k] = dts.get(k, 0) + prm.numel()
    cfg = getattr(m, "config", None)
    return {"param_dtypes": dts, "force_upcast": bool(getattr(cfg, "force_upcast", False)) if cfg is not None else None}


def embedding_validity(embs):
    """Numerical validity of encoded prompts: counts of non-finite tensors and the largest |value| (finite part)."""
    import torch
    n_bad, mx, bad_idx = 0, 0.0, []
    for i, e in enumerate(embs):
        ok = True
        for v in e.values():
            if torch.is_tensor(v) and v.is_floating_point():
                f = torch.isfinite(v)
                if not bool(f.all()):
                    ok = False
                if bool(f.any()):
                    mx = max(mx, float(v[f].abs().max()))
        if not ok:
            n_bad += 1; bad_idx.append(i)
    return {"n": len(embs), "non_finite": n_bad, "non_finite_index": bad_idx[:60], "max_abs_finite": round(mx, 3)}


def nf4_linear_hook(compute_dtype, device):
    """Quantise every nn.Linear weight to NF4 while streaming (bitsandbytes Params4bit), the same operation
    diffusers' BitsAndBytesConfig(load_in_4bit, nf4) performs, but without holding a 10 GB shard in RAM."""
    import bitsandbytes as bnb
    def hook(mod, name, t):
        if isinstance(mod, bnb.nn.Linear4bit) and name == "weight":
            mod.weight = bnb.nn.Params4bit(t.to(compute_dtype), requires_grad=False, quant_type="nf4").to(device)
            return True
        return False
    return hook


def replace_linear_nf4(model, compute_dtype):
    import torch
    import bitsandbytes as bnb
    n = 0
    for parent in list(model.modules()):
        for cname, child in list(parent.named_children()):
            if isinstance(child, torch.nn.Linear):
                with torch.device("meta"):
                    q = bnb.nn.Linear4bit(child.in_features, child.out_features, bias=child.bias is not None,
                                          compute_dtype=compute_dtype, quant_type="nf4")
                setattr(parent, cname, q); n += 1
    return n


# ----------------------------------------------------------------------------------------- backends
def _free():
    import gc
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


class NonFiniteOutput(ValueError):
    pass


class NonFiniteEmbedding(ValueError):
    pass


class NoAcceptedImages(RuntimeError):
    """R3-D25: a generator whose finished units hold 0 accepted images must not end as a successful stage (v9 FLUX ended
    'ok' with 60/60 rejected). Carries the outcome and the measurements so the notebook can still record them."""
    def __init__(self, msg, outcome=None, measure=None):
        super().__init__(msg)
        self.outcome, self.measure = outcome, measure


class SystematicGenerationFailure(NoAcceptedImages):
    """The first unit of a run produced 0 images and every attempt failed with the same exception: the remaining units
    are not attempted (they would fail the same way and use GPU time). The failed unit's rejects are recorded."""


class Backend:
    """encode(prompts) -> list[dict of CPU tensors]; load_denoiser(); generate(emb, W, H, seed) -> np.uint8 HxWx3;
    vae_roundtrip(rgb) -> np.uint8 (real photo through this model's VAE, no generation); free()."""
    key = None

    def __init__(self, paths, device="cuda", dtype=None, pipeline_overrides=None):
        import torch
        self.paths, self.device = paths, device
        self.dtype = dtype or torch.float16
        self.cfg = MODELS[self.key]
        self.pipe = None
        self.over = pipeline_overrides or {}       # tests inject tiny components here
        self.load_info = {}

    def _gen(self, seed):
        import torch
        return torch.Generator(device="cpu").manual_seed(int(seed))

    def _to_np(self, out):
        """Pipelines are called with output_type='np' (float in [0, 1]) so invalid numbers are visible BEFORE the
        uint8 conversion (which would silently turn NaN into black). Non-finite output -> NonFiniteOutput (recorded reject)."""
        img = out.images[0]
        if isinstance(img, Image.Image):
            return np.asarray(img.convert("RGB"))
        img = np.asarray(img, dtype=np.float32)
        bad = ~np.isfinite(img)
        if bad.any():
            raise NonFiniteOutput(f"non-finite values in {bad.mean():.2%} of output pixels (likely fp16 overflow)")
        return (np.clip(img, 0, 1) * 255).round().astype(np.uint8)

    def precision(self):
        """Actual dtypes of the loaded components (D16: record real numerical precision, not the requested one)."""
        out = {"requested_dtype": str(self.dtype).replace("torch.", "")}
        for name in ("unet", "transformer", "vae", "text_encoder", "text_encoder_2", "text_encoder_3"):
            m = getattr(self.pipe, name, None) if self.pipe is not None else None
            if m is None:
                continue
            out[name] = module_precision(m)
        if self.load_info.get("text_encoder_precision"):         # encoders are freed before generation; recorded at encode time
            out["text_encoders"] = self.load_info["text_encoder_precision"]
        if self.cfg.get("quantize_transformer"):
            out["quantization"] = self.cfg["quantize_transformer"]
        return out

    def vae_roundtrip(self, rgb):
        import torch
        vae = self.pipe.vae
        dt = next(vae.parameters()).dtype
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float().div(127.5).sub(1).to(self.device)
        H, W = rgb.shape[:2]
        m = 16
        Hp, Wp = _ceil(H, m), _ceil(W, m)
        x = torch.nn.functional.pad(x, (0, Wp - W, 0, Hp - H), mode="reflect")
        with torch.no_grad():
            vae32 = vae.to(torch.float32)
            lat = vae32.encode(x).latent_dist.mode()
            y = vae32.decode(lat).sample
            vae.to(dt)
        y = ((y[0, :, :H, :W].clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
        return y

    def free(self):
        self.pipe = None
        _free()


class SDXLBackend(Backend):
    key = "sdxl_base_1_0"

    def encode(self, prompts):
        return [{"prompt": p} for p in prompts]            # whole pipeline fits: encoding happens in generate()

    def load_denoiser(self):
        import torch
        from diffusers import StableDiffusionXLPipeline
        if "pipe" in self.over:
            self.pipe = self.over["pipe"]
        else:
            self.pipe = StableDiffusionXLPipeline.from_pretrained(self.paths["main"], torch_dtype=self.dtype, variant="fp16",
                                                                  use_safetensors=True).to(self.device)
        self.pipe.set_progress_bar_config(disable=True)

    def generate(self, emb, W, H, seed):
        p = self.cfg["params"]
        out = self.pipe(prompt=emb["prompt"], negative_prompt=self.cfg["negative_prompt"], width=W, height=H,
                        generator=self._gen(seed), output_type="np", **p)
        return self._to_np(out)


class PixArtBackend(Backend):
    key = "pixart_sigma_512"

    def encode(self, prompts):
        import torch
        from diffusers import PixArtSigmaPipeline
        from transformers import T5Tokenizer
        if "text_encoder" in self.over:
            te, tok = self.over["text_encoder"], self.over["tokenizer"]
        else:
            te, self.load_info["t5_stream"] = stream_load_t5(self.paths["aux"], "text_encoder", self.device, self.dtype,
                                                              keep_fp32=getattr(self, "t5_keep_fp32", "auto"))   # () = attempt-1 behaviour (diagnostic only)
            tok = T5Tokenizer.from_pretrained(os.path.join(self.paths["aux"], "tokenizer"))
        self.load_info["text_encoder_precision"] = {"text_encoder": module_precision(te)}
        pipe = PixArtSigmaPipeline(tokenizer=tok, text_encoder=te, vae=None, transformer=None, scheduler=None)
        out = []
        with torch.no_grad():
            for pr in prompts:
                pe, pm, ne, nm = pipe.encode_prompt(pr, do_classifier_free_guidance=True, negative_prompt=self.cfg["negative_prompt"],
                                                    device=self.device, max_sequence_length=self.cfg["params"]["max_sequence_length"])
                out.append({"prompt_embeds": pe.cpu(), "prompt_attention_mask": pm.cpu(),
                            "negative_prompt_embeds": ne.cpu(), "negative_prompt_attention_mask": nm.cpu()})
        del pipe, te
        _free()
        return out

    def load_denoiser(self):
        from diffusers import AutoencoderKL, DPMSolverMultistepScheduler, PixArtSigmaPipeline, PixArtTransformer2DModel
        if "pipe" in self.over:
            self.pipe = self.over["pipe"]
        else:
            tr = PixArtTransformer2DModel.from_pretrained(self.paths["main"], subfolder="transformer", torch_dtype=self.dtype)
            vae = AutoencoderKL.from_pretrained(self.paths["aux"], subfolder="vae", torch_dtype=self.dtype)
            sch = DPMSolverMultistepScheduler.from_pretrained(self.paths["aux"], subfolder="scheduler")
            self.pipe = PixArtSigmaPipeline(tokenizer=None, text_encoder=None, vae=vae, transformer=tr, scheduler=sch).to(self.device)
        self.pipe.set_progress_bar_config(disable=True)

    def generate(self, emb, W, H, seed):
        p = {k: v for k, v in self.cfg["params"].items() if k != "max_sequence_length"}
        dt = self.pipe.transformer.dtype
        out = self.pipe(prompt=None, negative_prompt=None, width=W, height=H, generator=self._gen(seed), output_type="np",   # "" default conflicts with embeds
                        prompt_embeds=emb["prompt_embeds"].to(self.device, dt), prompt_attention_mask=emb["prompt_attention_mask"].to(self.device),
                        negative_prompt_embeds=emb["negative_prompt_embeds"].to(self.device, dt),
                        negative_prompt_attention_mask=emb["negative_prompt_attention_mask"].to(self.device), **p)
        return self._to_np(out)


class SD35Backend(Backend):
    key = "sd35_medium"

    def encode(self, prompts):
        import torch
        from diffusers import StableDiffusion3Pipeline
        if "encode_pipe" in self.over:
            pipe = self.over["encode_pipe"]
        else:
            pipe = StableDiffusion3Pipeline.from_pretrained(self.paths["main"], transformer=None, vae=None, torch_dtype=self.dtype,
                                                            variant="fp16").to(self.device)
        self.load_info["text_encoder_precision"] = {n: module_precision(getattr(pipe, n)) for n in ("text_encoder", "text_encoder_2", "text_encoder_3")
                                                    if getattr(pipe, n, None) is not None}
        out = []
        with torch.no_grad():
            for pr in prompts:
                pe, ne, pp, npp = pipe.encode_prompt(prompt=pr, prompt_2=None, prompt_3=None, device=self.device,
                                                     do_classifier_free_guidance=True, negative_prompt=self.cfg["negative_prompt"],
                                                     max_sequence_length=self.cfg["params"]["max_sequence_length"])
                out.append({"prompt_embeds": pe.cpu(), "negative_prompt_embeds": ne.cpu(),
                            "pooled_prompt_embeds": pp.cpu(), "negative_pooled_prompt_embeds": npp.cpu()})
        del pipe
        _free()
        return out

    def load_denoiser(self):
        from diffusers import StableDiffusion3Pipeline
        if "pipe" in self.over:
            self.pipe = self.over["pipe"]
        else:
            self.pipe = StableDiffusion3Pipeline.from_pretrained(self.paths["main"], text_encoder=None, text_encoder_2=None,
                                                                 text_encoder_3=None, tokenizer=None, tokenizer_2=None, tokenizer_3=None,
                                                                 torch_dtype=self.dtype).to(self.device)
        self.pipe.set_progress_bar_config(disable=True)

    def generate(self, emb, W, H, seed):
        p = {k: v for k, v in self.cfg["params"].items() if k != "max_sequence_length"}
        dt = self.pipe.transformer.dtype
        e = {k: v.to(self.device, dt) for k, v in emb.items()}
        out = self.pipe(prompt=None, width=W, height=H, generator=self._gen(seed), output_type="np", **e, **p)
        return self._to_np(out)


class FluxBackend(Backend):
    key = "flux1_schnell"

    def encode(self, prompts):
        import torch
        from diffusers import FluxPipeline
        if "encode_pipe" in self.over:
            pipe = self.over["encode_pipe"]
        else:
            # R3-D24 (proposed 2026-11-23): FLUX's T5-XXL is stored in bf16. from_pretrained(torch_dtype=fp16) builds the whole
            # converted encoder in CPU RAM (~11.5 GB with 'wo' in fp32) before .to(cuda); the run-3 FLUX stage was killed
            # without a Python exception (likely RAM). 'stream' loads it tensor by tensor straight to the GPU with the same
            # dtypes (fp16, 'wo' fp32 = transformers' _keep_in_fp32_modules), as PixArt does. 'from_pretrained' = the old
            # route, kept for the equivalence tests only.
            route = getattr(self, "t5_route", "stream")
            kw = {}
            if route == "stream":
                kw["text_encoder_2"], self.load_info["t5_stream"] = stream_load_t5(
                    self.paths["main"], "text_encoder_2", self.device, self.dtype, keep_fp32=getattr(self, "t5_keep_fp32", "auto"))
            elif route != "from_pretrained":
                raise ValueError(f"unknown t5_route {route!r}")
            self.load_info["t5_route"] = route
            pipe = FluxPipeline.from_pretrained(self.paths["main"], transformer=None, vae=None, torch_dtype=self.dtype, **kw).to(self.device)
        self.load_info["text_encoder_precision"] = {n: module_precision(getattr(pipe, n)) for n in ("text_encoder", "text_encoder_2")
                                                    if getattr(pipe, n, None) is not None}
        out = []
        with torch.no_grad():
            for pr in prompts:
                pe, pp, _ids = pipe.encode_prompt(prompt=pr, prompt_2=None, device=self.device,
                                                 max_sequence_length=self.cfg["params"]["max_sequence_length"])
                out.append({"prompt_embeds": pe.cpu(), "pooled_prompt_embeds": pp.cpu()})
        del pipe
        _free()
        return out

    def load_denoiser(self):
        import torch
        from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, FluxPipeline, FluxTransformer2DModel
        if "pipe" in self.over:
            self.pipe = self.over["pipe"]
        else:
            tdir = os.path.join(self.paths["main"], "transformer")
            cfg = FluxTransformer2DModel.load_config(tdir)
            with torch.device("meta"):
                tr = FluxTransformer2DModel.from_config(cfg)
            q = getattr(self, "quantize", "nf4")        # 'none' = tests on CPU without bitsandbytes (same fp16 compute dtype)
            if q == "nf4":
                self.load_info["nf4_linear_layers"] = replace_linear_nf4(tr, self.dtype)
                hook = nf4_linear_hook(self.dtype, self.device)
            elif q == "none":
                hook = None
            else:
                raise ValueError(f"unknown quantize {q!r}")
            self.load_info["transformer_quantization"] = q
            self.load_info["transformer_stream"] = stream_load(tr, shard_files(tdir), self.device, self.dtype, linear_hook=hook)
            vae = AutoencoderKL.from_pretrained(self.paths["main"], subfolder="vae", torch_dtype=torch.float32).to(self.device)
            sch = FlowMatchEulerDiscreteScheduler.from_pretrained(self.paths["main"], subfolder="scheduler")
            self.pipe = FluxPipeline(scheduler=sch, vae=vae, text_encoder=None, tokenizer=None, text_encoder_2=None,
                                     tokenizer_2=None, transformer=tr)
        self.load_info["vae_decode"] = "latents cast to the VAE dtype before decoding (R3-D25)"
        self.pipe.set_progress_bar_config(disable=True)

    def generate(self, emb, W, H, seed):
        p = dict(self.cfg["params"])
        out = self.pipe(prompt=None, width=W, height=H, generator=self._gen(seed), output_type="latent",
                        prompt_embeds=emb["prompt_embeds"].to(self.device, self.dtype),
                        pooled_prompt_embeds=emb["pooled_prompt_embeds"].to(self.device, self.dtype), **p)
        return self._to_np(types.SimpleNamespace(images=self.decode_latents(out.images, W, H)))

    def decode_latents(self, packed, W, H):
        """R3-D25 (proposed 2026-11-24). The VAE is loaded in float32 on purpose (load_denoiser), the transformer computes in
        float16. diffusers 0.42.1 FluxPipeline (pipeline_flux.py, after the denoising loop) moves the latents to the VAE's
        DEVICE but not its DTYPE, so vae.decode received float16 latents and raised 'Input type (c10::Half) and bias type
        (float) should be the same' for all 60 v9 FLUX images. This repeats the pipeline's own steps (unpack, / scaling_factor
        + shift_factor, vae.decode, postprocess to 'np'), with ONE change: the latents are cast to the VAE's dtype first."""
        import torch
        pipe, vae = self.pipe, self.pipe.vae
        w = next(vae.parameters())
        lat = pipe._unpack_latents(packed, H, W, pipe.vae_scale_factor).to(device=w.device, dtype=w.dtype)
        lat = (lat / vae.config.scaling_factor) + vae.config.shift_factor
        with torch.no_grad():
            img = vae.decode(lat, return_dict=False)[0]
        return pipe.image_processor.postprocess(img, output_type="np")


BACKENDS = {b.key: b for b in (SDXLBackend, PixArtBackend, SD35Backend, FluxBackend)}


# ----------------------------------------------------------------------------------------- rows
def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def library_versions():
    v = {}
    for m in ("torch", "diffusers", "transformers", "accelerate", "bitsandbytes", "safetensors", "huggingface_hub", "PIL", "numpy"):
        try:
            v[m] = __import__(m).__version__
        except Exception:
            v[m] = None
    try:
        import torch
        v["cuda_device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        pass
    return v


def make_rows(sel, native, src_path, out_root, base, gen_info, versions):
    """-> (F row, A row) or (None, reject). Writes native PNG, source-size PNG master, E1 JPEG."""
    w, h = sel["source_width"], sel["source_height"]
    std = float(native.astype(np.float32).mean(2).std())
    if not np.isfinite(std) or std < UNIFORM_STD_MIN:
        return None, {"stage": "generation_output", "reason": f"near-uniform output (grey std {std:.2f} < {UNIFORM_STD_MIN})"}
    with Image.open(src_path) as im:
        src_rgb = np.asarray(im.convert("RGB"))
    if src_rgb.shape[:2] != (h, w):
        return None, {"stage": "source", "reason": f"source size {src_rgb.shape[1]}x{src_rgb.shape[0]} != annotation {w}x{h}"}
    spec, why = source_jpeg_spec(src_path)
    if spec is None:
        return None, {"stage": "source", "reason": why}
    if is_chroma_free(src_rgb):
        return None, {"stage": "source", "reason": "source photo is effectively greyscale (colour shortcut)"}
    f_rgb, geo = to_source_size(native, w, h, gen_info["scale"])
    gen, split, cid = sel["generator"], sel["split"], sel["coco_id"]
    d = os.path.join(out_root, "f2", gen, split)
    os.makedirs(d, exist_ok=True)
    stem = f"{cid:012d}"
    p_native, p_master, p_e1 = (os.path.join(d, f"{stem}__native.png"), os.path.join(d, f"{stem}.png"), os.path.join(d, f"{stem}__e1.jpg"))
    Image.fromarray(native).save(p_native); Image.fromarray(f_rgb).save(p_master)
    jb = encode_e1(f_rgb, spec)
    with open(p_e1, "wb") as g:
        g.write(jb)
    dec = np.asarray(Image.open(io.BytesIO(jb)).convert("RGB"))
    rel = lambda p: os.path.relpath(p, base).replace("\\", "/")
    m = MODELS[gen]
    common = {"dataset": "aawf_f2", "group_id": sel["group_id"], "coco_id": str(cid), "split": split, "split_rule": sel["split_rule"],
              "selection_salt": sel["selection_salt"], "category": None, "mask_type": None}
    sid_f = f"aawf_f2/{gen}/{split}/{stem}"
    sid_a = f"aawf_f2/source/{split}/{stem}"
    with open(src_path, "rb") as g:
        src_bytes = g.read()
    F = {**common, "image_class": "F", "edit_kind": "fully_ai", "edit_family": "full_generation", "variant": f"f2:{gen}",
         "method": f"f2:{gen}", "generator": gen, "generator_repo": m["repo"], "generator_revision": m["revision"],
         "generator_aux": {"repo": m.get("aux_repo"), "revision": m.get("aux_revision")} if m.get("aux_repo") else None,
         "generator_family": m["family"], "generator_licence": m["licence"], "quantization": m.get("quantize_transformer"),
         "sample_id": sid_f, "paired_with": sid_a, "prompt": sel["prompt"], "caption_index": sel["caption_index"],
         "negative_prompt": m["negative_prompt"], "seed": sel["seed"], "params": m["params"],
         "gen_width": gen_info["W"], "gen_height": gen_info["H"], **geo, "dtype": gen_info["dtype"],
         "seconds": gen_info["seconds"], "versions": versions,
         "image_path": rel(p_e1), "master_path": rel(p_master), "native_path": rel(p_native),
         "encoding_policy": "E1", "e1_qtables_match": e1_identity(jb, spec), "jpeg_subsampling": spec["subsampling"],
         "jpeg_progressive": spec["progressive"], "width": w, "height": h, "format": "JPEG", "file_bytes": len(jb),
         "sha256": sha256_bytes(jb), "pixel_md5": hashlib.md5(dec.tobytes()).hexdigest(),
         "master_sha256": sha256_bytes(open(p_master, "rb").read()), "output_grey_std": round(std, 2),
         "pairing_status": "ok", "validation_path": "f2_builder_v1"}
    A = {**common, "image_class": "A", "edit_kind": "authentic", "edit_family": "none", "variant": "f2_source", "method": "coco:train2017",
         "generator": "none", "source": "COCO train2017 (original file, unchanged)", "sample_id": sid_a, "paired_with": sid_f,
         "paired_generator": gen, "image_path": rel(src_path), "encoding_policy": "E1 (original single-compressed JPEG)",
         "width": w, "height": h, "format": "JPEG", "file_bytes": len(src_bytes), "sha256": sha256_bytes(src_bytes),
         "pixel_md5": hashlib.md5(src_rgb.tobytes()).hexdigest(), "license_id": sel["license_id"], "license_name": sel["license_name"],
         "flickr_url": sel["flickr_url"], "source_url": sel["source_url"], "jpeg_subsampling": spec["subsampling"],
         "jpeg_progressive": spec["progressive"], "pairing_status": "ok", "validation_path": "f2_builder_v1"}
    if split.startswith("testing_candidate"):
        F["frozen_test_status"] = A["frozen_test_status"] = "candidate_pending_approval"
    return (F, A), None


def fetch_source(sel, out_dir, session=None, timeout=60):
    """Download the COCO train2017 source photo (once); returns local path."""
    import requests
    p = os.path.join(out_dir, sel["source_file"])
    if os.path.exists(p) and os.path.getsize(p) > 0:
        return p
    os.makedirs(out_dir, exist_ok=True)
    s = session or requests
    r = s.get(sel["source_url"], timeout=timeout)
    r.raise_for_status()
    tmp = p + ".part"
    with open(tmp, "wb") as g:
        g.write(r.content)
    os.replace(tmp, p)
    return p


EMB_VERSION = "v2"     # v2 = T5 'wo' kept in fp32 (run 3 recovery); v1 embeddings (attempt 1) are never reused


def emb_path(emb_dir, model_key, coco_id):
    return os.path.join(emb_dir, f"{model_key}_{EMB_VERSION}_{coco_id}.pt")


def run_generator(model_key, sels, backend, src_dir, out_root, base, emb_dir, PR, unit_size=10, log=print, versions=None):
    """Resumable: prompts are encoded once (saved per photo), then units of `unit_size` photos are generated,
    each completed with PR.complete('f2gen', (model_key, unit_index), rows/rejects)."""
    import torch
    versions = versions or library_versions()
    sels = sorted(sels, key=lambda s: s["rank_in_generator"])
    units = [sels[i:i + unit_size] for i in range(0, len(sels), unit_size)]
    pending = [k for k in range(len(units)) if not PR.done("f2gen", (model_key, k))]
    if not pending:
        log(f"{model_key}: all {len(units)} units already done")
        _require_accepted(model_key, PR, {})
        return {"units": len(units), "pending": 0}
    os.makedirs(emb_dir, exist_ok=True)
    need = [s for k in pending for s in units[k] if not os.path.exists(emb_path(emb_dir, model_key, s["coco_id"]))]
    meas = {}
    if need:
        with Meter("encode") as m:
            embs = backend.encode([s["prompt"] for s in need])
            for s, e in zip(need, embs):
                torch.save(e, emb_path(emb_dir, model_key, s["coco_id"]))
        meas["encode"] = {**m.res, "embedding_validity": embedding_validity(embs),
                          "text_encoder_precision": backend.load_info.get("text_encoder_precision"),
                          "t5_stream": backend.load_info.get("t5_stream"), "t5_route": backend.load_info.get("t5_route"),
                          "emb_version": EMB_VERSION}
        log(f"{model_key}: encoded {len(need)} prompts {m.res} | validity {meas['encode']['embedding_validity']}")
    with Meter("load_denoiser") as m:
        backend.load_denoiser()
    meas["load_denoiser"] = {**m.res, **backend.load_info}
    try:
        meas["precision"] = backend.precision()
    except Exception as ex:
        meas["precision"] = {"error": f"{type(ex).__name__}: {ex}"}
    log(f"{model_key}: denoiser loaded {meas['load_denoiser']}")
    gen_times = []
    for k in pending:
        rows, rej = [], []
        with Meter(f"unit{k}") as mu:
            for s in units[k]:
                try:
                    src = fetch_source(s, src_dir)
                    W, H, scale = generation_size(model_key, s["source_width"], s["source_height"])
                    emb = torch.load(emb_path(emb_dir, model_key, s["coco_id"]))
                    if embedding_validity([emb])["non_finite"]:             # invalid prompt encoding: never sent to the denoiser
                        raise NonFiniteEmbedding("non-finite values in the prompt embedding (text encoder overflow)")
                    t0 = time.time()
                    with torch.no_grad():
                        native = backend.generate(emb, W, H, s["seed"])
                    sec = time.time() - t0; gen_times.append(sec)
                    res, why = make_rows(s, native, src, out_root, base,
                                         {"W": W, "H": H, "scale": scale, "dtype": str(backend.dtype).replace("torch.", ""), "seconds": round(sec, 2)},
                                         versions)
                except NonFiniteEmbedding as ex:
                    res, why = None, {"stage": "text_encoding", "reason": f"NonFiniteEmbedding: {ex}", "invalid_output": True}
                except NonFiniteOutput as ex:                   # D16: invalid numbers detected before uint8 conversion
                    res, why = None, {"stage": "generation_output", "reason": f"NonFiniteOutput: {ex}", "invalid_output": True}
                except Exception as ex:                         # recorded, never silently dropped
                    res, why = None, {"stage": "generation", "reason": f"{type(ex).__name__}: {str(ex)[:300]}"}
                if res:
                    rows += list(res)
                else:
                    rej.append({**{k2: s[k2] for k2 in ("coco_id", "group_id", "generator", "split", "prompt", "seed")}, **why})
        PR.complete("f2gen", (model_key, k), {"rows": rows, "rejects": rej}, {"measure": mu.res, "made": len(rows) // 2, "rejected": len(rej)})
        log(f"{model_key} unit {k}: made {len(rows) // 2}, rejected {len(rej)}, {mu.res}")
        if k == pending[0] and not rows and rej and rej[0]["stage"] == "generation" and len({(r["stage"], r["reason"]) for r in rej}) == 1:
            out = generator_outcome(PR, model_key)
            raise SystematicGenerationFailure(
                f"{model_key}: unit {k} produced 0 images; all {len(rej)} attempts failed with the same exception "
                f"[{rej[0]['stage']}] {rej[0]['reason'][:160]} - remaining units not attempted", out, meas)
    meas["sec_per_image"] = {"median": round(float(np.median(gen_times)), 2) if gen_times else None, "n": len(gen_times)}
    rj = [r for r in PR.gather_done("f2gen", "rejects") if r.get("generator") == model_key]
    meas["invalid_outputs"] = {"non_finite": sum(1 for r in rj if r.get("invalid_output") and r.get("stage") == "generation_output"),
                               "non_finite_embedding": sum(1 for r in rj if r.get("stage") == "text_encoding"),
                               "near_uniform": sum(1 for r in rj if "near-uniform" in r.get("reason", "")), "rejects_total": len(rj)}
    meas["outcome"] = _require_accepted(model_key, PR, meas)
    return {"units": len(units), "pending_done": len(pending), "measure": meas}


def generator_outcome(PR, model_key):
    """Accepted images and rejects of one generator over its finished units (forgotten units excluded)."""
    import collections
    rows = [r for r in PR.gather_done("f2gen", "rows") if r.get("generator") == model_key and r.get("image_class") == "F"]
    rej = [r for r in PR.gather_done("f2gen", "rejects") if r.get("generator") == model_key]
    why = collections.Counter(f"[{r.get('stage')}] {(r.get('reason') or '')[:160]}" for r in rej)
    return {"accepted": len(rows), "rejects": len(rej), "reject_reasons": dict(why.most_common(5)),
            "all_rejects_same_reason": len(why) == 1, "units_done": sum(1 for u in PR.info("f2gen") if u["unit"][1] == model_key)}


def _require_accepted(model_key, PR, meas):
    out = generator_outcome(PR, model_key)
    if out["units_done"] and out["accepted"] == 0:
        top = next(iter(out["reject_reasons"]), "no reject recorded")
        raise NoAcceptedImages(f"{model_key}: 0 accepted images in {out['units_done']} finished units ({out['rejects']} rejects; "
                               f"{'all' if out['all_rejects_same_reason'] else 'most common'}: {top})", out, meas)
    return out


def run_vae_control(model_key, backend, a_rows, src_base, out_root, base, PR, log=print):
    """Real source photos through this model's VAE (encode -> decode, no generation). Diagnostic only."""
    if PR.done("f2vae", (model_key,)):
        return
    rows = []
    with Meter("vae_control") as m:
        for a in a_rows:
            rgb = np.asarray(Image.open(os.path.join(src_base, a["image_path"])).convert("RGB"))
            y = backend.vae_roundtrip(rgb)
            spec, _ = source_jpeg_spec(os.path.join(src_base, a["image_path"]))
            d = os.path.join(out_root, "f2_vae_control", model_key)
            os.makedirs(d, exist_ok=True)
            stem = f"{int(a['coco_id']):012d}"
            Image.fromarray(y).save(os.path.join(d, f"{stem}.png"))
            jb = encode_e1(y, spec)
            p = os.path.join(d, f"{stem}__e1.jpg")
            open(p, "wb").write(jb)
            rows.append({"dataset": "aawf_f2_vae_control", "image_class": "VAE_ROUNDTRIP", "vae_of": model_key,
                         "group_id": a["group_id"], "coco_id": a["coco_id"], "split": a["split"],
                         "sample_id": f"aawf_f2_vae/{model_key}/{stem}", "paired_with": a["sample_id"],
                         "image_path": os.path.relpath(p, base).replace("\\", "/"), "width": y.shape[1], "height": y.shape[0],
                         "format": "JPEG", "file_bytes": len(jb), "encoding_policy": "E1",
                         "note": "diagnostic only: real photo encoded and decoded by the generator's VAE; not a training class"})
    PR.complete("f2vae", (model_key,), {"rows": rows}, {"measure": m.res})
    log(f"{model_key}: VAE control {len(rows)} images {m.res}")


@contextlib.contextmanager
def hf_token_env(token):
    """Expose the token to huggingface_hub for the block only; never printed."""
    old = os.environ.get("HF_TOKEN")
    if token:
        os.environ["HF_TOKEN"] = token
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("HF_TOKEN", None)
        else:
            os.environ["HF_TOKEN"] = old


def _blob_links(cache_dir):
    """{resolved target: [link]} for every per-repo blob symlink in the HF cache."""
    out = {}
    for d in glob.glob(os.path.join(cache_dir, "models--*", "blobs")):
        for f in os.listdir(d):
            q = os.path.join(d, f)
            if os.path.islink(q):
                out.setdefault(os.path.realpath(q), []).append(q)
    return out


def delete_model_cache(cache_dir, repo):
    """Remove one repo from the HF cache after its generator is done (frees VM disk). Returns bytes freed.
    v10: recent huggingface_hub versions keep Xet-downloaded files in a cache-wide store (<cache_dir>/blobs/xx/<hash>) and
    make the repo's blobs/<etag> a symlink to it, so deleting models--<repo> alone left the weights on disk. Store files
    that only this repo referenced are deleted too (with their .refs manifest); files another cached repo links to stay."""
    d = os.path.join(cache_dir, "models--" + repo.replace("/", "--"))
    store = os.path.realpath(os.path.join(cache_dir, "blobs"))
    mine = [t for t, links in _blob_links(cache_dir).items() if any(l.startswith(d + os.sep) for l in links)]
    n = dir_bytes(d)
    shutil.rmtree(d, ignore_errors=True)
    still = _blob_links(cache_dir)
    for t in mine:
        if t.startswith(store + os.sep) and t not in still and os.path.isfile(t):
            n += os.path.getsize(t)
            os.remove(t)
            if os.path.exists(t + ".refs"):
                os.remove(t + ".refs")
    return n

"""R3-D9: are the SDXL and PixArt-Sigma VAEs the same decoder? Tensor-level comparison at the PINNED run-3 revisions.

    python vae_equivalence.py <cache_dir> <out_json>

Downloads (public, no token) vae/config.json + vae/diffusion_pytorch_model.safetensors of both repos, then compares
config fields, tensor names, shapes, dtypes, exact equality and max |difference| (one tensor at a time, low memory).
SD3.5 and FLUX VAEs are gated (no token on the laptop): their file hashes from run 3 are recorded instead.
"""
import hashlib, json, os, sys
import numpy as np

try:
    import truststore; truststore.inject_into_ssl()
except Exception:
    pass
from huggingface_hub import hf_hub_download
from safetensors import safe_open

cache, out = sys.argv[1], sys.argv[2]
SRC = {"sdxl_base_1_0": ("stabilityai/stable-diffusion-xl-base-1.0", "462165984030d82259a11f4367a4eed129e94a7b"),
       "pixart_sigma_512": ("PixArt-alpha/pixart_sigma_sdxlvae_T5_diffusers", "2c17b4e85261cd549b4068d086b7c2ba9d468e9f")}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


files, cfg = {}, {}
for k, (repo, rev) in SRC.items():
    c = hf_hub_download(repo, "vae/config.json", revision=rev, cache_dir=cache)
    w = hf_hub_download(repo, "vae/diffusion_pytorch_model.safetensors", revision=rev, cache_dir=cache)
    files[k] = {"repo": repo, "revision": rev, "weights": w, "weights_sha256": sha(w), "bytes": os.path.getsize(w)}
    cfg[k] = json.load(open(c))
ign = {"_name_or_path", "_diffusers_version", "_class_name"}
keys = sorted((set(cfg["sdxl_base_1_0"]) | set(cfg["pixart_sigma_512"])) - ign)
cfg_diff = {k: (cfg["sdxl_base_1_0"].get(k), cfg["pixart_sigma_512"].get(k)) for k in keys if cfg["sdxl_base_1_0"].get(k) != cfg["pixart_sigma_512"].get(k)}
a, b = safe_open(files["sdxl_base_1_0"]["weights"], "np"), safe_open(files["pixart_sigma_512"]["weights"], "np")
na, nb = set(a.keys()), set(b.keys())
per, n_equal, max_abs, n_params = {}, 0, 0.0, 0
for k in sorted(na & nb):
    x, y = a.get_tensor(k), b.get_tensor(k)
    if x.shape != y.shape:
        per[k] = {"shape": [list(x.shape), list(y.shape)]}; continue
    d = float(np.max(np.abs(x.astype(np.float64) - y.astype(np.float64)))) if x.size else 0.0
    eq = bool(np.array_equal(x, y)) and x.dtype == y.dtype
    n_equal += eq; max_abs = max(max_abs, d); n_params += x.size
    if not eq:
        per[k] = {"dtype": [str(x.dtype), str(y.dtype)], "max_abs_diff": d}
meta = {"sdxl_base_1_0": a.metadata(), "pixart_sigma_512": b.metadata()}
res = {"files": {k: {kk: v for kk, v in f.items() if kk != "weights"} for k, f in files.items()},
       "config_differences": cfg_diff, "config_sdxl": {k: cfg["sdxl_base_1_0"].get(k) for k in keys},
       "tensor_names_only_in_sdxl": sorted(na - nb), "tensor_names_only_in_pixart": sorted(nb - na),
       "n_common_tensors": len(na & nb), "n_bitwise_equal": n_equal, "n_params_compared": n_params,
       "max_abs_diff_over_all_tensors": max_abs, "unequal_tensors_first_20": dict(list(per.items())[:20]), "n_unequal": len(per),
       "safetensors_metadata": meta}
res["verdict"] = ("IDENTICAL (bitwise)" if not per and na == nb and not cfg_diff else
                  "NUMERICALLY EQUIVALENT (max |diff| <= 1e-6, same names/shapes/config)" if na == nb and max_abs <= 1e-6 and not cfg_diff and all("shape" not in v for v in per.values()) else
                  "DIFFERENT")
res["not_compared"] = {"sd35_medium vs flux1_schnell": "gated repos (no token on the laptop); run-3 file sha256 differ (8f53304a... vs f5b59a26...), "
                                                         "both 16 latent channels, 83,819,683 parameters; treated as separate decoders, FLUX is exploratory only"}
json.dump(res, open(out, "w"), indent=1, default=str)
print(json.dumps({k: res[k] for k in ("verdict", "config_differences", "n_common_tensors", "n_bitwise_equal", "n_unequal", "max_abs_diff_over_all_tensors",
                                      "tensor_names_only_in_sdxl", "tensor_names_only_in_pixart")}, indent=1, default=str))
print({k: (v["weights_sha256"][:16], v["bytes"]) for k, v in res["files"].items()})

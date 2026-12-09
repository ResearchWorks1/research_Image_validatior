"""R3-D10-b core (v2, erratum R3-D10b-E1): configuration v2 (resources/config.json, sha256 verified; the frozen v1 config is kept byte-identical as
resources/config_v1_frozen.json), decoder bank definitions, finite-sample thresholds,
folds, image variants (matched E1, equal blur, robustness, AAWF-F1-matched), bank rules (s_cross / s_deploy). SUPPORTING, exploratory."""
from __future__ import annotations

import hashlib
import json
import os

import cv2
import numpy as np

from aawf_f1 import core as F1
from aawf_r3d9 import core as K9

CONFIG_SHA256 = "8e0b448a2068b778015926e507133171451c67dd283424d0628541b7f033c272"          # v2 = v1 + erratum E1 (approved 2026-11-27)
V1_CONFIG_SHA256 = "cbdceb600f57aaadda091093de19a8e9cdde74f48e842a9386b2bf2fb7e9ae90"       # original frozen config (preserved, provenance only)
_CFG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resources", "config.json")
_V1_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resources", "config_v1_frozen.json")


def config_text():
    return open(_CFG_PATH, encoding="utf-8").read()


def config_sha256():
    return hashlib.sha256(config_text().encode()).hexdigest()


def verify_config():
    assert config_sha256() == CONFIG_SHA256, "R3-D10-b config differs from the frozen config v2 8e0b448a... (erratum E1): refusing"
    assert hashlib.sha256(open(_V1_PATH, encoding="utf-8").read().encode()).hexdigest() == V1_CONFIG_SHA256, "preserved v1 config (cbdceb60...) altered: refusing"
    c = json.loads(config_text())
    assert c["erratum"]["supersedes_config_sha256"] == V1_CONFIG_SHA256 and c["criteria"]["B1"]["max_fpr"] == 0.10
    return c


CFG = verify_config()
CRIT = CFG["criteria"]
SEEDS_NONE = True                       # deterministic apart from the sha256 cross-fit folds
B = 2000
ALPHA = 0.05                            # primary training operating point (erratum E1; v1 used 0.10)
ALPHA_DIAG = 0.10                       # original v1 operating point: secondary diagnostic only, never in a criterion

# decoder bank (pinned; SD3.5 / FLUX gated)
AES = {"sdxl_vae": {"repo": "stabilityai/stable-diffusion-xl-base-1.0", "subfolder": "vae", "revision": "462165984030d82259a11f4367a4eed129e94a7b",
                    "weights_sha256": "1598f3d24932bcfe6634e8b618ea1e30ab1d57f5aad13a6d2de446d2199f2341", "gated": False},
       "pixart_sigma_vae": {"repo": "PixArt-alpha/pixart_sigma_sdxlvae_T5_diffusers", "subfolder": "vae", "revision": "2c17b4e85261cd549b4068d086b7c2ba9d468e9f",
                            "weights_sha256": "1b909373b28f2137098b0fd9dbc6f97f8410854f31f84ddc9fa04b077b0ace2c", "gated": False},
       "sd35_medium_vae": {"repo": "stabilityai/stable-diffusion-3.5-medium", "subfolder": "vae", "revision": "b940f670f0eda2d07fbb75229e779da1ad11eb80",
                           "weights_sha256": None, "gated": True},
       "flux1_vae": {"repo": "black-forest-labs/FLUX.1-schnell", "subfolder": "vae", "revision": "169573f54945f633efbe126a40a5676b4228363c",
                     "weights_sha256": None, "gated": True}}
BANK = ["sdxl_vae", "pixart_sigma_vae", "sd35_medium_vae"]
HELD_OUT_AE = "flux1_vae"
OWN = {"sdxl_base_1_0": "sdxl_vae", "pixart_sigma_512": "pixart_sigma_vae", "sd35_medium": "sd35_medium_vae", "flux1_schnell": "flux1_vae"}
assert set(BANK) == set(CFG["aes"]["bank_training"]) and HELD_OUT_AE.startswith("flux")

EQUAL_BLUR = CFG["criteria"]["B2"]["sigmas"]
ROBUST = CFG["criteria"]["B3"]["conditions"]
F1_MATCHED = ["clean", "blur0.4", "blur0.8", "jpeg60", "jpeg80", "down0.5", "down0.75"]
PRIMARY_GENS = CFG["criteria"]["B1"]["gens"]


def bank_cross(gen):
    """identical bank for BOTH classes of a photo of generator `gen`: training bank minus the generator's own decoder."""
    return [a for a in BANK if a != OWN[gen]]


def bank_deploy():
    return list(BANK)                     # FLUX AE never included


# ------------------------------------------------------------------------------------------------ image variants (all in memory)
def variants(p, raw, set_name, with_f1_matched=True):
    """-> dict variant -> uint8 RGB. Identical processing for both classes within every pair."""
    decA = K9.load(raw, p["A"]); src = os.path.join(raw, p["A"])
    e1 = lambda x: K9.reencode_e1(x, src)
    A1, F = e1(decA), K9.load(raw, p["F"])
    out = {"A1": A1, "F_e1": F}
    if set_name != "X":
        out["V"] = K9.load(raw, p["V"])
    for s in EQUAL_BLUR:                                  # equal blur: same sigma, both classes, then E1 (processing control only)
        out[f"A1b{s}"] = e1(cv2.GaussianBlur(decA, (0, 0), s))
        out[f"Fb{s}"] = e1(cv2.GaussianBlur(F, (0, 0), s))
    for c in ROBUST:                                      # identical approved degradation for both classes
        out[f"A1~{c}"] = F1.degrade(A1, c, p["group"])
        out[f"F~{c}"] = F1.degrade(F, c, p["group"])
    if with_f1_matched:                                   # AAWF-F1 conditions applied to A (not A1) and F, as in the F1 store
        for c in F1_MATCHED:
            out[f"A@{c}"] = F1.degrade(decA, c, p["group"])
            out[f"F@{c}"] = F1.degrade(F, c, p["group"])
    if p["gen"] == "sdxl_base_1_0" and set_name != "X":
        out["F_native"] = K9.load(raw, p["F"][: -len("__e1.jpg")] + "__native.png")
    return out


# ------------------------------------------------------------------------------------------------ thresholds and folds
def tau_rule(scores, alpha=ALPHA):
    """finite-sample upper-quantile rule on TRAINING authentic scores (config v2 `threshold.rule`): non-finite scores dropped; s sorted
    descending; k = floor(alpha n); tau = nextafter(s_(k+1), +inf); flagged iff score >= tau. At most k training scores are flagged and
    scores tied with s_(k+1) are never flagged. An empty training set is refused."""
    s = np.asarray(scores, float); s = np.sort(s[np.isfinite(s)])[::-1]
    if len(s) == 0:
        raise ValueError("tau_rule: no finite training authentic scores - refusing to set a threshold")
    assert 0.0 < alpha < 1.0
    k = int(np.floor(alpha * len(s) + 1e-12))
    return float(np.nextafter(s[k], np.inf))


def folds(groups, k=5, salt="tau"):
    n = len(groups)
    order = sorted(range(n), key=lambda i: hashlib.sha256(f"r3d10b|{salt}|{groups[i]}".encode()).hexdigest())
    f = np.empty(n, int)
    for r, i in enumerate(order):
        f[i] = r % k
    return f

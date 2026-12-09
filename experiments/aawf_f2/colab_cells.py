"""Cells of the AAWF-F2 Colab CPU notebook (used by build_f2.py). '@@PKG@@' is replaced by the package version."""
import os as _os

_F1 = open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "aawf_f1", "colab_cells.py"), encoding="utf-8").read()
_ns = {}
exec(compile(_F1, "f1cells", "exec"), _ns)
DEPS = _ns["DEPS"]

INTRO = r"""
# AAWF-F2: robustness-constrained adaptive weighted fusion (primary), **exploratory, CPU**
Approved 2026-11-26 (design sec. 12 frozen specification). **CPU runtime.** No new images, no new feature extraction: the verified AAWF-F1 feature files are used **read-only**. No change to the F2 gate (0.65), splits, labels or evidence.

* Reads `phase2_store/run3_validation/`, `run2_clean/`, `r3d9_aligned/` and **`aawf_fusion_p1/`** read-only (checksum-verified). Writes **only** to `phase2_store/aawf_fusion_p2/`.
* Order (enforced): config -> E4 operator measurements (in memory, both classes identically) -> **stage 0 (exact reproduction of AAWF-F1 level 0 and F1 fused scores; STOP if not exact)** -> nested source-grouped F2 on the 119 training photos -> criteria P1-P8, Holm, verdict -> **write-once freeze** -> validation / FLUX / TGIF (exploratory) -> report.
* Results are **exploratory development evidence** (the training photos influenced earlier designs). Main comparison: robust adaptive (RA) vs robust fixed (RF), same objective and threshold rule. Package `@@PKG@@`.
"""

SETUP = _ns["SETUP"]
for a, b in (("aawf_fusion_p1\"          # the ONLY Drive folder", "aawf_fusion_p2\"          # the ONLY Drive folder"),
             ('f"{BASE}/f1_out", f"{BASE}/f1_inputs", f"{BASE}/f1_raw", f"{BASE}/f1_code"', 'f"{BASE}/f2_out", f"{BASE}/f2_inputs", f"{BASE}/f2_raw", f"{BASE}/f2_code"'),
             ("aawf_f1_package", "aawf_f2_package"), ("F1_PACKAGE_INFO.json", "F2_PACKAGE_INFO.json"),
             ('"aawf_r3d9", "aawf_f1"))', '"aawf_r3d9", "aawf_f1", "aawf_f2"))'),
             ("from aawf_f1 import core as F, fusion as FU, evaluate as EV, runner as RN",
              "from aawf_f1 import core as F1, fusion as FU, runner as RN1\nfrom aawf_f2 import core as F, pipeline as PL, evaluate as EV, runner as RN"),
             ("aawf_f1/resources/config.json", "aawf_f2/resources/config.json"),
             ("write outside aawf_fusion_p1 refused", "write outside aawf_fusion_p2 refused"),
             ('f"{STORE_ROOT}/r3d8_mitigation", f"{STORE_ROOT}/r3d10a_lowlevel")', 'f"{STORE_ROOT}/r3d8_mitigation", f"{STORE_ROOT}/r3d10a_lowlevel", F1_STORE, f"{STORE_ROOT}/r3d10b_aeroblade")'),
             ('RUN3, RUN2, R3D9_STORE = f"{STORE_ROOT}/run3_validation", f"{STORE_ROOT}/run2_clean", f"{STORE_ROOT}/r3d9_aligned"',
              'RUN3, RUN2, R3D9_STORE, F1_STORE = f"{STORE_ROOT}/run3_validation", f"{STORE_ROOT}/run2_clean", f"{STORE_ROOT}/r3d9_aligned", f"{STORE_ROOT}/aawf_fusion_p1"')):
    assert a in SETUP, a
    SETUP = SETUP.replace(a, b)
SETUP = SETUP.replace('DEST = f"{STORE_ROOT}/aawf_fusion_p1"', 'DEST = f"{STORE_ROOT}/aawf_fusion_p2"')
assert 'DEST = f"{STORE_ROOT}/aawf_fusion_p2"' in SETUP

INPUTS = r"""
INPUTS = json.load(open(f"{CODE_DIR}/aawf_f2/resources/inputs.json"))
if LAPTOP_DRYRUN:                       # laptop only: the simulated F1 store is the F1 laptop smoke store (30 training photos)
    INPUTS["aawf_fusion_p1"] = json.load(open(DRY_F1_INPUTS))
for src_root, k in ((RUN3, "run3_validation"), (RUN2, "run2_clean"), (R3D9_STORE, "r3d9_aligned"), (F1_STORE, "aawf_fusion_p1")):
    for rel, want in INPUTS[k].items():
        dst = f"{INP}/{k}/{rel}"
        if not (os.path.exists(dst) and sha(dst) == want):
            os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copy2(f"{src_root}/{rel}", dst)
        assert sha(dst) == want, f"{k}/{rel}: checksum differs from the verified record - STOP and send me this"
print("inputs verified:", {k: len(INPUTS[k]) for k in ("run3_validation", "run2_clean", "r3d9_aligned", "aawf_fusion_p1")})
R3D9, F1DIR = f"{INP}/r3d9_aligned", f"{INP}/aawf_fusion_p1"
FZ9, REC9 = RN1.verify_r3d9(R3D9)
print("R3-D9 freeze verified:", REC9["freeze_sha256"][:16], "| AAWF-F1 features read-only from", F1DIR)
with tarfile.open(f"{INP}/run3_validation/work_state_gpu.tar") as t:
    G = {m.name: t.extractfile(m).read() for m in t if m.isfile() and m.name.startswith("manifests/")}
MAN = [json.loads(l) for l in G["manifests/f2_pilot_manifest.jsonl"].decode().splitlines() if l.strip()]
VAE = [json.loads(l) for l in G["manifests/f2_vae_control.jsonl"].decode().splitlines() if l.strip()]
PHOTOS = K.photos_from_manifests(MAN, VAE)
S_ph, C_ph, X_ph = K.partition(PHOTOS)
assert (len(S_ph), len(C_ph), len(X_ph)) == (119, 28, 55), (len(S_ph), len(C_ph), len(X_ph))
need = {p[t] for p in S_ph + C_ph + X_ph for t in ("A", "F")}
arch = {"f2_pilot_sources": "f2_sources", **{f"f2_pilot_{g}": f"f2/{g}" for g in K.TRAIN_GENS + [K.HELDOUT]}}
for name, rel in arch.items():
    with tarfile.open(f"{INP}/run3_validation/datasets/{name}.tar") as t:
        for m in t:
            p = f"{rel}/{m.name}"
            if m.isfile() and p in need and not os.path.exists(f"{RAW}/{p}"):
                o = os.path.abspath(f"{RAW}/{p}"); assert o.startswith(os.path.abspath(RAW) + os.sep)
                os.makedirs(os.path.dirname(o), exist_ok=True)
                with t.extractfile(m) as s_, open(o, "wb") as d_:
                    d_.write(s_.read())
miss = [p for p in need if not os.path.exists(f"{RAW}/{p}")]
assert not miss, f"{len(miss)} images missing after extraction, e.g. {miss[:3]}"
if LAPTOP_DRYRUN:                       # laptop only: never touch real validation / FLUX images; F1 smoke store conditions
    _pS, _pC = [], []
    for _g in K.TRAIN_GENS:
        _gp = [p for p in S_ph if p["gen"] == _g]; _pS += _gp[:10]; _pC += [dict(p, split="validation") for p in _gp[10:14]]
    S_ph, C_ph, X_ph = _pS, _pC, []
    for _L in (F1.K_TRAIN, F.K_TRAIN):
        _L[:] = ["clean", "blur0.8", "jpeg60", "down0.5", "noise4"]
    for _L in (F1.K_UNK, F.K_UNK):
        _L[:] = ["blur0.6", "noise2+jpeg80"]
    FU.PROTO.clear(); FU.PROTO.update({c: F1.family_vector(c) for c in F1.K_TRAIN})
    F.SEEDS[:] = [0]                    # the F1 smoke store has seed 0 only
print("photos S/C/X:", len(S_ph), len(C_ph), len(X_ph), "| K_train", F.K_TRAIN, "| K_unk", F.K_UNK)
"""

CONFIG = r"""
CFG_SHA = RN.write_config(OUT); sync_out("config"); print("config sha256:", CFG_SHA)
"""

MEASOP = r"""
t0 = time.time()
RN.compute_measop(OUT, "S", S_ph, RAW, conds=F.K_TRAIN + F.K_UNK, log=lambda m: (print(m), sync_out("E4 S")))
sync_out("E4 S"); print("E4 operator measurements (S) ready", round((time.time() - t0) / 60, 1), "min")
"""

NESTED = r"""
t0 = time.time()
FZ, SR = RN.selection(OUT, F1DIR, S_ph); sync_out("freeze")
V = SR["combined"]
print("stage 0 (exact AAWF-F1 reproduction):", {s: (r["max_abs_diff_level0_zout"], r["max_abs_diff_F1_fused"], r["ok"]) for s, r in SR["stage0"].items()})
print("FROZEN. freeze sha256:", open(f"{OUT}/freeze.sha256").read(), f"({round((time.time() - t0) / 60, 1)} min)")
print("VERDICT (training photos, nested; exploratory development data):", V["verdict"])
print("failed:", V["failed"][:20]); print("Holm:", {k: (round(v["p_holm"], 4), v["reject"]) for k, v in V["hypotheses"]["holm"].items()})
for n_ in V["notes"]:
    print("  note:", n_)
for s, r in SR["seeds"].items():
    mm = r["metrics"]
    print(f"  seed {s}: " + " | ".join(f"{a} TPR {mm[a]['K_train']['tpr']} wFPR {mm[a]['K_train']['wfpr']}" for a in ("F1M5|OP1", "F1M5|ROB10", "RF|ROB10", "RA|ROB10", "R2|ROB10")))
    print(f"     estimator: {({k: v for k, v in r['estimator'].items() if k in ('evaluable', 'leakage_auc', 'leakage_ci95', 'cell_accuracy')})}")
"""

SECOND = r"""
RN.compute_measop(OUT, "C", C_ph, RAW, conds=F.K_TRAIN + F.K_UNK); sync_out("E4 C")
if LAPTOP_DRYRUN:
    CR = RN.evaluate_set(OUT, F1DIR, "C", C_ph, R3D9, FZ9, "PSEUDO second look (laptop dry run)")
else:
    CR = RN.evaluate_set(OUT, F1DIR, "C", C_ph, R3D9, FZ9, "EXPLORATORY SECOND LOOK: photos previously evaluated in R3-D9 and AAWF-F1")
sync_out("second look")
"""

FLUX = r"""
if X_ph:
    RN.compute_measop(OUT, "X", X_ph, RAW, conds=F.K_TRAIN + F.K_UNK); sync_out("E4 X")
    XR = RN.evaluate_set(OUT, F1DIR, "X", X_ph, R3D9, FZ9, "EXPLORATORY (FLUX, unseen generator)"); sync_out("flux")
"""

TGIF = _ns["TGIF"]
TGIF = TGIF.replace('    RN.compute_features(OUT, "E", E_ph, RAW, MODELS, image_loader=lambda p, raw: {"A": K.load(raw, p["A"]), "F": K.load(raw, p["F"])})\n'
                    '    ER = RN.evaluate_E(OUT, E_ph, R3D9, FZ9, models_fn=DRY_FROZEN); sync_out("tgif")\n'
                    '    print("TGIF photos:", ER["by_variant"], "| M6 AUC by variant (first seed):", {v: x["M6"]["auc"] for v, x in list(ER["seeds"].values())[0].items()})',
                    '    _n_f1 = len(np.load(f"{F1DIR}/features/E/clean__meas.npz")["A"])\n'
                    '    assert len(E_ph) == _n_f1, f"TGIF photo set differs from AAWF-F1 ({len(E_ph)} vs {_n_f1}): E module skipped"\n'
                    '    RN.compute_measop(OUT, "E", E_ph, RAW, conds=["clean"], image_loader=lambda p, raw: {"A": K.load(raw, p["A"]), "F": K.load(raw, p["F"])})\n'
                    '    ER = RN.evaluate_E(OUT, F1DIR, E_ph, R3D9, FZ9); sync_out("tgif")\n'
                    '    print("TGIF photos:", ER["by_variant"], "| RA / RF AUC by variant (first seed):", {v: (x["RA"]["auc"], x["RF"]["auc"]) for v, x in list(ER["seeds"].values())[0].items()})')
assert "RN.evaluate_E(OUT, F1DIR" in TGIF
TGIF = "import numpy as np\n" + TGIF

REPORT = _ns["REPORT"].replace("AAWF_F1_REPORT.md", "AAWF_F2_REPORT.md").replace("AAWF-F1 PILOT COMPLETE", "AAWF-F2 PILOT COMPLETE").replace("aawf_fusion_p1 and send", "aawf_fusion_p2 and send")
assert "AAWF-F2 PILOT COMPLETE" in REPORT


def cells(pkg):
    md = lambda s: ("markdown", s.replace("@@PKG@@", pkg))
    code = lambda s: ("code", s.replace("@@PKG@@", pkg))
    return [md(INTRO), md("## 0. Runtime and dependencies"), code(DEPS),
            md("## S. Drive, package, tests, write guard"), code(SETUP),
            md("## I. Inputs (read-only, checksum-verified): run 3, run 2, frozen R3-D9 detectors, **AAWF-F1 feature store**; partitions; images for E4"), code(INPUTS),
            md("## P. Pre-registered configuration (frozen spec: criteria P1-P8, H1-H4, exact verdict rules)"), code(CONFIG),
            md("## M. E4 operator measurements M(blur(x, 0.6)) on the training photos (in memory, identical for both classes; resumable per condition)"), code(MEASOP),
            md("## N. Stage 0 (exact F1 reproduction) + nested source-grouped F2 on the training photos -> criteria, Holm, verdict -> **write-once freeze**"), code(NESTED),
            md("## C. Validation photos: **exploratory second look** (seen before; never used to tune)"), code(SECOND),
            md("## X. FLUX (exploratory only)"), code(FLUX),
            md("## E. TGIF SD2 (exploratory illustration; **no partial-edit claim**; failure here does not affect the primary results)"), code(TGIF),
            md("## R. Report and completion check"), code(REPORT)]

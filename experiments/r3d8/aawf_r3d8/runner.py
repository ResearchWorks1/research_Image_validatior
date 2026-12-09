"""R3-D8 stage functions (used by the Colab notebook and the laptop dry run). Every stage reads/writes only `out`.

Layout of `out` (synced to Drive phase2_store/r3d8_mitigation/ by the notebook):
  config.json, config.sha256                     pre-registered settings (written first)
  stage0_reproduction.json                       reproduction of the H3 result (check only)
  S/<arm>__s<seed>.json / .npz                   selection-set results (npz holds sealed probe-R features)
  selection_criteria.json, selection_frozen.json, selection_frozen.sha256     the lock
  veto_probeR.json                               probe-R veto (after the lock) + post-lock probe-R diagnostics
  C/<arm>__s<seed>.json, confirmation.json       validation confirmation (after the lock)
  flux_exploratory.json                          FLUX (after the lock; never in any rule)
  r3d8_report.json, R3D8_REPORT.md               final report
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import time

import numpy as np

from aawf_r3d8 import mitigation as M


def _w(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True, default=str)
    os.replace(tmp, path)


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def write_config(out):
    """Write the pre-registered config once; refuse to continue if a different one is already stored."""
    p = os.path.join(out, "config.json")
    txt = M.config_json()
    if os.path.exists(p) and open(p).read() != txt:
        raise RuntimeError("a DIFFERENT config.json is already stored for this experiment: refusing to continue")
    if not os.path.exists(p):
        os.makedirs(out, exist_ok=True)
        open(p, "w").write(txt)
    open(os.path.join(out, "config.sha256"), "w").write(M.config_sha256())
    M.validate_config()
    return M.config_sha256()


def _save_arrays(path, arrays):
    np.savez_compressed(path, **{k: np.asarray(v, np.float32) for k, v in arrays.items()})


def _load_arrays(path, sealed=False):
    z = np.load(path)
    return {k: z[k].astype(np.float64) for k in z.files if sealed or not k.startswith("sealed_")}


def text_embeddings(dset, clip):
    if clip is None:
        return None
    if "_text" not in dset:
        dset["_text"] = clip.texts([x["prompt"] for x in dset["recs"]])
    return dset["_text"]


def run_set(out, sub, dset, arms, clip=None, lep_items=None, B=2000, log=print, detail=True, on_done=None):
    """Evaluate arms (B0 first) on one set; resumable (an existing result file is kept)."""
    d = os.path.join(out, sub)
    os.makedirs(d, exist_ok=True)
    te = text_embeddings(dset, clip)
    b0j, b0n = os.path.join(d, "B0__s0.json"), os.path.join(d, "B0__s0.npz")
    if not os.path.exists(b0j):
        t0 = time.time()
        m, a = M.eval_arm(dset, M.ARM["B0"], 0, clip=clip, text_emb=te, lep_items=lep_items, B=B, detail=detail)
        m["seconds"] = round(time.time() - t0, 1)
        _save_arrays(b0n, a); _w(b0j, m)
        log(f"[{sub}] B0: probe-10 {m['probe10']['auc']} {m['probe10']['ci95']} ({m['seconds']} s)")
    base = _load_arrays(b0n)
    if "_boot" not in dset:
        dset["_boot"] = M.Boot(dset["groups"], B=B, seed=0)
        dset["_boot_gen"] = {g: M.Boot([gr for gr, gg in zip(dset["groups"], dset["gens"]) if gg == g], B=B, seed=0)
                             for g in sorted(set(dset["gens"].tolist()))}
    for arm in arms:
        if arm["id"] == "B0":
            continue
        for seed in arm["seeds"]:
            j = os.path.join(d, f"{arm['id']}__s{seed}.json")
            if os.path.exists(j):
                continue
            t0 = time.time()
            m, a = M.eval_arm(dset, arm, seed, clip=clip, text_emb=te, base=base, lep_items=lep_items, B=B, detail=detail)
            m["seconds"] = round(time.time() - t0, 1)
            _save_arrays(j[:-5] + ".npz", a); _w(j, m)
            sem = m.get("semantic", {})
            if on_done is not None:
                on_done(f"{sub}/{arm['id']}__s{seed}")
            log(f"[{sub}] {arm['id']} s{seed}: probe-10 {m['probe10']['auc']} | probe-C {m.get('probeC', {}).get('auc')} | "
                f"PSNR {sem.get('psnr_db')} | CLIP cos {sem.get('clip_cos_median')} ({m['seconds']} s)")


def load_results(out, sub):
    R = {}
    for j in sorted(glob.glob(os.path.join(out, sub, "*.json"))):
        m = json.load(open(j))
        R.setdefault(m["arm"], {})[m["seed"]] = m
    return R


def select_and_lock(out, arms=None):
    """Applies A1-A8 (no probe-R), Holm, the choice rule; writes the lock. Probe-R is not read here."""
    R = load_results(out, "S")
    ids = [a if isinstance(a, str) else a["id"] for a in (arms or M.ARMS)]       # ids or arm dicts
    missing = [(a, s) for a in ids for s in M.ARM[a]["seeds"] if s not in R.get(a, {})]
    assert not missing, f"selection results incomplete: {missing[:5]}"
    b0 = R["B0"][0]
    crit = M.criteria({a: R[a] for a in ids if a != "B0"}, b0)
    chosen = M.choose(crit)
    _w(os.path.join(out, "selection_criteria.json"), crit)
    lock = {"chosen": chosen, "candidates": sorted(a for a, v in crit.items() if v["candidate"]),
            "criteria_sha256": _sha(os.path.join(out, "selection_criteria.json")), "config_sha256": M.config_sha256(),
            "n_arms_tested": len(crit), "B0_S": {"probe10": b0["probe10"]["auc"], "probeC": b0.get("probeC", {}).get("auc")},
            "locked_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
            "note": "locked BEFORE probe-R, validation and FLUX results were opened"}
    h = M.write_lock(os.path.join(out, "selection_frozen.json"), lock)
    sp = os.path.join(out, "selection_frozen.sha256")
    if not os.path.exists(sp):
        open(sp, "w").write(h)
    return M.require_lock(os.path.join(out, "selection_frozen.json"), sp), crit


def _lock(out):
    return M.require_lock(os.path.join(out, "selection_frozen.json"), os.path.join(out, "selection_frozen.sha256"))


def veto(out, dset_S):
    lock = _lock(out)
    if "_boot" not in dset_S:
        dset_S["_boot"] = M.Boot(dset_S["groups"], B=2000, seed=0)
    res = {"chosen": lock["chosen"], "rule": M.CONFIG["veto_after_lock"]}
    b0 = M.probeR_pooled(_load_arrays(os.path.join(out, "S", "B0__s0.npz"), sealed=True), dset_S)
    res["B0"] = b0
    if lock["chosen"]:
        per = {s: M.probeR_pooled(_load_arrays(os.path.join(out, "S", f"{lock['chosen']}__s{s}.npz"), sealed=True), dset_S)
               for s in M.ARM[lock["chosen"]]["seeds"]}
        res["chosen_by_seed"] = per
        res["veto_passed"] = all(v["auc"] <= M.GATE for v in per.values())
    else:
        res["veto_passed"] = None
    diag = {}
    for npz in sorted(glob.glob(os.path.join(out, "S", "*.npz"))):
        a, s = os.path.basename(npz)[:-4].rsplit("__s", 1)
        diag.setdefault(a, {})[int(s)] = M.probeR_pooled(_load_arrays(npz, sealed=True), dset_S)["auc"]
    res["post_lock_diagnostic_all_arms"] = diag
    res["note"] = "post-lock diagnostic only: never used to choose or re-choose"
    _w(os.path.join(out, "veto_probeR.json"), res)
    return res


def confirm(out, dset_S, dset_C, clip=None, B=2000, log=print):
    lock = _lock(out)
    vt = json.load(open(os.path.join(out, "veto_probeR.json")))
    arms = ["B0"] + ([lock["chosen"]] if lock["chosen"] else [])
    run_set(out, "C", dset_C, [M.ARM[a] for a in arms], clip=clip, B=B, log=log, detail=False)
    if "_boot" not in dset_C:
        dset_C["_boot"] = M.Boot(dset_C["groups"], B=B, seed=0)
    res = {"chosen": lock["chosen"], "veto_passed": vt.get("veto_passed"), "rule": M.CONFIG["confirmation_C"]}
    for a in arms:
        prim, prR, prC, within = {}, {}, {}, {}
        for s in M.ARM[a]["seeds"]:
            AS = _load_arrays(os.path.join(out, "S", f"{a}__s{s}.npz"), sealed=True)
            AC = _load_arrays(os.path.join(out, "C", f"{a}__s{s}.npz"), sealed=True)
            prim[s] = M.transfer_auc(AS["X10_fit"], dset_S["y"], AC["X10_score"], dset_C["y"], dset_C["_boot"])
            prR[s] = M.transfer_auc(AS["sealed_R_fit"], dset_S["y"], AC["sealed_R_score"], dset_C["y"], dset_C["_boot"])
            if "clip_fit" in AS and "clip_score" in AC:
                prC[s] = M.transfer_auc(AS["clip_fit"], dset_S["y"], AC["clip_score"], dset_C["y"])
            within[s] = json.load(open(os.path.join(out, "C", f"{a}__s{s}.json")))["probe10"]
        res[a] = {"primary_fit_S_score_C": prim, "probeR_fit_S_score_C": prR, "probeC_fit_S_score_C": prC,
                  "within_C_oof": {s: {k: w[k] for k in ("auc", "ci95", "per_generator")} for s, w in within.items()}}
    if lock["chosen"] and vt.get("veto_passed"):
        res["status"] = M.confirmation_status(res[lock["chosen"]]["primary_fit_S_score_C"], res[lock["chosen"]]["probeR_fit_S_score_C"])
    elif lock["chosen"]:
        res["status"] = "NOT RUN AS A CONFIRMATION: the locked treatment was vetoed by probe-R (numbers reported for the record)"
    else:
        res["status"] = "NO CANDIDATE: nothing to confirm (B0 on validation reported for the record)"
    _w(os.path.join(out, "confirmation.json"), res)
    return res


def flux(out, dset_S, dset_X, clip=None, B=2000, log=print):
    lock = _lock(out)
    arms = ["B0"] + ([lock["chosen"]] if lock["chosen"] else [])
    run_set(out, "X", dset_X, [M.ARM[a] for a in arms], clip=clip, B=B, log=log, detail=False)
    if "_boot" not in dset_X:
        dset_X["_boot"] = M.Boot(dset_X["groups"], B=B, seed=0)
    res = {"use": "EXPLORATORY ONLY - never used for any rule or decision", "chosen": lock["chosen"]}
    for a in arms:
        r = {}
        for s in M.ARM[a]["seeds"]:
            AS = _load_arrays(os.path.join(out, "S", f"{a}__s{s}.npz"), sealed=True)
            AX = _load_arrays(os.path.join(out, "X", f"{a}__s{s}.npz"), sealed=True)
            mX = json.load(open(os.path.join(out, "X", f"{a}__s{s}.json")))
            r[s] = {"within_flux_oof_probe10": {k: mX["probe10"][k] for k in ("auc", "ci95")},
                    "probe10_fit_S_score_flux": M.transfer_auc(AS["X10_fit"], dset_S["y"], AX["X10_score"], dset_X["y"], dset_X["_boot"]),
                    "probeR_fit_S_score_flux": M.transfer_auc(AS["sealed_R_fit"], dset_S["y"], AX["sealed_R_score"], dset_X["y"])}
            if "clip_fit" in AS and "clip_score" in AX:
                r[s]["probeC_fit_S_score_flux"] = M.transfer_auc(AS["clip_fit"], dset_S["y"], AX["clip_score"], dset_X["y"], dset_X["_boot"])
        res[a] = r
    _w(os.path.join(out, "flux_exploratory.json"), res)
    return res


def report(out, extra=None):
    R = load_results(out, "S")
    crit = json.load(open(os.path.join(out, "selection_criteria.json")))
    lock = _lock(out)
    vt = json.load(open(os.path.join(out, "veto_probeR.json")))
    cf = json.load(open(os.path.join(out, "confirmation.json")))
    fx = json.load(open(os.path.join(out, "flux_exploratory.json")))
    st0 = json.load(open(os.path.join(out, "stage0_reproduction.json"))) if os.path.exists(os.path.join(out, "stage0_reproduction.json")) else None
    table = []
    for a in [x["id"] for x in M.ARMS]:
        if a not in R:
            continue
        for s in sorted(R[a], key=int):
            m = R[a][s]; sem = m.get("semantic", {}); lep = (m.get("lep") or {})
            table.append({"arm": a, "seed": s, "kind": M.ARM[a]["kind"], "probe10": m["probe10"]["auc"], "ci95": m["probe10"]["ci95"],
                          "vs_B0": m["probe10"].get("vs_B0"), "per_generator": {g: v["auc"] for g, v in m["probe10"]["per_generator"].items()},
                          "probeC": m.get("probeC", {}).get("auc"), "psnr": sem.get("psnr_db"), "ssim": sem.get("ssim_median"),
                          "clip_cos": sem.get("clip_cos_median"), "caption_delta": sem.get("caption_delta_mean"),
                          "phash_median": sem.get("phash_median"), "ela_corr": sem.get("ela_corr_median"),
                          "lep_ai": (lep.get("ai") or {}).get("auc") if lep.get("applicable") else "n/a (inference untouched)",
                          "lep_ai_small": (lep.get("ai") or {}).get("small_auc") if lep.get("applicable") else None,
                          "lep_non_ai": (lep.get("non_ai") or {}).get("auc") if lep.get("applicable") else None,
                          "top_features": sorted(((k, v["auc"]) for k, v in m["probe10"].get("single_feature", {}).items()), key=lambda t: -t[1])[:3]})
    rep = {"status": M.CONFIG["status"], "config_sha256": M.config_sha256(), "stage0": st0, "selection_lock": lock,
           "criteria": crit, "veto": {k: vt[k] for k in vt if k != "post_lock_diagnostic_all_arms"},
           "probeR_post_lock_diagnostic": vt.get("post_lock_diagnostic_all_arms"), "confirmation": cf, "flux_exploratory": fx,
           "S_table": table, "B0_S_detail": R["B0"][0], **(extra or {})}
    _w(os.path.join(out, "r3d8_report.json"), rep)
    open(os.path.join(out, "R3D8_REPORT.md"), "w", encoding="utf-8").write(markdown(rep))
    return rep


def markdown(rep):
    L = ["# R3-D8 shortcut-mitigation investigation: results (EXPLORATORY PILOT)", "",
         f"config sha256 `{rep['config_sha256']}`", "", rep["status"], ""]
    if rep.get("stage0"):
        c = rep["stage0"]["check"]
        L += [f"**Stage 0 reproduction:** pooled {rep['stage0']['reproduction']['pooled']['probe_auc']} "
              f"(target 0.8345; max abs diff {c['max_abs_diff']}; ok {c['ok']})", ""]
    lk = rep["selection_lock"]
    L += [f"**Locked choice:** {lk['chosen'] or 'NONE (no arm met A1-A8)'} | candidates: {lk['candidates']}", "",
          f"**Probe-R veto:** {rep['veto'].get('veto_passed')} | **Validation:** {rep['confirmation'].get('status')}", "",
          "| arm | seed | kind | probe-10 | 95% CI | Holm p | SDXL / PixArt / SD3.5 | probe-C | PSNR | CLIP cos | caption delta | pHash | ELA r | LEP-AI (small) | criteria |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in rep["S_table"]:
        cr = rep["criteria"].get(t["arm"], {})
        fails = ",".join(k for k, v in cr.get("criteria", {}).items() if not v) if cr else ""
        pg = t["per_generator"]
        L.append(f"| {t['arm']} | {t['seed']} | {t['kind']} | {t['probe10']} | {t['ci95']} | "
                 f"{round(cr['p_holm'], 4) if cr else ''} | {pg.get('sdxl_base_1_0')} / {pg.get('pixart_sigma_512')} / {pg.get('sd35_medium')} | "
                 f"{t['probeC']} | {t['psnr']} | {t['clip_cos']} | {t['caption_delta']} | {t['phash_median']} | {t['ela_corr']} | "
                 f"{t['lep_ai']} ({t['lep_ai_small']}) | {'CANDIDATE' if cr.get('candidate') else ('fails ' + fails if cr else 'baseline')} |")
    return "\n".join(L) + "\n"

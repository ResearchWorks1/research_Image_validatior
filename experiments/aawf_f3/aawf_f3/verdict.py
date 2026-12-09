"""AAWF-F3 criteria and verdict (design v5 §6.2-§6.6). Pure logic on computed metrics; no model fitting.
G1-G3 thresholds are taken verbatim from core.CRITERIA (unchanged since v1/v2).
P1 (2026-11-30): G4-G10, SELECTION-SENSITIVE, wording fill, NOT EVALUABLE secondaries, and the required comparator label
(amendment A1 rev. 2 §4). All numbers still come from core.CRITERIA; none is defined here.
P1 corrections (approved 2026-12-01; reports/AAWF_F3_P1_DECISION_REVIEW.md):
  * every decision uses exact arithmetic (aawf_f3.exact): exact means, exact percentile CI bounds, exact thresholds (the design's
    decimals), operators as written (<=, >= pass at equality; <, > fail at equality); no tolerance. Rules and thresholds unchanged;
  * G6 adds two NON-criterion reporting flags: NO DETECTION IN FAMILY (both arms), SEED-INCONSISTENT;
  * verdict status: NOT EVALUABLE / PROVISIONAL / FINAL (status_record); pending gates are never treated as passed.
Inputs may be floats (taken at their exact binary value) or exact Fractions (as produced by aawf_f3.evaluate)."""
from __future__ import annotations

from aawf_f3 import core as K, exact as X

WORDING = {
    "G4": ("Worst-condition separation below target: D-RF05's worst per-condition AUC was {x} (seed range {a}-{b}) in condition {c}, "
           "against the 0.85 target [and/or more than 0.01 below the comparator's {y}]. The operating-point gain (G1) does not extend to "
           "threshold-free separation in every condition."),
    "G8": ("Gain not shown for {head}: as a single detector, the degradation-trained {head} did not show a higher minimum-condition TPR "
           "than its clean-trained counterpart (delta {x}, Holm p {p}). The fused result cannot be attributed to {head} individually. "
           "This does not show that the head is unaffected by degradation-aware training."),
    "G9": ("Training-alone advantage not shown: equal-weight fusion of degradation-trained heads, without fusion-weight optimisation, did "
           "not exceed the clean-trained robust fixed fusion (delta {x}, Holm p {p}). The evidence therefore does not show that "
           "degradation-aware training alone outperforms fusion-weight optimisation. The primary result (G1) concerns degradation-aware "
           "training combined with the identical robust fixed fusion."),
    "ALL": "Failures are stated as 'not shown', never as 'no effect', 'equivalent' or 'harmful'.",
    "SHORTCUT": ("Allowed: 'improved robustness to the tested degradations'; 'measured smoothness reliance decreased / did not decrease "
                 "(SD1-SD3, SD5)'. Forbidden: 'shortcut eliminated', 'generator evidence demonstrated', 'gate passed'. The F2 gate stays "
                 "0.65 and the measured 0.8345 remains a FAIL."),
}
QUALIFIERS = {"G4": "WORST-CONDITION SEPARATION BELOW TARGET", "G5": "LIMITED UNSEEN-DEGRADATION GENERALISATION",
              "G6": "LIMITED UNSEEN-DEGRADATION GENERALISATION", "G7": "GENERATOR-SPECIFIC", "G8": "GAIN NOT SHOWN FOR {heads}",
              "G9": "TRAINING-ALONE ADVANTAGE NOT SHOWN", "G10": "NOT CALIBRATED", "SEL": "SELECTION-SENSITIVE"}
G6_FLAGS = {"NO_DETECTION": "NO DETECTION IN FAMILY (both arms)", "SEED_INCONSISTENT": "SEED-INCONSISTENT"}   # descriptive only


def _f(v):
    return float(X.ex(v))


# ------------------------------------------------------------------------------------------------ primary criteria (design v5 §6.2)
def g1(delta_seeds, delta_boot, holm_rejected_H1):
    d = [X.ex(v) for v in delta_seeds]
    m, lo = X.mean(d), X.percentile(delta_boot, X.Q_LO)
    ok = (X.cmp(m, ">=", "G1.min_mean_delta_min_tpr") and X.cmp(lo, ">", "G1.ci_lower_gt")
          and all(X.cmp(v, ">=", "G1.every_seed_min_delta") for v in d) and bool(holm_rejected_H1))
    return {"pass": bool(ok), "mean": _f(m), "per_seed": [_f(v) for v in d], "ci_lower": _f(lo), "holm_H1": bool(holm_rejected_H1),
            "exact": {"mean": X.s(m), "ci_lower": X.s(lo), "per_seed": [X.s(v) for v in d]}}


def g2(wfpr_seeds, increase_seeds):
    w, i = [X.ex(v) for v in wfpr_seeds], [X.ex(v) for v in increase_seeds]
    mw, mx, mi = X.mean(w), max(w), X.mean(i)
    ok = X.cmp(mw, "<=", "G2.max_mean_wfpr") and X.cmp(mx, "<=", "G2.max_seed_wfpr") and X.cmp(mi, "<=", "G2.max_mean_increase")
    return {"pass": bool(ok), "mean_wfpr": _f(mw), "max_seed_wfpr": _f(mx), "mean_increase": _f(mi),
            "per_seed_wfpr": [_f(v) for v in w], "per_seed_increase": [_f(v) for v in i],
            "exact": {"mean_wfpr": X.s(mw), "max_seed_wfpr": X.s(mx), "mean_increase": X.s(mi)}}


def g3(delta_auc_boot, delta_auc_seeds):
    lo, m = X.percentile(delta_auc_boot, X.Q_LO), X.mean(delta_auc_seeds)
    return {"pass": X.cmp(lo, ">=", "G3.clean_auc_ni_margin"), "ci_lower": _f(lo), "mean": _f(m),
            "per_seed": [_f(v) for v in delta_auc_seeds], "exact": {"ci_lower": X.s(lo), "mean": X.s(m)}}


# ------------------------------------------------------------------------------------------------ comparator label (A1 rev. 2 §4; P4)
T2_FINAL_DECISION = "PASS (reproduced at decision level; numerical exactness not established)"
T2_FINAL_EXACT = "PASS (bit-exact)"
COMPARATOR_LABELS = {T2_FINAL_DECISION: "comparator B-RF05 reproduced at decision level; numerical exactness not established",
                     T2_FINAL_EXACT: "comparator B-RF05 reproduced bit-exactly"}
GATE_STATEMENT = "F2 dataset gate unchanged: threshold 0.65, measured 0.8345, FAIL (SD4; restated in every F3 report)."


def comparator_label(t2_final):
    """The label every F3 result must carry, derived from the T2 overall final status. Anything but a T2 PASS is refused."""
    if t2_final not in COMPARATOR_LABELS:
        raise ValueError(f"T2 status {t2_final!r} does not permit an F3 comparison")
    return COMPARATOR_LABELS[t2_final]


# ------------------------------------------------------------------------------------------------ secondary criteria (design v5 §6.3)
def g4(worst_auc_D_seeds, worst_auc_B_seeds):
    d, b = X.mean(worst_auc_D_seeds), X.mean(worst_auc_B_seeds)
    floor = b - X.thr("G4.max_drop_vs_B")
    below_t, below_c = not X.cmp(d, ">=", "G4.min_mean_worst_auc"), not (d >= floor)
    return {"pass": bool(not below_t and not below_c), "mean_D": _f(d), "mean_B": _f(b), "below_target": bool(below_t),
            "below_comparator": bool(below_c), "exact": {"mean_D": X.s(d), "mean_B": X.s(b)}}


def g5(unk_wfpr_D_seeds, delta_unk_min_tpr_seeds, delta_boot):
    d = [X.ex(v) for v in delta_unk_min_tpr_seeds]
    w, md, lo = X.mean(unk_wfpr_D_seeds), X.mean(d), X.percentile(delta_boot, X.Q_LO)
    ok = (X.cmp(w, "<=", "G5.max_mean_unk_wfpr") and X.cmp(md, ">=", "G5.min_mean_delta_unk_min_tpr") and X.cmp(lo, ">", "G5.ci_lower_gt")
          and all(X.cmp(v, ">=", "G5.every_seed_min_delta") for v in d))
    return {"pass": bool(ok), "mean_unk_wfpr": _f(w), "mean_delta": _f(md), "ci_lower": _f(lo), "per_seed_delta": [_f(v) for v in d],
            "exact": {"mean_unk_wfpr": X.s(w), "mean_delta": X.s(md), "ci_lower": X.s(lo)}}


def g6_family(fpr_D, tpr_D, tpr_B):
    """One LOFO family (registered rule, mean over seeds): mean FPR_h(D) <= 0.15 and mean minTPR_h(D) >= mean minTPR_h(B); plus the
    two descriptive flags (decision review 2026-12-01; they never change pass/fail)."""
    fD, tD, tB = ([X.ex(v) for v in a] for a in (fpr_D, tpr_D, tpr_B))
    mf, mtD, mtB = X.mean(fD), X.mean(tD), X.mean(tB)
    c_fpr, c_tpr = X.cmp(mf, "<=", "G6.max_family_fpr"), bool(mtD >= mtB)
    flags = []
    if mtD == 0 and mtB == 0:
        flags.append(G6_FLAGS["NO_DETECTION"])
    bad = [s for s in range(len(fD)) if not X.cmp(fD[s], "<=", "G6.max_family_fpr") or tD[s] < tB[s]]
    if bad:
        flags.append(G6_FLAGS["SEED_INCONSISTENT"] + ": seed " + ", seed ".join(map(str, bad)))
    return {"pass": bool(c_fpr and c_tpr), "clause_fpr": bool(c_fpr), "clause_tpr": c_tpr, "mean_fpr_h_D": _f(mf), "mean_min_tpr_h_D": _f(mtD),
            "mean_min_tpr_h_B": _f(mtB), "mean_delta": _f(mtD - mtB), "flags": flags, "flags_note": "descriptive; not criteria",
            "exact": {"mean_fpr_h_D": X.s(mf), "mean_min_tpr_h_D": X.s(mtD), "mean_min_tpr_h_B": X.s(mtB), "mean_delta": X.s(mtD - mtB)}}


def g6(per_family):
    """per_family: {h: {"fpr_h_D_seeds", "min_tpr_h_D_seeds", "min_tpr_h_B_seeds"} or {"not_evaluable": reason}}.
    All four families must pass (no compensation); a NOT EVALUABLE family makes G6 NOT EVALUABLE (pass None), never a pass."""
    out, flags = {}, []
    for h in K.FAMILIES:
        r = per_family.get(h)
        if r is None or "not_evaluable" in r:
            out[h] = {"pass": None, "not_evaluable": (r or {}).get("not_evaluable", "missing")}; flags.append(None); continue
        out[h] = g6_family(r["fpr_h_D_seeds"], r["min_tpr_h_D_seeds"], r["min_tpr_h_B_seeds"]); flags.append(out[h]["pass"])
    out["pass"] = None if None in flags else all(flags)
    out["families_failing"] = [h for h in K.FAMILIES if out[h]["pass"] is False]
    out["families_not_evaluable"] = [h for h in K.FAMILIES if out[h]["pass"] is None]
    return out


def g7(per_generator):
    """per_generator: {g: {"clean_auc_D_seeds", "wfpr_D_seeds"} or {"not_evaluable": reason}}; all three generators must pass."""
    out, flags = {}, []
    for g in K.TRAIN_GENS:
        r = per_generator.get(g)
        if r is None or "not_evaluable" in r:
            out[g] = {"pass": None, "not_evaluable": (r or {}).get("not_evaluable", "missing")}; flags.append(None); continue
        a, w = X.mean(r["clean_auc_D_seeds"]), X.mean(r["wfpr_D_seeds"])
        ok = X.cmp(a, ">=", "G7.min_auc") and X.cmp(w, "<=", "G7.max_wfpr")
        out[g] = {"pass": bool(ok), "mean_clean_auc_D": _f(a), "mean_wfpr_D": _f(w), "exact": {"mean_clean_auc_D": X.s(a), "mean_wfpr_D": X.s(w)}}
        flags.append(bool(ok))
    out["pass"] = None if None in flags else all(flags)
    return out


def g8(delta_clip_seeds, delta_dino_seeds, holm_rej):
    heads = {"CLIP": (X.mean(delta_clip_seeds), holm_rej["H2"]), "DINOv2": (X.mean(delta_dino_seeds), holm_rej["H3"])}
    per = {h: {"mean_delta": _f(d), "holm_rejected": bool(r), "pass": bool(d > 0 and r), "exact": {"mean_delta": X.s(d)}} for h, (d, r) in heads.items()}
    return {"pass": all(v["pass"] for v in per.values()), "per_head": per, "heads_failed": [h for h, v in per.items() if not v["pass"]]}


def g9(delta_davg_seeds, holm_rej):
    d = X.mean(delta_davg_seeds)
    return {"pass": bool(d > 0 and holm_rej["H4"]), "mean_delta": _f(d), "holm_rejected": bool(holm_rej["H4"]), "exact": {"mean_delta": X.s(d)}}


def g10(pooled_ece_seeds, max_cond_ece_seeds):
    p, m = X.mean(pooled_ece_seeds), X.mean(max_cond_ece_seeds)
    return {"pass": X.cmp(p, "<=", "G10.max_pooled_ece") and X.cmp(m, "<=", "G10.max_condition_ece"), "mean_pooled_ece": _f(p),
            "mean_max_condition_ece": _f(m), "exact": {"mean_pooled_ece": X.s(p), "mean_max_condition_ece": X.s(m)}}


def selection_sensitive(delta_primary_mean, delta_pool_mean):
    """§6.5: pooled-K_train sensitivity arms give a mean delta min-TPR (D - B) < 0.05, or a different sign from the primary."""
    a, b = X.ex(delta_primary_mean), X.ex(delta_pool_mean)
    sign = lambda v: (v > 0) - (v < 0)
    return bool(X.cmp(b, "<", "SEL.min_delta_pool") or sign(b) != sign(a))


def fill_wording(key, **v):
    """§6.6 fixed wording with bracketed values filled in; the text is otherwise unchanged."""
    return WORDING[key].format(**v)


def verdict(T_gates_pass, G, secondary=None, selection_sensitive=False, heads_failed_G8=None, *, comparator_label, not_evaluable=None):
    """Outcome category per §6.5 (pure rule). G: {'G1','G2','G3'} results; secondary: {'G4'...'G10': True | False | None}.
    A NOT EVALUABLE secondary is never treated as a pass: its qualifier is added and it is listed under 'not_evaluable'.
    NOTE (P1 corrections): this returns the CATEGORY only; whether it is a provisional outcome or a final verdict is decided by
    status_record() from the technical gates."""
    if comparator_label not in COMPARATOR_LABELS.values():
        raise ValueError(f"missing or unknown comparator label: {comparator_label!r}")
    base = {"shortcut_statement": WORDING["SHORTCUT"], "gate_statement": GATE_STATEMENT, "comparator_label": comparator_label,
            "note": "Exploratory development-data result; implies no Tier B, CP2, deployment or shortcut elimination."}
    if not T_gates_pass:
        return {"verdict": "NOT EVALUABLE", "qualifiers": [], "not_evaluable": list(not_evaluable or []), **base}
    if not G["G1"]["pass"]:
        v = "NOT SUPPORTED"
    elif not (G["G2"]["pass"] and G["G3"]["pass"]):
        v = "PARTIAL: ROBUSTNESS AT A COST"
    else:
        v = "DEGRADATION-AWARE TRAINING SUPPORTED"
    q, ne = [], list(not_evaluable or [])
    for k, ok in (secondary or {}).items():
        if ok is None and k not in ne:
            ne.append(k)
        if not ok:
            lab = QUALIFIERS[k].format(heads=", ".join(heads_failed_G8 or ["?"]))
            if lab not in q:
                q.append(lab)
    if selection_sensitive:
        q.append(QUALIFIERS["SEL"])
    return {"verdict": v, "qualifiers": q, "not_evaluable": ne, **base}


def outcome(G, secondary, selection_sensitive, heads_failed_G8, *, comparator_label, not_evaluable=None):
    """The §6.5 category and qualifiers WITHOUT the word 'verdict' (stored as provisional_outcome until every gate passed)."""
    v = verdict(True, G, secondary, selection_sensitive, heads_failed_G8, comparator_label=comparator_label, not_evaluable=not_evaluable)
    return {"category": v.pop("verdict"), **v}


# ------------------------------------------------------------------------------------------------ gate status (decision review §4)
GATE_VALUES = ("PASS", "FAIL", "PENDING")
PRE_FREEZE_GATES = ["T0a", "T0b", "T0c", "T0d", "T1_T2", "T2c", "T3", "JOBS", "T5_S"]   # must PASS for any outcome (T2c: P2-D7, P3)
FINAL_ONLY_GATES = ["T4", "T5_CX"]                                                  # must also PASS for a FINAL verdict
GATE_NAMES = {"T0a": "T0(a) inputs", "T0b": "T0(b) test-candidate ids", "T0c": "T0(c) condition sets", "T0d": "T0(d) C/X closed before freeze",
              "T1_T2": "T1/T2 comparator reproduction", "T2c": "T2c comparator consistency with T2 (P2-D7)", "T3": "T3 completeness and isolation", "JOBS": "all jobs DONE with exact fit counts",
              "T5_S": "T5 per-image files + replay (S)", "T4": "T4 freeze before C/X", "T5_CX": "T5 per-image files (C/X)"}


def status_record(gates, oc, comparator_label):
    """gates: {gate: PASS | FAIL | PENDING} (absent = PENDING; any other value is refused). oc: outcome() or None.
    -> NOT EVALUABLE (a mandatory gate failed, or a pre-freeze gate is pending: no category is reported),
       PROVISIONAL (pre-freeze gates PASS; T4 and/or T5(C/X) pending: category only under 'provisional_outcome'),
       FINAL (every gate PASS: 'verdict')."""
    if comparator_label not in COMPARATOR_LABELS.values():
        raise ValueError(f"missing or unknown comparator label: {comparator_label!r}")
    g = {k: gates.get(k, "PENDING") for k in PRE_FREEZE_GATES + FINAL_ONLY_GATES}
    bad = {k: v for k, v in g.items() if v not in GATE_VALUES}
    if bad:
        raise ValueError(f"gate values must be PASS / FAIL / PENDING: {bad}")
    failed = [k for k, v in g.items() if v == "FAIL"]
    pending = [k for k, v in g.items() if v == "PENDING"]
    base = {"gates": g, "comparator_label": comparator_label, "gate_statement": GATE_STATEMENT, "shortcut_statement": WORDING["SHORTCUT"]}
    if failed or any(k in pending for k in PRE_FREEZE_GATES) or oc is None:
        why = [f"{GATE_NAMES[k]}: FAIL" for k in failed] + [f"{GATE_NAMES[k]}: PENDING" for k in pending if k in PRE_FREEZE_GATES]
        return {"verdict_status": "NOT EVALUABLE", "failed_gates": failed, "pending_gates": pending,
                "statement": "F3: NOT EVALUABLE (" + ("; ".join(why) or "no outcome computed") + "). No scientific statement is made.", **base}
    if pending:
        return {"verdict_status": "PROVISIONAL", "pending_gates": pending, "provisional_outcome": oc,
                "statement": f"F3 provisional outcome (not a verdict): {oc['category']} — pending " + ", ".join(GATE_NAMES[k] for k in pending), **base}
    return {"verdict_status": "FINAL", "verdict": oc["category"], "qualifiers": oc["qualifiers"], "outcome": oc,
            "statement": f"F3 verdict: {oc['category']}" + (f" [{'; '.join(oc['qualifiers'])}]" if oc["qualifiers"] else ""), **base}

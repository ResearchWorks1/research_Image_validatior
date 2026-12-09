"""F3 v5 DESIGN CHECK (read-only): how tightly do the STORED F2 per-row decisions bound the per-fold ROB05 thresholds that F2
did not store? For each seed and outer fold, the decisions on the held-out rows imply tau in (max score decided 0, min score
decided 1]. This only BOUNDS tau; it does not determine its value. Also checks that each stored ROB10 threshold lies inside its
own decision-implied interval (consistency of the stored records). Reads data/incoming/aawf_fusion_p2/S/{flat,recs}_s*.
Output: data/design_sims/f2_rob_threshold_intervals.json"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
S = ROOT / "data" / "incoming" / "aawf_fusion_p2" / "S"


def main():
    out, widths = {}, {"ROB05": [], "ROB10": []}
    for s in range(3):
        z = np.load(S / f"flat_s{s}.npz")
        sc, f = z["scores|RF@0.05"], z["fold"]
        recs = json.loads((S / f"recs_s{s}.json").read_text(encoding="utf-8"))
        for rule in ("ROB05", "ROB10"):
            d = z[f"dec|RF@0.05|{rule}"].astype(bool)
            for o in np.unique(f):
                m = f == o
                lo, hi = float(sc[m][~d[m]].max()), float(sc[m][d[m]].min())
                rec = {"lower_excl": lo, "upper_incl": hi, "width": hi - lo, "consistent": lo < hi}
                if rule == "ROB10":
                    t = recs[int(o)]["thr_ROB10"]["RF@0.05"]
                    rec["stored_threshold"] = t
                    rec["stored_inside_interval"] = bool(lo < t <= hi)
                out[f"seed{s}|fold{int(o)}|{rule}"] = rec
                widths[rule].append(hi - lo)
    summ = {r: {"n": len(w), "min": min(w), "median": float(np.median(w)), "max": max(w)} for r, w in widths.items()}
    res = {"summary_interval_width": summ, "all_consistent": all(v["consistent"] for v in out.values()),
           "stored_ROB10_inside_interval_all": all(v.get("stored_inside_interval", True) for v in out.values()), "per_fold": out}
    p = ROOT / "data" / "design_sims" / "f2_rob_threshold_intervals.json"
    p.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("summary_interval_width", "all_consistent", "stored_ROB10_inside_interval_all")}, indent=1))


if __name__ == "__main__":
    main()

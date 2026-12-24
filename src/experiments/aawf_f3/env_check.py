"""AAWF-F3 environment check (T2 preparation). ENVIRONMENT CHECKS ONLY: no model is fitted, no project data is loaded.

Records a complete fingerprint of the running interpreter (OS, CPU, Python build, packages, BLAS/OpenMP libraries and
threading, numpy SIMD features, float properties, thread-related environment variables), verifies that the frozen
F1/F2 code imports from the hash-verified F2 package, and runs a BLAS determinism micro-check: seeded synthetic matrix
products (X @ w, X.T @ X, the operations dominating an L-BFGS logistic-regression step) under 1, 2 and all threads,
compared bit-for-bit and recorded as sha256 digests so that another machine can be compared later.

Usage:  <python> experiments/aawf_f3/env_check.py <label> [wheel_dir]
Output: data/f3_env/env_fingerprint_<label>.json
"""
import hashlib
import importlib.metadata as md
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cpu_name():
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "Get-CimInstance Win32_Processor | Select-Object -First 1 Name,NumberOfCores,NumberOfLogicalProcessors,L2CacheSize,L3CacheSize | ConvertTo-Json"],
                             capture_output=True, text=True, timeout=60).stdout
        return json.loads(out)
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}


def blas_microcheck():
    import numpy as np
    from threadpoolctl import threadpool_limits
    rng = np.random.default_rng(20261130)
    X = rng.standard_normal((1900, 768))
    w = rng.standard_normal(768)
    res = {}
    for nt in (1, 2, os.cpu_count()):
        with threadpool_limits(limits=nt):
            a = X @ w; g = X.T @ X; v = X.T @ (X @ w)
        res[nt] = {"Xw": hashlib.sha256(a.tobytes()).hexdigest(), "XtX": hashlib.sha256(g.tobytes()).hexdigest(),
                   "XtXw": hashlib.sha256(v.tobytes()).hexdigest()}
    keys = list(res)
    same = {op: all(res[k][op] == res[keys[0]][op] for k in keys) for op in ("Xw", "XtX", "XtXw")}
    return {"threads_tested": keys, "digests": res, "identical_across_threads": same,
            "note": "synthetic seeded matrices; no model fitted; digests allow bit-level comparison with another environment"}


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else "unnamed"
    wheel_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    import numpy as np, scipy, sklearn, threadpoolctl
    fp = {"label": label, "executable": sys.executable,
          "os": {"platform": platform.platform(), "system": platform.system(), "release": platform.release(), "version": platform.version(),
                 "machine": platform.machine()},
          "cpu": {"processor_string": platform.processor(), "logical_cpus": os.cpu_count(), "details": cpu_name(),
                  "numpy_cpu_baseline": list(np._core._multiarray_umath.__cpu_baseline__),
                  "numpy_cpu_dispatch": list(np._core._multiarray_umath.__cpu_dispatch__),
                  "numpy_cpu_features_true": sorted(k for k, v in np._core._multiarray_umath.__cpu_features__.items() if v)},
          "python": {"version": sys.version, "implementation": platform.python_implementation(), "compiler": platform.python_compiler(),
                     "build": platform.python_build(), "hash_randomization": sys.flags.hash_randomization},
          "env_vars": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_CORETYPE",
                                                       "PYTHONHASHSEED", "KMP_DETERMINISTIC_REDUCTION")},
          "packages": {d.metadata["Name"]: d.version for d in md.distributions()},
          "numpy_config": np.show_config(mode="dicts"), "scipy_config": scipy.show_config(mode="dicts"),
          "threadpools": threadpoolctl.threadpool_info(),
          "float": {"float_info": repr(sys.float_info), "eps": float(np.finfo(float).eps)},
          "versions_core": {"numpy": np.__version__, "scipy": scipy.__version__, "scikit-learn": sklearn.__version__}}
    if wheel_dir:
        fp["wheels_sha256"] = {p.name: sha(p) for p in sorted(wheel_dir.glob("*.whl"))}
    # frozen-code import check (imports only)
    try:
        from aawf_f3 import core as K
        M = K.load_frozen()
        fp["frozen_import"] = {"ok": True, "modules": {k: str(Path(m.__file__).relative_to(ROOT)) for k, m in M.items()},
                               "f2_package_sha256": K.sha_file(K.F2_PACKAGE), "pinned": K.PINNED_ENV, "match": K.environment_report()["matches"]}
    except Exception as e:  # noqa: BLE001
        fp["frozen_import"] = {"ok": False, "error": repr(e)}
    fp["blas_microcheck"] = blas_microcheck()
    out = ROOT / "data" / "f3_env" / f"env_fingerprint_{label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(fp, indent=1, default=str), encoding="utf-8")
    print(json.dumps({"label": label, "python": sys.version.split()[0], "versions": fp["versions_core"], "frozen_import_ok": fp["frozen_import"]["ok"],
                      "pin_match": fp["frozen_import"].get("match"), "blas": [(t["internal_api"], t.get("version"), t.get("architecture"), t["num_threads"])
                                                                             for t in fp["threadpools"]],
                      "blas_identical_across_threads": fp["blas_microcheck"]["identical_across_threads"]}, indent=1))


if __name__ == "__main__":
    main()

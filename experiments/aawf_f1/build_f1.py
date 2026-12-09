"""Build AAWF-F1: resources, Colab CPU notebook, package (all under experiments/aawf_f1/).
    .venv\\Scripts\\python.exe experiments\\aawf_f1\\build_f1.py
Package = v10 members byte for byte + aawf_r3d8 (from the R3-D8 package) + aawf_r3d9 (from the R3-D9 package) + aawf_f1 + F1_PACKAGE_INFO.json.
The notebook cells live in colab_cells.py (kept separate for readability).
"""
import datetime, hashlib, json, pathlib, re, sys, zipfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments" / "r3d8"), str(ROOT / "experiments" / "r3d9"), str(HERE)]
from aawf_f1 import core as F  # noqa: E402
import colab_cells  # noqa: E402

PACKAGE_VERSION = "aawf_f1_cpu_v1"
V10_ZIP, V10_SHA = ROOT / "dist" / "v10_proposed" / "aawf_colab_package.zip", "da29f93c7cb8d68c51f0fefa7e70eb688c268cb51935d7f2430a9f26df184212"
R3D8_ZIP = ROOT / "experiments" / "r3d8" / "dist" / "aawf_r3d8_package.zip"
R3D9_ZIP, R3D9_SHA = ROOT / "experiments" / "r3d9" / "dist" / "aawf_r3d9_package.zip", "28c2a21980e87639b001b84634d339d898bc0bfcf94d2d9d4f6b793da5cd6c02"
OUT_ZIP, NB_OUT = HERE / "dist" / "aawf_f1_package.zip", HERE / "colab" / "AAWF_F1_CPU_AdaptiveFusion.ipynb"
sha_b = lambda b: hashlib.sha256(b).hexdigest()


def resources():
    r9 = json.load(open(ROOT / "experiments" / "r3d9" / "aawf_r3d9" / "resources" / "inputs.json"))
    rv = json.load(open(ROOT / "data" / "colab_runs" / "r3d9_aligned_review" / "review_record.json"))["files"]
    keep = ["freeze.json", "freeze.sha256", "S_results.json"] + sorted(f for f in rv if f.startswith("models/") and not f.endswith("__oof.npz"))
    assert len(keep) == 33
    inputs = {"run3_validation": r9["run3_validation"], "run2_clean": r9["run2_clean"], "r3d9_aligned": {f: rv[f] for f in keep},
              "source": "laptop import records (run 3 / run 2) and the R3-D9 review record, verified 2026-11-26", "v10_package_sha256": V10_SHA}
    d = HERE / "aawf_f1" / "resources"; d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(F.config_json(), encoding="utf-8")
    (d / "inputs.json").write_text(json.dumps(inputs, indent=1, sort_keys=True), encoding="utf-8")


def notebook():
    cells = colab_cells.cells(PACKAGE_VERSION)
    nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}, "colab": {"provenance": []}},
          "nbformat": 4, "nbformat_minor": 0}
    for kind, src in cells:
        c = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        nb["cells"].append(c)
    NB_OUT.parent.mkdir(parents=True, exist_ok=True)
    NB_OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    return NB_OUT


def package():
    assert sha_b(V10_ZIP.read_bytes()) == V10_SHA, "v10 package changed"
    assert sha_b(R3D9_ZIP.read_bytes()) == R3D9_SHA, "R3-D9 package changed"
    files = {}
    with zipfile.ZipFile(V10_ZIP) as z:
        for n in z.namelist():
            if not n.endswith("/"):
                files[n] = z.read(n)
    with zipfile.ZipFile(R3D8_ZIP) as z:
        for n in z.namelist():
            if n.startswith("aawf_r3d8/"):
                files[n] = z.read(n)
    with zipfile.ZipFile(R3D9_ZIP) as z:                  # aawf_r3d9 exactly as delivered (and used) in R3-D9
        for n in z.namelist():
            if n.startswith("aawf_r3d9/"):
                files[n] = z.read(n)
    for p in sorted((HERE / "aawf_f1").rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            files[p.relative_to(HERE).as_posix()] = p.read_bytes()
    cnt = lambda f: len(re.findall(r"^@test\b", files[f].decode("utf-8"), re.M))
    info = {"package_version": PACKAGE_VERSION, "built_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "contains_v10_package_sha256": V10_SHA, "contains_aawf_r3d8_from": "experiments/r3d8/dist/aawf_r3d8_package.zip (e97d2459...)",
            "contains_aawf_r3d9_from": f"experiments/r3d9/dist/aawf_r3d9_package.zip ({R3D9_SHA[:8]}...)", "config_sha256": F.config_sha256(),
            "expected_tests": {"ai_detection_module.tests_phase2": cnt("ai_detection_module/tests_phase2.py"), "ai_detection_module.tests_run3": cnt("ai_detection_module/tests_run3.py"),
                               "aawf_r3d8.tests_r3d8": cnt("aawf_r3d8/tests_r3d8.py"), "aawf_r3d9.tests_r3d9": cnt("aawf_r3d9/tests_r3d9.py"),
                               "aawf_f1.tests_f1": cnt("aawf_f1/tests_f1.py")},
            "files": {k: sha_b(v) for k, v in files.items()}}
    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for n, b in files.items():
            z.writestr(n, b)
        z.writestr("F1_PACKAGE_INFO.json", json.dumps(info, indent=1))
    h = sha_b(OUT_ZIP.read_bytes())
    (OUT_ZIP.parent / "aawf_f1_package.zip.sha256").write_text(h + "  aawf_f1_package.zip\n")
    return h, info


if __name__ == "__main__":
    resources(); print("notebook:", notebook()); h, info = package()
    print("package:", OUT_ZIP, "| sha256", h, "| files", len(info["files"]) + 1, "| tests", info["expected_tests"], "| config", info["config_sha256"])

"""Build AAWF-F2: resources, Colab CPU notebook, package (all under experiments/aawf_f2/).
    .venv\\Scripts\\python.exe experiments\\aawf_f2\\build_f2.py
Package = v10 members + aawf_r3d8 (R3-D8 package) + aawf_r3d9 (R3-D9 package) + aawf_f1 **byte-identical from the AAWF-F1 package that
produced the reviewed results** + aawf_f2 + F2_PACKAGE_INFO.json.
"""
import datetime, hashlib, json, pathlib, re, sys, zipfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "experiments" / "r3d8"), str(ROOT / "experiments" / "r3d9"), str(ROOT / "experiments" / "aawf_f1")]
from aawf_f2 import core as F  # noqa: E402
import importlib.util as _iu  # noqa: E402
_spec = _iu.spec_from_file_location("f2_colab_cells", HERE / "colab_cells.py"); colab_cells = _iu.module_from_spec(_spec); _spec.loader.exec_module(colab_cells)
assert "AAWF-F2" in colab_cells.INTRO, "wrong cell module"

PACKAGE_VERSION = "aawf_f2_cpu_v1"
V10_ZIP, V10_SHA = ROOT / "dist" / "v10_proposed" / "aawf_colab_package.zip", "da29f93c7cb8d68c51f0fefa7e70eb688c268cb51935d7f2430a9f26df184212"
R3D8_ZIP = ROOT / "experiments" / "r3d8" / "dist" / "aawf_r3d8_package.zip"
R3D9_ZIP, R3D9_SHA = ROOT / "experiments" / "r3d9" / "dist" / "aawf_r3d9_package.zip", "28c2a21980e87639b001b84634d339d898bc0bfcf94d2d9d4f6b793da5cd6c02"
F1_ZIP, F1_SHA = ROOT / "experiments" / "aawf_f1" / "dist" / "aawf_f1_package.zip", "9ca52f8f4fea24c860b3e1cf273f8d37e780a6c6956137f7fccc0189ef60a4bb"
OUT_ZIP, NB_OUT = HERE / "dist" / "aawf_f2_package.zip", HERE / "colab" / "AAWF_F2_CPU_RobustFusion.ipynb"
sha_b = lambda b: hashlib.sha256(b).hexdigest()


def resources():
    r9 = json.load(open(ROOT / "experiments" / "r3d9" / "aawf_r3d9" / "resources" / "inputs.json"))
    f1in = json.load(open(ROOT / "experiments" / "aawf_f1" / "aawf_f1" / "resources" / "inputs.json"))
    rv = json.load(open(ROOT / "data" / "colab_runs" / "aawf_f1_review" / "review_record.json"))["files"]
    keep = sorted(f for f in rv if f.startswith("features/") or re.match(r"S/(zout|pred)_s\d\.npz$", f))
    assert len(keep) == 226, len(keep)
    inputs = {"run3_validation": r9["run3_validation"], "run2_clean": r9["run2_clean"], "r3d9_aligned": f1in["r3d9_aligned"],
              "aawf_fusion_p1": {f: rv[f] for f in keep},
              "source": "laptop import records, R3-D9 and AAWF-F1 review records (verified 2026-11-26)", "v10_package_sha256": V10_SHA}
    d = HERE / "aawf_f2" / "resources"; d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(F.config_json(), encoding="utf-8")
    (d / "inputs.json").write_text(json.dumps(inputs, indent=1, sort_keys=True), encoding="utf-8")


def notebook():
    nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}, "colab": {"provenance": []}},
          "nbformat": 4, "nbformat_minor": 0}
    for kind, src in colab_cells.cells(PACKAGE_VERSION):
        c = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        nb["cells"].append(c)
    NB_OUT.parent.mkdir(parents=True, exist_ok=True)
    NB_OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    return NB_OUT


def package():
    for z, h in ((V10_ZIP, V10_SHA), (R3D9_ZIP, R3D9_SHA), (F1_ZIP, F1_SHA)):
        assert sha_b(z.read_bytes()) == h, f"{z.name} changed"
    files = {}
    with zipfile.ZipFile(V10_ZIP) as z:
        files.update({n: z.read(n) for n in z.namelist() if not n.endswith("/")})
    for zp, prefix in ((R3D8_ZIP, "aawf_r3d8/"), (R3D9_ZIP, "aawf_r3d9/"), (F1_ZIP, "aawf_f1/")):
        with zipfile.ZipFile(zp) as z:
            files.update({n: z.read(n) for n in z.namelist() if n.startswith(prefix)})
    for p in sorted((HERE / "aawf_f2").rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            files[p.relative_to(HERE).as_posix()] = p.read_bytes()
    cnt = lambda f: len(re.findall(r"^@test\b", files[f].decode("utf-8"), re.M))
    info = {"package_version": PACKAGE_VERSION, "built_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "contains_v10_package_sha256": V10_SHA, "contains_aawf_f1_from": f"aawf_f1_package.zip {F1_SHA[:8]}... (byte-identical)",
            "contains_aawf_r3d9_from": f"aawf_r3d9_package.zip {R3D9_SHA[:8]}...", "config_sha256": F.config_sha256(),
            "expected_tests": {"ai_detection_module.tests_phase2": cnt("ai_detection_module/tests_phase2.py"), "ai_detection_module.tests_run3": cnt("ai_detection_module/tests_run3.py"),
                               "aawf_r3d8.tests_r3d8": cnt("aawf_r3d8/tests_r3d8.py"), "aawf_r3d9.tests_r3d9": cnt("aawf_r3d9/tests_r3d9.py"),
                               "aawf_f1.tests_f1": cnt("aawf_f1/tests_f1.py"), "aawf_f2.tests_f2": cnt("aawf_f2/tests_f2.py")},
            "files": {k: sha_b(v) for k, v in files.items()}}
    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for n, b in files.items():
            z.writestr(n, b)
        z.writestr("F2_PACKAGE_INFO.json", json.dumps(info, indent=1))
    h = sha_b(OUT_ZIP.read_bytes())
    (OUT_ZIP.parent / "aawf_f2_package.zip.sha256").write_text(h + "  aawf_f2_package.zip\n")
    return h, info


if __name__ == "__main__":
    resources(); print("notebook:", notebook()); h, info = package()
    print("package:", OUT_ZIP, "| sha256", h, "| files", len(info["files"]) + 1, "| tests", info["expected_tests"], "| config", info["config_sha256"])

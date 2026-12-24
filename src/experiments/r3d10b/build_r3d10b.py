"""Build R3-D10-b **v2 (pre-execution erratum R3-D10b-E1)**: resources, Colab T4 notebook, package (all under experiments/r3d10b/; outputs in
dist/v2/ and colab/v2/). The original v1 package dist/aawf_r3d10b_package.zip (93853f5c...), notebook colab/Phase2_R3D10b_T4_Aeroblade.ipynb and
sources (archive_v1/) are preserved and never overwritten; the v1 builder is archive_v1/build_r3d10b_v1.py.
    .venv\\Scripts\\python.exe experiments\\r3d10b\\build_r3d10b.py
Package = v10 members + aawf_r3d8 (R3-D8 package) + aawf_r3d9 (R3-D9 package) + aawf_f1 **byte-identical from the AAWF-F1 package that
produced the reviewed results** + aawf_r3d10b + R3D10B_PACKAGE_INFO.json.
"""
import datetime, hashlib, json, pathlib, re, sys, zipfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "experiments" / "r3d8"), str(ROOT / "experiments" / "r3d9"), str(ROOT / "experiments" / "aawf_f1")]
from aawf_r3d10b import core as F  # noqa: E402
import importlib.util as _iu  # noqa: E402
_spec = _iu.spec_from_file_location("f2_colab_cells", HERE / "colab_cells.py"); colab_cells = _iu.module_from_spec(_spec); _spec.loader.exec_module(colab_cells)
assert "R3-D10-b" in colab_cells.INTRO, "wrong cell module"

PACKAGE_VERSION = "phase2_r3d10b_t4_v2_erratum1"
V10_ZIP, V10_SHA = ROOT / "dist" / "v10_proposed" / "aawf_colab_package.zip", "da29f93c7cb8d68c51f0fefa7e70eb688c268cb51935d7f2430a9f26df184212"
R3D8_ZIP = ROOT / "experiments" / "r3d8" / "dist" / "aawf_r3d8_package.zip"
R3D9_ZIP, R3D9_SHA = ROOT / "experiments" / "r3d9" / "dist" / "aawf_r3d9_package.zip", "28c2a21980e87639b001b84634d339d898bc0bfcf94d2d9d4f6b793da5cd6c02"
F1_ZIP, F1_SHA = ROOT / "experiments" / "aawf_f1" / "dist" / "aawf_f1_package.zip", "9ca52f8f4fea24c860b3e1cf273f8d37e780a6c6956137f7fccc0189ef60a4bb"
OUT_ZIP, NB_OUT = HERE / "dist" / "v2" / "aawf_r3d10b_v2_package.zip", HERE / "colab" / "v2" / "Phase2_R3D10b_T4_Aeroblade_v2.ipynb"
V1_ZIP, V1_SHA = HERE / "dist" / "aawf_r3d10b_package.zip", "93853f5c3fb2b52cebd58058cf680d084c5f35cbaa51e3f0fe97e119dea46142"   # preserved original
sha_b = lambda b: hashlib.sha256(b).hexdigest()


def resources():
    r9 = json.load(open(ROOT / "experiments" / "r3d9" / "aawf_r3d9" / "resources" / "inputs.json"))
    rv = json.load(open(ROOT / "data" / "colab_runs" / "aawf_f1_review" / "review_record.json"))["files"]
    inputs = {"run3_validation": r9["run3_validation"], "run2_clean": r9["run2_clean"], "aawf_fusion_p1": {"S/pred_s0.npz": rv["S/pred_s0.npz"]},
              "source": "laptop import records and the AAWF-F1 review record (verified)", "v10_package_sha256": V10_SHA}
    d = HERE / "aawf_r3d10b" / "resources"; d.mkdir(parents=True, exist_ok=True)
    assert F.config_sha256() == F.CONFIG_SHA256       # the frozen config file is never rewritten by the build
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
    for z, h in ((V10_ZIP, V10_SHA), (R3D9_ZIP, R3D9_SHA), (F1_ZIP, F1_SHA), (V1_ZIP, V1_SHA)):
        assert sha_b(z.read_bytes()) == h, f"{z.name} changed"
    files = {}
    with zipfile.ZipFile(V10_ZIP) as z:
        files.update({n: z.read(n) for n in z.namelist() if not n.endswith("/")})
    for zp, prefix in ((R3D8_ZIP, "aawf_r3d8/"), (R3D9_ZIP, "aawf_r3d9/"), (F1_ZIP, "aawf_f1/")):
        with zipfile.ZipFile(zp) as z:
            files.update({n: z.read(n) for n in z.namelist() if n.startswith(prefix)})
    for p in sorted((HERE / "aawf_r3d10b").rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            files[p.relative_to(HERE).as_posix()] = p.read_bytes()
    cnt = lambda f: len(re.findall(r"^@test\b", files[f].decode("utf-8"), re.M))
    info = {"package_version": PACKAGE_VERSION, "built_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "contains_v10_package_sha256": V10_SHA, "contains_aawf_f1_from": f"aawf_f1_package.zip {F1_SHA[:8]}... (byte-identical)",
            "contains_aawf_r3d9_from": f"aawf_r3d9_package.zip {R3D9_SHA[:8]}...", "config_sha256": F.config_sha256(),
            "erratum": "R3-D10b-E1 (approved 2026-11-27): primary alpha 0.05, alpha 0.10 diagnostic, B1 FPR limit 0.10 unchanged, C/X thresholds from S",
            "supersedes": {"package_sha256": V1_SHA, "config_sha256": F.V1_CONFIG_SHA256}, "drive_output": "phase2_store/r3d10b_aeroblade_v2",
            "expected_tests": {"ai_detection_module.tests_phase2": cnt("ai_detection_module/tests_phase2.py"), "ai_detection_module.tests_run3": cnt("ai_detection_module/tests_run3.py"),
                               "aawf_r3d8.tests_r3d8": cnt("aawf_r3d8/tests_r3d8.py"), "aawf_r3d9.tests_r3d9": cnt("aawf_r3d9/tests_r3d9.py"),
                               "aawf_f1.tests_f1": cnt("aawf_f1/tests_f1.py"), "aawf_r3d10b.tests_r3d10b": cnt("aawf_r3d10b/tests_r3d10b.py")},
            "files": {k: sha_b(v) for k, v in files.items()}}
    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    assert OUT_ZIP.resolve() != V1_ZIP.resolve()
    with zipfile.ZipFile(OUT_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for n, b in files.items():
            z.writestr(n, b)
        z.writestr("R3D10B_PACKAGE_INFO.json", json.dumps(info, indent=1))
    h = sha_b(OUT_ZIP.read_bytes())
    (OUT_ZIP.parent / (OUT_ZIP.name + ".sha256")).write_text(h + "  " + OUT_ZIP.name + "\n")
    return h, info


if __name__ == "__main__":
    resources(); print("notebook:", notebook()); h, info = package()
    print("package:", OUT_ZIP, "| sha256", h, "| files", len(info["files"]) + 1, "| tests", info["expected_tests"], "| config", info["config_sha256"])

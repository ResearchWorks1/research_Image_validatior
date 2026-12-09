"""Build the AAWF-F3 package (deterministic zip): aawf_f3 modules + the hash-verified frozen F2 package (byte copy) + pinned
requirements + approvals README. Excludes caches and any approval record. Writes dist/aawf_f3_package.zip and its sha256.
Builds code only; runs nothing."""
import hashlib
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
F2_ZIP = ROOT / "experiments" / "aawf_f2" / "dist" / "aawf_f2_package.zip"
F2_SHA = "027a427e3e012ec5d8414704ec6af079af3be10c8b6f24cbce938af34f448703"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    assert sha(F2_ZIP) == F2_SHA, "frozen F2 package hash mismatch"
    files = sorted(p for p in (HERE / "aawf_f3").glob("*.py"))
    extra = [HERE / "requirements_pinned.txt", HERE / "approvals" / "README.md",
             HERE / "custodian" / "b7_custodian_check.py", HERE / "t0b_b7" / "B7_VERIFICATION_RECORD_TEMPLATE.json"]   # B7 option C (2026-12-01)
    # approval records must never be packaged (2026-11-30: records may now exist on disk, e.g. t1_env_probe.json; the package
    # takes only the explicit file list below, and this assertion checks that list directly)
    assert not [p for p in files + extra if p.suffix == ".json" and p.parent.name == "approvals"], "approval records must never be packaged"
    out = HERE / "dist" / "aawf_f3_package.zip"
    out.parent.mkdir(exist_ok=True)
    info = {"version": "aawf_f3_cpu_v1_prep", "f2_package_sha256": F2_SHA, "files": {}}
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files + extra:
            arc = p.relative_to(HERE).as_posix()
            zi = zipfile.ZipInfo(arc, date_time=(2026, 11, 30, 0, 0, 0)); zi.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(zi, p.read_bytes()); info["files"][arc] = sha(p)
        zi = zipfile.ZipInfo("frozen/aawf_f2_package.zip", date_time=(2026, 11, 30, 0, 0, 0))
        z.writestr(zi, F2_ZIP.read_bytes()); info["files"]["frozen/aawf_f2_package.zip"] = F2_SHA
        from aawf_f3 import core as K  # noqa: E402
        info["config_sha256"] = K.config_sha256()
        zi = zipfile.ZipInfo("F3_PACKAGE_INFO.json", date_time=(2026, 11, 30, 0, 0, 0))
        z.writestr(zi, json.dumps(info, indent=1, sort_keys=True))
    h = sha(out)
    (out.parent / "aawf_f3_package.sha256").write_text(h)
    print(out.relative_to(ROOT), h)


if __name__ == "__main__":
    main()

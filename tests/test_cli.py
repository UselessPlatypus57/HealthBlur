import pydicom
from pydicom.dataset import Dataset

from pixelguard.cli import _header_identity_check, build_parser


def test_header_check_accepts_pseudonyms_and_flags_real_values():
    ds = Dataset()
    ds.PatientName = "ANON^1A2B3C4D5E"
    ds.PatientID = "ANON1A2B3C4D5E"
    ds.PatientIdentityRemoved = "YES"
    assert _header_identity_check(ds).status == "PASS"
    ds.PatientName = "Thornbury^Avery"
    assert _header_identity_check(ds).status == "FAIL"


def test_parser_has_all_commands():
    p = build_parser()
    for cmd in ("deidentify", "scan", "audit", "synth", "benchmark", "evaluate-external", "demo", "serve"):
        assert p.parse_args([cmd] + {"deidentify": ["x", "-o", "y"], "scan": ["x"], "audit": ["x"], "synth": ["x"],
                                     "evaluate-external": ["x", "-o", "y", "--known-csv", "k"]}.get(cmd, [])).cmd == cmd


def test_audit_command_passes_on_clean_output(synth_dir, gt_engine, tmp_path, monkeypatch):
    from pixelguard import cli
    from pixelguard.config import Config
    from pixelguard.pipeline import discover, run_batch

    run_batch(discover([synth_dir]), tmp_path / "out", Config(), engine=gt_engine)
    monkeypatch.setattr("pixelguard.pixel.get_engine", lambda *a, **k: gt_engine)
    code = cli.main(["audit", str(tmp_path / "out"), "--report-dir", str(tmp_path / "aud"), "--no-pixels"])
    assert code == 0


def test_audit_metadata_ignores_pseudonyms_without_context():
    from pixelguard.config import Config
    from pixelguard.verify import audit_metadata

    ds = Dataset()
    ds.PatientID = "ANON4F31234590"  # 5+ digits: looks like an ID number
    ds.PatientName = "ANON^4F31234590"
    ds.PatientIdentityRemoved = "YES"
    checks = {c.id: c.status for c in audit_metadata(ds, None, Config())}
    assert checks["metadata.phi_patterns"] == "PASS"


def test_exit_code_policy():
    from pixelguard.cli import _exit_code

    def s(**kw):
        return {"status_counts": {"PASS": 0, "WARN": 0, "FAIL": 0, "ERROR": 0, "SKIPPED": 0, **kw}}

    assert _exit_code(s(PASS=3)) == 0
    assert _exit_code(s(PASS=3, WARN=1)) == 0
    assert _exit_code(s(PASS=3, WARN=1), "warn") == 1
    assert _exit_code(s(PASS=3, SKIPPED=1), "warn") == 1
    assert _exit_code(s(PASS=3, ERROR=1)) == 1
    assert _exit_code(s(PASS=3, FAIL=1)) == 1


def test_audit_is_not_clean_when_a_file_cannot_be_read(synth_dir, tmp_path):
    import shutil

    from pixelguard import cli

    d = tmp_path / "in"
    d.mkdir()
    shutil.copy(next(synth_dir.glob("*.dcm")), d / "good.dcm")
    (d / "broken.dcm").write_bytes(b"not a dicom file at all" * 10)
    code = cli.main(["audit", str(d), "--report-dir", str(tmp_path / "aud"), "--no-pixels"])
    assert code == 1
    rep = __import__("json").loads((tmp_path / "aud" / "audit_report.json").read_text(encoding="utf-8"))
    assert rep["summary"]["status_counts"]["ERROR"] == 1


def test_commands_report_missing_input(tmp_path):
    from pixelguard import cli

    empty = tmp_path / "empty"
    empty.mkdir()
    assert cli.main(["audit", str(empty), "--report-dir", str(tmp_path / "aud"), "--no-pixels"]) == 2
    assert cli.main(["scan", str(empty), "--no-pixels"]) == 2


def test_scan_keeps_going_past_a_bad_file(synth_dir, tmp_path):
    import json
    import shutil

    from pixelguard import cli

    d = tmp_path / "in"
    d.mkdir()
    (d / "a_broken.dcm").write_bytes(b"garbage" * 40)
    shutil.copy(next(synth_dir.glob("*.dcm")), d / "b_good.dcm")
    code = cli.main(["scan", str(d), "--no-pixels", "--json", str(tmp_path / "f.json")])
    assert code == 1
    res = json.loads((tmp_path / "f.json").read_text(encoding="utf-8"))
    assert "error" in res[0] and res[1]["metadata_findings"]

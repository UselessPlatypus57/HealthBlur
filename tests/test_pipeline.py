import json
from pathlib import Path

import pydicom

from pixelguard.config import Config, TextPolicy
from pixelguard.evaluate import evaluate_synthetic
from pixelguard.pipeline import discover, process_file, run_batch
from pixelguard.report import write_reports


def test_full_pipeline_redacts_all_phi(synth_dir, gt_engine, tmp_path):
    inputs = discover([synth_dir])
    rep = run_batch(inputs, tmp_path / "out", Config(secret_key=b"t" * 32), engine=gt_engine)
    assert rep["summary"]["status_counts"]["FAIL"] == 0, [r["checks"] for r in rep["files"] if r["status"] == "FAIL"]
    assert rep["summary"]["status_counts"]["ERROR"] == 0, [r.get("traceback") for r in rep["files"]]
    ev = evaluate_synthetic(synth_dir, rep, tmp_path / "out", inputs)
    assert ev["pixel_phi_recall"] == 1.0
    assert ev["pixel_false_positive_rate"] <= 0.1
    assert ev["metadata_phi_recall"] == 1.0
    assert ev["clinical_attribute_retention"] >= 0.95
    for r in rep["files"]:
        assert (tmp_path / "out" / r["output"]).exists()
        assert any(c["id"] == "pixel.integrity" and c["status"] == "PASS" for c in r["checks"])
    paths = write_reports(rep, tmp_path / "out", ev)
    html = paths["html"].read_text(encoding="utf-8")
    assert "Not a guarantee of de-identification" in html


def test_reports_contain_no_original_identifiers(synth_dir, gt_engine, truths, tmp_path):
    inputs = discover([synth_dir])
    rep = run_batch(inputs, tmp_path / "out", Config(), engine=gt_engine)
    paths = write_reports(rep, tmp_path / "rep")
    blob = paths["json"].read_text(encoding="utf-8").upper() + paths["html"].read_text(encoding="utf-8").upper()
    for t in truths.values():
        for s in t["known_phi_strings"]:
            assert s.upper() not in blob, s


def test_metadata_only_on_naive_dataset_is_caught_and_quarantined(synth_dir, gt_engine, truths, tmp_path):
    naive = [synth_dir / f for f, t in truths.items() if t["naive_anonymized"]]
    assert naive, "fixture should contain header-only anonymized files"
    rep = run_batch(sorted(naive), tmp_path / "out", Config(clean_pixels=False), engine=gt_engine)
    for r in rep["files"]:
        assert r["status"] == "FAIL"
        residual = next(c for c in r["checks"] if c["id"] == "pixel.residual_text")
        assert residual["status"] == "FAIL"
        assert "NAME" in {cat for d in residual["details"] for cat in d["categories"]} | {"KNOWN"} or residual["details"]
        assert r["output"].startswith("_quarantine/")
        assert (tmp_path / "out" / r["output"]).exists()


def test_targeted_policy_keeps_more_clinical_text(synth_dir, gt_engine, tmp_path):
    inputs = discover([synth_dir])
    rep = run_batch(inputs, tmp_path / "t", Config(text_policy=TextPolicy.TARGETED), engine=gt_engine)
    ev = evaluate_synthetic(synth_dir, rep, tmp_path / "t", inputs)
    assert ev["pixel_false_positive_rate"] == 0.0
    assert ev["pixel_phi_recall"] >= 0.9


def test_non_dicom_fails_closed(tmp_path, gt_engine):
    bad = tmp_path / "junk.dcm"
    bad.write_bytes(b"not a dicom file at all" * 10)
    rec = process_file(bad, tmp_path / "out", Config(), gt_engine)
    assert rec["status"] == "ERROR"
    assert not any((tmp_path / "out").rglob("*.dcm")) if (tmp_path / "out").exists() else True


def test_compressed_input_is_written_uncompressed(synth_dir, gt_engine, truths, tmp_path):
    comp = [f for f, t in truths.items() if t["compressed"]]
    assert comp
    rec = process_file(synth_dir / comp[0], tmp_path / "out", Config(), gt_engine)
    assert rec["status"] in ("PASS", "WARN"), rec["checks"]
    ds = pydicom.dcmread(str(tmp_path / "out" / rec["output"]))
    assert not ds.file_meta.TransferSyntaxUID.is_compressed
    ds.pixel_array  # decodes


def test_output_paths_contain_no_phi(synth_dir, gt_engine, truths, tmp_path):
    rep = run_batch(discover([synth_dir]), tmp_path / "out", Config(), engine=gt_engine)
    for r in rep["files"]:
        for t in truths.values():
            assert t["patient_key"] not in r["output"]


class _BlindFirstOCR:
    """Wraps the ground-truth OCR but 'cannot read' the name during cleaning,
    as happens with faint text; the audit then sees it and remediation fixes it."""

    name = "blind-first"

    def __init__(self, inner):
        self.inner, self.cleaning = inner, True

    def detect(self, img):
        boxes = self.inner.detect(img)
        if self.cleaning:
            return [b for b in boxes if "^" not in b.text and "," not in b.text and "Name" not in b.text]
        return boxes


def test_remediation_fixes_leak_found_by_audit(synth_dir, gt_engine, truths, tmp_path, monkeypatch):
    import pixelguard.pipeline as pl

    name = next(f for f, t in sorted(truths.items()) if any("^" in g["text"] for g in t["pixel_regions"]))
    eng = _BlindFirstOCR(gt_engine)
    real_audit = pl.audit_pixels

    def audit(*a, **k):
        a[3].cleaning = False  # the engine passed to the audit can now "read" the name
        return real_audit(*a, **k)

    monkeypatch.setattr(pl, "audit_pixels", audit)
    rec = process_file(synth_dir / name, tmp_path / "out", Config(text_policy=TextPolicy.TARGETED), eng)
    assert rec.get("remediation", {}).get("regions_redacted", 0) >= 1, rec["checks"]
    assert rec["status"] in ("PASS", "WARN"), rec["checks"]
    assert any(c["id"] == "pixel.integrity" and c["status"] == "PASS" for c in rec["checks"])

    rec2 = process_file(synth_dir / name, tmp_path / "out2", Config(text_policy=TextPolicy.TARGETED, remediate=False), _BlindFirstOCR(gt_engine))
    assert rec2["status"] == "FAIL" and rec2["output"].startswith("_quarantine/")


def test_no_partial_files_left_after_a_batch(synth_dir, gt_engine, tmp_path):
    run_batch(discover([synth_dir]), tmp_path / "out", Config(), engine=gt_engine)
    assert not list((tmp_path / "out").rglob("*.partial"))


def test_crash_during_audit_leaves_no_unaudited_output(synth_dir, gt_engine, truths, tmp_path, monkeypatch):
    import pixelguard.pipeline as pl

    def boom(*a, **k):
        raise RuntimeError("OCR backend crashed")

    monkeypatch.setattr(pl, "audit_pixels", boom)
    name = sorted(truths)[0]
    rec = process_file(synth_dir / name, tmp_path / "out", Config(), gt_engine)
    assert rec["status"] == "ERROR" and rec["output"] is None
    assert "OCR backend crashed" in rec["error"]
    left = [p for p in (tmp_path / "out").rglob("*") if p.is_file()]
    assert left == [], left  # neither the file nor its .partial survives


def test_crashed_worker_is_recorded_and_batch_continues(synth_dir, tmp_path, monkeypatch):
    from concurrent.futures import Future

    import pixelguard.pipeline as pl

    class FakePool:
        """Stands in for ProcessPoolExecutor; the second job's worker 'dies'."""

        def __init__(self, *a, **k):
            self.n = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def submit(self, fn, args):
            fut, self.n = Future(), self.n + 1
            if self.n == 2:
                fut.set_exception(RuntimeError("A process in the process pool was terminated abruptly"))
            else:
                fut.set_result(fn(args))
            return fut

    monkeypatch.setattr(pl, "ProcessPoolExecutor", FakePool)
    inputs = discover([synth_dir])[:3]
    rep = run_batch(inputs, tmp_path / "out", Config(clean_pixels=False, verify=False), workers=2)
    assert [r["index"] for r in rep["files"]] == [0, 1, 2]
    assert rep["files"][1]["status"] == "ERROR" and "worker process failed" in rep["files"][1]["error"]
    assert rep["summary"]["status_counts"]["ERROR"] == 1
    assert all(r["status"] != "ERROR" for i, r in enumerate(rep["files"]) if i != 1)


def test_duplicate_sop_instances_are_flagged(synth_dir, gt_engine, truths, tmp_path):
    import shutil

    src = synth_dir / sorted(f for f, t in truths.items() if not t["naive_anonymized"])[0]
    d = tmp_path / "in"
    d.mkdir()
    shutil.copy(src, d / "a.dcm")
    shutil.copy(src, d / "b.dcm")  # same SOP Instance UID, e.g. exported twice
    rep = run_batch(discover([d]), tmp_path / "out", Config(), engine=gt_engine)
    assert len({r["output"] for r in rep["files"]}) == 1
    for r in rep["files"]:
        dup = next(c for c in r["checks"] if c["id"] == "output.duplicate_instance")
        assert dup["status"] == "WARN" and r["status"] in ("WARN", "FAIL")
    assert rep["summary"]["check_issues"]["WARN:output.duplicate_instance"] == 2
    assert len(list((tmp_path / "out").rglob("*.dcm"))) == 1


def test_error_reports_do_not_reveal_input_paths(tmp_path):
    from pixelguard.pipeline import scrub_paths, summarize

    patient_dir = tmp_path / "DOE_JOHN_19620304"
    patient_dir.mkdir()
    missing = patient_dir / "SMITH_JANE.dcm"  # vanished between discovery and processing
    rec = process_file(missing, tmp_path / "out", Config(), None)
    assert rec["status"] == "ERROR" and "FileNotFoundError" in rec["error"]
    blob = rec["error"] + rec["traceback"]
    assert "DOE_JOHN" not in blob and "SMITH_JANE" not in blob and "<input>" in rec["error"]
    paths = write_reports({"version": "t", "started_utc": "", "elapsed_seconds": 0, "disclaimer": "", "config": {},
                           "summary": summarize([rec], 1.0),
                           "files": [rec]}, tmp_path / "rep")
    for p in paths.values():
        assert "DOE_JOHN" not in p.read_text(encoding="utf-8")
    # whole words only: unrelated text survives
    assert scrub_paths("metadata failed for C:/x/data/a.dcm", Path("C:/x/data/a.dcm")) == "metadata failed for <input>"

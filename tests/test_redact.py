import numpy as np

from pixelguard.config import Config, RedactMethod
from pixelguard.pixel.ocr import TextBox
from pixelguard.pixel.redact import apply_redaction, build_mask, integrity_ok, padded


def _case(arr, photometric, method=RedactMethod.FILL):
    cfg = Config()
    box = TextBox(10, 10, 40, 20, "x", 1.0)
    hw = arr.shape[1:3]
    mask = build_mask(hw, [box], cfg)
    out = apply_redaction(arr, mask, [padded(box, hw, cfg)], method, photometric)
    return out, mask


def test_fill_monochrome2_uses_minimum_and_preserves_dtype():
    rng = np.random.default_rng(0)
    arr = rng.integers(100, 4000, (1, 64, 64), dtype=np.uint16)
    out, mask = _case(arr, "MONOCHROME2")
    assert out.dtype == np.uint16
    assert (out[0][mask] == arr.min()).all()
    assert integrity_ok(arr, out, mask)


def test_fill_monochrome1_uses_maximum():
    arr = np.random.default_rng(1).integers(0, 4095, (1, 64, 64), dtype=np.uint16)
    out, mask = _case(arr, "MONOCHROME1")
    assert (out[0][mask] == arr.max()).all()


def test_fill_rgb_multiframe_all_frames():
    arr = np.random.default_rng(2).integers(0, 255, (4, 64, 64, 3), dtype=np.uint8)
    out, mask = _case(arr, "RGB")
    assert (out[:, mask] == 0).all()
    assert integrity_ok(arr, out, mask)


def test_blur_and_pixelate_touch_only_mask():
    arr = np.random.default_rng(3).integers(0, 255, (2, 64, 64), dtype=np.uint8)
    for method in (RedactMethod.BLUR, RedactMethod.PIXELATE):
        out, mask = _case(arr, "MONOCHROME2", method)
        assert integrity_ok(arr, out, mask)
        assert not np.array_equal(out[:, mask], arr[:, mask])
        assert out.dtype == arr.dtype


def test_signed_pixels():
    arr = np.random.default_rng(4).integers(-1024, 3000, (1, 32, 64), dtype=np.int16)
    out, mask = _case(arr, "MONOCHROME2")
    assert (out[0][mask] == arr.min()).all()


def test_padding_does_not_clip_kept_clinical_text():
    cfg = Config()
    phi = TextBox(10, 10, 60, 20, "DOE^JANE", 1.0)
    kept = TextBox(10, 22, 60, 30, "R", 1.0)  # just below, inside phi's padding
    m = build_mask((64, 64), [phi], cfg, [kept])
    assert m[10:20, 10:60].all()  # PHI fully covered
    assert not m[22:30, 10:60].any()  # clinical label untouched
    m2 = build_mask((64, 64), [phi], cfg)
    assert m2[22:24, 10:60].any()  # without the carve-out padding would clip it


def _hidden_bits_file(tmp_path, signed=False):
    """A 12-of-16-bit image with an 'embedded overlay' painted into bit 15."""
    import pydicom
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
    ds.SOPInstanceUID = generate_uid()
    ds.file_meta.MediaStorageSOPClassUID = ds.SOPClassUID
    ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
    ds.PatientName, ds.PatientID, ds.Modality = "Doe^John", "MRN5551234", "CT"
    ds.Rows = ds.Columns = 64
    ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 12, 11
    ds.PixelRepresentation = 1 if signed else 0
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    if signed:
        px = np.full((64, 64), -500, np.int16).view(np.uint16).copy()  # sign-extended: legitimate
    else:
        px = np.full((64, 64), 1000, np.uint16)
    px[10:14, 10:40] = (px[10:14, 10:40] & 0x0FFF) | (1 << 14)  # hidden 'text' block in spare bits
    ds.PixelData = px.tobytes()
    path = tmp_path / ("signed.dcm" if signed else "hidden.dcm")
    ds.save_as(str(path), enforce_file_format=True)
    return pydicom.dcmread(str(path)), path


def test_audit_finds_data_hidden_in_unused_bits(tmp_path):
    from pixelguard.verify import audit_unused_bits

    ds, _ = _hidden_bits_file(tmp_path)
    c = audit_unused_bits(ds)
    assert c.status == "WARN" and c.details[0]["pixels"] == 4 * 30
    # the decoded image looks clean: decoders mask the spare bits away
    assert int(ds.pixel_array.max()) == 1000


def test_sign_extension_is_not_flagged(tmp_path):
    from pixelguard.verify import audit_unused_bits

    ds, _ = _hidden_bits_file(tmp_path, signed=True)
    c = audit_unused_bits(ds)
    assert c.status == "WARN" and c.details[0]["pixels"] == 4 * 30  # only the hidden block, not the -500 background
    ds.PixelData = np.full((64, 64), -500, np.int16).tobytes()
    assert audit_unused_bits(ds).status == "PASS"


def test_pixel_cleaning_clears_unused_bits(tmp_path, gt_engine):
    import pydicom

    from pixelguard.config import Config
    from pixelguard.pipeline import process_file

    _, path = _hidden_bits_file(tmp_path)
    rec = process_file(path, tmp_path / "out", Config(), gt_engine)
    bits = next(c for c in rec["checks"] if c["id"] == "pixel.unused_bits")
    assert bits["status"] == "PASS"
    out = pydicom.dcmread(str(tmp_path / "out" / rec["output"]))
    assert not (np.frombuffer(out.PixelData, np.uint16) >> 12).any()

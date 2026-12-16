"""Post-anonymization audit: re-read the output and look for residual leaks.

The auditor is independent of the de-identification step: it re-reads the
file written to disk, walks every element (including nested sequences and
file meta), and re-runs OCR on the output pixels.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from pydicom.dataset import Dataset

from .config import Config, DateMode, RedactMethod
from .phi import KnownIdentifiers, detect, find_patterns
from .pixel import OCREngine, UnsupportedPixelData, load_pixels, scan_array
from .metadata import is_standard_uid

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
# Empty-equivalent values, including PixelGuard pseudonyms ("ANON^1A2B3C4D5E", "ANON1A2B3C4D5E").
PLACEHOLDER_RE = re.compile(r"^(?:ANON\w*|ANONYMOUS|ANONYMIZED|REMOVED|UNKNOWN|N/?A|[A-Z]{2,8}\^?[0-9A-F]{8,})(?:\^+)?$")
HIGH_RISK_MODALITIES = {"US", "SC", "OT", "XC", "ES", "GM", "SM", "DOC", "IVUS", "OP"}
SCANNED_VRS = {"PN", "LO", "SH", "ST", "LT", "UT", "UC", "AE", "DA", "DT"}
PATTERN_VRS = {"LO", "SH", "ST", "LT", "UT", "UC"}


@dataclass
class Check:
    id: str
    status: str
    message: str
    details: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def overall(checks: list[Check]) -> str:
    statuses = {c.status for c in checks}
    return FAIL if FAIL in statuses else WARN if WARN in statuses else PASS


def walk(ds: Dataset, prefix: str = ""):
    for elem in ds:
        path = f"{prefix}{elem.keyword or str(elem.tag)}"
        yield path, elem
        if elem.VR == "SQ":
            for i, item in enumerate(elem.value or []):
                yield from walk(item, f"{path}[{i}].")


def _text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return ""
    if isinstance(value, (list, tuple)) or value.__class__.__name__ == "MultiValue":
        return "\\".join(str(v) for v in value)
    return str(value)


def _un_text(value) -> str:
    """Printable text runs inside an undeclared-VR value (NUL/padding stripped)."""
    if not isinstance(value, (bytes, bytearray)):
        return _text(value)
    raw = bytes(value).decode("latin-1")
    return "".join(ch if ch.isprintable() else " " for ch in raw).strip()


def audit_metadata(ds: Dataset, known: KnownIdentifiers | None, cfg: Config, *, original_uids: set[str] = frozenset(), pseudonyms: set[str] = frozenset()) -> list[Check]:
    checks: list[Check] = []
    if known is not None and cfg.date_mode == DateMode.KEEP:
        known = known.without_dates()

    leaks, pattern_hits, privates, overlays, uid_leaks, unknown_attrs = [], [], [], [], [], []
    elements = list(walk(ds))
    if getattr(ds, "file_meta", None) is not None:
        elements += list(walk(ds.file_meta))
    for path, elem in elements:
        vr = str(elem.VR)
        if elem.tag.is_private:
            privates.append(path)
        if 0x6000 <= elem.tag.group <= 0x601E and elem.tag.group % 2 == 0:
            overlays.append(path)
        if vr == "UI":
            vals = elem.value if isinstance(elem.value, (list, tuple)) or elem.value.__class__.__name__ == "MultiValue" else [elem.value]
            for v in vals:
                if v and str(v) in original_uids and not is_standard_uid(str(v)):
                    uid_leaks.append(path)
            continue
        if vr == "UN":
            # Undeclared VR: read the raw bytes as text so names and IDs hidden in
            # unrecognised (or kept private) attributes are still found.
            if not elem.tag.is_private:
                unknown_attrs.append(path)
            text = _un_text(elem.value)
        elif vr in SCANNED_VRS:
            text = _text(elem.value)
        else:
            continue
        if not text.strip() or text in pseudonyms or path.startswith("DeidentificationMethod") or PLACEHOLDER_RE.match(text.strip().upper()):
            continue  # markers PixelGuard itself adds (method names, DCM code values)
        if known:
            for f in known.find(text):
                leaks.append({"path": path, "rule": f.rule})
        if vr in PATTERN_VRS or vr == "UN":
            for f in find_patterns(text):
                if f.strength == "strong":
                    pattern_hits.append({"path": path, "category": f.category, "rule": f.rule})

    checks.append(
        Check("metadata.known_identifiers", FAIL, f"{len(leaks)} original identifier value(s) still present", leaks)
        if leaks
        else Check("metadata.known_identifiers", PASS, "no original identifier values found in any element")
    )
    checks.append(
        Check("metadata.phi_patterns", WARN, f"{len(pattern_hits)} text element(s) match PHI patterns; review", pattern_hits)
        if pattern_hits
        else Check("metadata.phi_patterns", PASS, "no free-text element matches PHI patterns")
    )
    checks.append(
        Check("metadata.unknown_attributes", WARN, f"{len(unknown_attrs)} unrecognised attribute(s) with unknown VR remain; contents could not be interpreted, review", unknown_attrs[:50])
        if unknown_attrs
        else Check("metadata.unknown_attributes", PASS, "no unrecognised attributes")
    )
    if privates and not cfg.keep_private_tags:
        checks.append(Check("metadata.private_tags", FAIL, f"{len(privates)} private attribute(s) remain", privates[:50]))
    elif privates:
        checks.append(Check("metadata.private_tags", WARN, f"{len(privates)} private attribute(s) kept by configuration", privates[:50]))
    else:
        checks.append(Check("metadata.private_tags", PASS, "no private attributes"))
    if overlays:
        checks.append(Check("metadata.overlays", FAIL if cfg.remove_overlays else WARN, "overlay planes present (can contain burned-in annotations)", overlays))
    else:
        checks.append(Check("metadata.overlays", PASS, "no overlay planes"))
    checks.append(
        Check("metadata.uids", FAIL, f"{len(uid_leaks)} original UID(s) remain", uid_leaks)
        if uid_leaks
        else Check("metadata.uids", PASS, "all instance UIDs remapped")
    )
    removed = str(ds.get("PatientIdentityRemoved", "")).upper() == "YES"
    checks.append(Check("metadata.identity_removed_flag", PASS if removed else WARN, f"PatientIdentityRemoved = {ds.get('PatientIdentityRemoved', '(absent)')}"))
    return checks


def audit_unused_bits(ds: Dataset) -> Check | None:
    """Look for data hidden in the unused high bits of uncompressed pixels.

    With BitsStored < BitsAllocated (e.g. 12 of 16) the spare bits are
    invisible: decoders mask them off, so viewers and OCR never show them.
    Retired "embedded overlays" stored burned-in annotations there, and
    some devices still do. Removing the 60xx overlay attributes leaves the
    bits in place, so the raw bytes are checked here. Sign extension of
    signed pixels (spare bits all equal to the sign bit) is allowed.
    Returns None when the check does not apply."""
    import numpy as np

    if "PixelData" not in ds:
        return None
    fm = getattr(ds, "file_meta", None)
    ts = fm.get("TransferSyntaxUID") if fm is not None else None
    if ts is not None and (ts.is_compressed or not ts.is_little_endian):
        return None
    ba, bs = int(ds.get("BitsAllocated", 0) or 0), int(ds.get("BitsStored", 0) or 0)
    hb = int(ds.HighBit) if ds.get("HighBit") is not None else bs - 1
    if ba not in (16, 32) or not 0 < bs < ba or hb != bs - 1:
        return None
    raw = ds.PixelData
    dtype = np.uint16 if ba == 16 else np.uint32
    n = len(raw) // np.dtype(dtype).itemsize
    px = np.frombuffer(raw, dtype=dtype, count=n)
    high = px >> bs
    full = (1 << (ba - bs)) - 1
    stray = high != 0
    if int(ds.get("PixelRepresentation", 0) or 0) == 1:
        sign = (px >> (bs - 1)) & 1
        stray &= ~((high == full) & (sign == 1))
    count = int(np.count_nonzero(stray))
    if count:
        return Check("pixel.unused_bits", WARN,
                     f"{count} pixel(s) carry data in the {ba - bs} unused high bit(s) (above BitsStored={bs}); "
                     "embedded overlays can hide burned-in annotations there, invisible to viewers and OCR",
                     [{"pixels": count, "bits_allocated": ba, "bits_stored": bs}])
    return Check("pixel.unused_bits", PASS, f"no data in the unused high bits (BitsStored={bs} of {ba})")


def audit_pixels(ds: Dataset, known: KnownIdentifiers | None, cfg: Config, engine: OCREngine | None, *, pixel_result=None, original_scan=None, original_flags: dict | None = None) -> list[Check]:
    flags = original_flags or {}
    if "PixelData" not in ds:
        return [Check("pixel.residual_text", PASS, "no pixel data")]
    bits = audit_unused_bits(ds)  # before decoding: load_pixels may rewrite the dataset
    checks: list[Check] = [bits] if bits else []
    if engine is None or not cfg.verify_pixels:
        return checks + [Check("pixel.residual_text", WARN, "pixel re-scan disabled; burned-in text not verified")]
    try:
        arr, _ = load_pixels(ds)
    except UnsupportedPixelData as exc:
        return checks + [Check("pixel.residual_text", FAIL, f"pixel data could not be decoded ({exc}); burned-in text cannot be ruled out")]

    scan = scan_array(arr, ds, known, cfg, engine)
    leaks, unknown, low = [], [], []
    for d in scan.decisions:
        info = {"bbox": [d.box.x0, d.box.y0, d.box.x1, d.box.y1], "frame": d.box.frame, "categories": d.categories, "rules": d.rules, "confidence": round(d.box.confidence, 3)}
        if d.decision == "redact" and d.categories != ["UNRECOGNIZED_TEXT"]:
            leaks.append(info)
        elif "implausible-text-size" in d.rules:
            low.append(info)  # anatomy the OCR detector mistook for text
        elif d.decision in ("redact", "review") and d.box.confidence >= cfg.ocr_min_confidence:
            unknown.append(info)
        else:  # low-confidence detections (already redacted if at the border)
            low.append(info)
    if leaks:
        extra = f" (+{len(unknown)} unrecognised)" if unknown else ""
        checks.append(Check("pixel.residual_text", FAIL, f"{len(leaks)} text region(s) matching PHI rules still readable in pixels{extra}", leaks + unknown))
    elif unknown:
        checks.append(Check("pixel.residual_text", WARN, f"{len(unknown)} unrecognised text region(s) remain; review", unknown))
    else:
        checks.append(Check("pixel.residual_text", PASS, "OCR re-scan found no identifying text" + (f" ({len(low)} low-confidence detection(s) ignored)" if low else ""), low))

    if pixel_result is not None and pixel_result.performed:
        checks.append(
            Check("pixel.integrity", PASS, "pixels outside redacted regions are bit-identical to the original")
            if pixel_result.integrity_ok
            else Check("pixel.integrity", FAIL, "pixels outside redacted regions changed")
        )
        if cfg.redact_method != RedactMethod.FILL and pixel_result.redacted_boxes:
            checks.append(Check("pixel.method", WARN, f"'{cfg.redact_method.value}' redaction can leave text partially legible; solid fill is recommended"))

    found_any = bool(original_scan and original_scan.decisions)
    if flags.get("pixels_cleaned") and original_scan is None:
        # Standalone audit of output whose header records Clean Pixel Data
        # (DCM 113101): absence of text is expected; the re-scan above is the check.
        pass
    elif str(flags.get("BurnedInAnnotation", "")).upper() == "YES" and not found_any:
        checks.append(Check("risk.burned_in_flag", WARN, "header declares burned-in annotation but OCR found no text; review manually"))
    if flags.get("Modality") in HIGH_RISK_MODALITIES and not found_any and not (flags.get("pixels_cleaned") and original_scan is None):
        checks.append(Check("risk.modality", WARN, f"modality {flags.get('Modality')} commonly carries burned-in text but none was found; review manually"))
    if scan.n_frames > len(scan.frames_scanned):
        if scan.projections:
            checks.append(Check("risk.frame_coverage", PASS, f"{len(scan.frames_scanned)} of {scan.n_frames} frames read individually; all frames covered via temporal max/min projections"))
        else:
            checks.append(Check("risk.frame_sampling", WARN, f"OCR sampled {len(scan.frames_scanned)} of {scan.n_frames} frames; text appearing only in other frames would be missed"))
    return checks

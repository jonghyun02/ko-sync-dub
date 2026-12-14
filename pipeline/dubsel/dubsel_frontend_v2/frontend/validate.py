"""JSON-Schema validation (draft 2020-12). Results are computed, never hard-coded."""
import json
from pathlib import Path

from jsonschema import Draft202012Validator

SCHEMA_DIR = Path(__file__).resolve().parents[1] / "schemas"
SCHEMA_FILES = {
    "pstts.01_asr.v2": "01_asr.schema.json",
    "pstts.meta_lip.v2": "meta_lip.schema.json",
    "pstts.03_analysis.v2": "03_analysis.schema.json",
    "pstts.calibration.v2": "calibration.schema.json",
}
_cache: dict[str, Draft202012Validator] = {}


def _validator(name: str) -> Draft202012Validator:
    if name not in _cache:
        schema = json.loads((SCHEMA_DIR / SCHEMA_FILES[name]).read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)
        _cache[name] = Draft202012Validator(schema)
    return _cache[name]


def validate_doc(doc: dict) -> list[dict]:
    """Return list of {path, message}; empty list = valid."""
    name = doc.get("schema") if isinstance(doc, dict) else None
    if name not in SCHEMA_FILES:
        return [{"path": "schema", "message": f"unknown schema name: {name!r}"}]
    errs = sorted(_validator(name).iter_errors(doc), key=lambda e: list(map(str, e.absolute_path)))
    return [{"path": "/".join(map(str, e.absolute_path)), "message": e.message} for e in errs]


def validate_all(docs: dict[str, dict]) -> dict[str, dict]:
    out = {}
    for key, doc in docs.items():
        errs = validate_doc(doc)
        out[key] = {"ok": not errs, "n_errors": len(errs), "errors": errs}
    return out

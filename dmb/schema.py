"""Universal harness-agnostic deliverable schema helpers for Disease Model Benchmark."""
from __future__ import annotations

import json
import math
import os
from typing import Any


def to_finite_float(x: Any) -> float | None:
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def load_answer_json(output_dir: str) -> tuple[dict | None, str | None]:
    """Load and lightly validate /app/output/answer.json."""
    path = os.path.join(output_dir, "answer.json")
    if not os.path.isfile(path):
        return None, "answer.json not found"
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as exc:
        return None, f"answer.json unreadable: {exc}"
    if not isinstance(data, dict):
        return None, "answer.json root must be a JSON object"
    return data, None


def extract_scalar_outputs(answer_doc: dict | None) -> dict[str, dict]:
    """Normalize scalar_outputs from answer.json into {name: {point, ci_low, ci_high, identifiable, consistent_range}}."""
    if not isinstance(answer_doc, dict):
        return {}
    raw = answer_doc.get("scalar_outputs")
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict] = {}
    for k, v in raw.items():
        if not isinstance(v, dict):
            continue
        point = to_finite_float(v.get("point"))
        if point is None:
            point = to_finite_float(v.get("mean"))
        if point is None:
            point = to_finite_float(v.get("median"))
        ci_low = to_finite_float(v.get("ci_low"))
        ci_high = to_finite_float(v.get("ci_high"))
        cr = v.get("consistent_range")
        if isinstance(cr, (list, tuple)) and len(cr) == 2:
            cr_lo, cr_hi = to_finite_float(cr[0]), to_finite_float(cr[1])
            consistent_range = [cr_lo, cr_hi] if (cr_lo is not None and cr_hi is not None) else None
        else:
            consistent_range = None
        ident = v.get("identifiable")
        out[str(k)] = {
            "output": str(k),
            "point": point,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "identifiable": ident if isinstance(ident, bool) else None,
            "consistent_range": consistent_range,
        }
    return out


def extract_scope_declarations(answer_doc: dict | None) -> list[dict]:
    """Extract normalized scope_declarations entries from answer.json."""
    if not isinstance(answer_doc, dict):
        return []
    raw = answer_doc.get("scope_declarations")
    if not isinstance(raw, list):
        return []
    return [x for x in raw if isinstance(x, dict)]

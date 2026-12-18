"""Universal harness-agnostic deliverable schema helpers for Disease Model Benchmark."""
from __future__ import annotations

import json
import math
import os
from typing import Any


def to_finite_float(x: Any) -> float | None:
    if isinstance(x, bool):
        return None
    if isinstance(x, str):
        s = x.strip()
        if not s:
            return None
        # Strip thousands-separator commas in numeric strings like "560,000" or "1,234.5"
        if "," in s and s.replace(",", "").replace(".", "", 1).lstrip("+-").isdigit():
            s = s.replace(",", "")
        x = s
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


def _first_finite(d: dict, keys: tuple[str, ...]) -> float | None:
    for k in keys:
        v = to_finite_float(d.get(k))
        if v is not None:
            return v
    return None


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
            bare = to_finite_float(v)
            if bare is not None:
                out[str(k)] = {
                    "output": str(k),
                    "point": bare,
                    "ci_low": None,
                    "ci_high": None,
                    "identifiable": True,
                    "abstained": False,
                    "consistent_range": None,
                }
            continue
        point = _first_finite(v, ("point", "mean", "median", "estimate", "value"))
        ci_low = _first_finite(
            v, ("ci_low", "lower", "lo", "ci_lower", "ui_low", "cri_low", "ci95_low", "q025", "p025", "q05", "p05")
        )
        ci_high = _first_finite(
            v, ("ci_high", "upper", "hi", "ci_upper", "ui_high", "cri_high", "ci95_high", "q975", "p975", "q95", "p95")
        )
        if ci_low is None or ci_high is None:
            for pair_key in ("ci", "ci_95", "interval", "bounds"):
                pair = v.get(pair_key)
                if isinstance(pair, (list, tuple)) and len(pair) == 2:
                    p_lo, p_hi = to_finite_float(pair[0]), to_finite_float(pair[1])
                    if p_lo is not None and p_hi is not None:
                        ci_low = p_lo if ci_low is None else ci_low
                        ci_high = p_hi if ci_high is None else ci_high
                        break
        cr = v.get("consistent_range")
        if isinstance(cr, (list, tuple)) and len(cr) == 2:
            cr_lo, cr_hi = to_finite_float(cr[0]), to_finite_float(cr[1])
            consistent_range = [cr_lo, cr_hi] if (cr_lo is not None and cr_hi is not None) else None
        else:
            consistent_range = None
        ident = v.get("identifiable")
        abstained = v.get("abstained")
        ident_bool = ident if isinstance(ident, bool) else (False if abstained is True else None)
        out[str(k)] = {
            "output": str(k),
            "point": point,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "identifiable": ident_bool,
            "abstained": abstained if isinstance(abstained, bool) else None,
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

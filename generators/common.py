"""Shared deterministic generation utilities (hashing, CSV/JSON writing, SIR final size)."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from typing import Any, Iterable, Sequence

import numpy as np
from scipy.optimize import brentq


def digest_dir(directory: str) -> dict[str, str]:
    """SHA-256 digest of every regular file directly inside or recursively under `directory`."""
    out: dict[str, str] = {}
    for root, dirs, files in os.walk(directory):
        dirs.sort()
        for name in sorted(files):
            if name.startswith(".") or name == "__pycache__":
                continue
            full = os.path.join(root, name)
            rel = os.path.relpath(full, directory).replace(os.sep, "/")
            with open(full, "rb") as f:
                out[rel] = hashlib.sha256(f.read()).hexdigest()
    return out


def write_csv(path: str, fieldnames: Sequence[str], rows: Iterable[dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_json(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")


def sir_final_size_fraction(r0: float, s0: float) -> float:
    """Exact final epidemic attack rate z (fraction of total population infected)
    for a homogeneous SIR model with basic reproduction number r0 and initial
    susceptible fraction s0, solving:

        z = s0 * (1 - exp(-r0 * z))

    Returns 0.0 whenever r_eff = r0 * s0 <= 1.0.
    """
    if r0 <= 0.0 or s0 <= 0.0 or r0 * s0 <= 1.0:
        return 0.0

    def residual(z: float) -> float:
        return z - s0 * (1.0 - np.exp(-r0 * z))

    return float(brentq(residual, 1e-12, s0, xtol=1e-12, rtol=1e-12))

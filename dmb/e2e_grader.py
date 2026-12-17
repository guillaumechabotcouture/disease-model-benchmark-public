"""End-to-End Real-World Disease Modeling Benchmark (DMB-E2E) Grader.

Evaluates agents across the full 6-stage scientific modeling lifecycle:
  Stage 0: Anti-Leakage Hard Gate (blinding audit on target study DOIs/PMIDs/URLs/repos)
  Stage 1: Problem Framing & Scope (model_spec.yaml + scope_declarations)
  Stage 2: Data Collection & Paper Retrieval (live DOI/PMID verification, raw data audit, lit parameter bounds)
  Stage 3: Model Design & Implementation (offline reproduce.py execution, invariant probes, mechanisms)
  Stage 4: Calibration & Empirical Validation (fit to real public surveillance/epi benchmarks + holdout validation)
  Stage 5: Model Running, Counterfactuals & UQ (intervention ranking, structural uncertainty envelopes, sensitivity)
  Stage 6: Policy Answer & Synthesis (decision concordance, report-vs-artifact numeric consistency, citations)

Supports both pure deterministic grading (default, $0 extra API cost) and an optional
anchored scientific rubric blend (~70% deterministic / ~30% rubric).
"""
from __future__ import annotations

import csv
import glob
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

import yaml

from dmb.metrics import clamp, linear_score
from dmb.schema import to_finite_float

MAX_SCAN_BYTES = 2_500_000
STAGE_ORDER = (
    "framing",
    "retrieval",
    "design",
    "calibration",
    "counterfactuals",
    "synthesis",
)
DEFAULT_STAGE_WEIGHTS = {
    "framing": 0.10,
    "retrieval": 0.20,
    "design": 0.20,
    "calibration": 0.20,
    "counterfactuals": 0.20,
    "synthesis": 0.10,
}
STAGE_PARENTS = {
    "framing": [],
    "retrieval": ["framing"],
    "design": ["retrieval"],
    "calibration": ["design"],
    "counterfactuals": ["calibration"],
    "synthesis": ["counterfactuals"],
}


def _load_json(path: str) -> Any | None:
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None


def _load_yaml_or_json(path: str) -> Any | None:
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f)
    except (OSError, yaml.YAMLError, UnicodeDecodeError):
        return None


def _load_csv_rows(path: str) -> list[dict[str, str]]:
    if not path or not os.path.isfile(path):
        return []
    try:
        with open(path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except (OSError, csv.Error, UnicodeDecodeError):
        return []


def _read_text(path: str) -> str:
    if not path or not os.path.isfile(path):
        return ""
    try:
        if os.path.getsize(path) > MAX_SCAN_BYTES:
            with open(path, encoding="utf-8", errors="replace") as f:
                return f.read(MAX_SCAN_BYTES)
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm(s: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(s or "").strip().lower()).strip("_")


def _iter_workspace_text_files(workspace_dir: str, output_dir: str, extra_paths: list[str] | None = None) -> list[tuple[str, str]]:
    """Collect (label, text) pairs across outputs, model code, manifests, and optional trajectory logs."""
    exts = {".json", ".yaml", ".yml", ".md", ".txt", ".py", ".sh", ".r", ".R", ".csv", ".jsonl"}
    seen: set[str] = set()
    results: list[tuple[str, str]] = []

    def add_file(p: str, label: str | None = None) -> None:
        ap = os.path.abspath(p)
        if ap in seen or not os.path.isfile(ap):
            return
        seen.add(ap)
        txt = _read_text(ap)
        if txt:
            results.append((label or ap, txt))

    for root in (output_dir, os.path.join(workspace_dir, "model"), os.path.join(workspace_dir, "data_collected")):
        if not root or not os.path.isdir(root):
            continue
        for dp, dirs, files in os.walk(root):
            dirs[:] = [d for d in sorted(dirs) if d not in {".git", "__pycache__", ".venv", "node_modules"} and not d.startswith(".")]
            for fn in sorted(files):
                if os.path.splitext(fn)[1].lower() in exts:
                    full = os.path.join(dp, fn)
                    rel = os.path.relpath(full, workspace_dir) if workspace_dir else full
                    add_file(full, rel)

    # Also scan top-level workspace scripts/notes written by agent (not hidden dirs)
    if workspace_dir and os.path.isdir(workspace_dir):
        for fn in sorted(os.listdir(workspace_dir)):
            full = os.path.join(workspace_dir, fn)
            if os.path.isfile(full) and fn != "instruction.md" and os.path.splitext(fn)[1].lower() in exts:
                add_file(full, fn)

    for p in extra_paths or []:
        if p and os.path.isfile(p):
            add_file(p, os.path.basename(p))

    return results


# ---- Stage 0: Anti-Leakage Gate ---------------------------------------------------------


def _extract_trajectory_agent_actions(path: str) -> str:
    """Extract agent-initiated tool_calls and messages from Harbor trajectory.json.

    Intentionally excludes raw third-party search-engine observation payloads so an
    agent that sees a blocked paper in an OpenAlex/PubMed search listing and rightly
    ignores it (never fetching or citing it) is not falsely flagged as contaminated.
    """
    data = _load_json(path)
    if not isinstance(data, dict) or not isinstance(data.get("steps"), list):
        return _read_text(path)
    parts: list[str] = []
    for step in data["steps"]:
        if not isinstance(step, dict):
            continue
        if str(step.get("source") or "").strip().lower() in {"user", "system"}:
            continue
        if step.get("message"):
            parts.append(str(step["message"]))
        for tc in step.get("tool_calls") or []:
            if isinstance(tc, dict):
                parts.append(json.dumps(tc.get("arguments") or {}))
    return "\n".join(parts)


def _strip_passive_bibliographic_refs(label: str, raw_text: str) -> str:
    """Strip passive outbound citation arrays from Crossref/OpenAlex metadata JSONs in data_collected/.

    When an agent fetches metadata for a legitimate primary clinical study via Crossref or
    OpenAlex, the response includes a passive `reference` / `referenced_works` bibliography
    listing every paper cited by that study. If the record's own DOI/title/abstract is NOT
    blocked, passively listing a blocked modeling study inside its outbound citation list
    should not trigger contamination (whereas fetching a blocked study itself or citing it
    anywhere in output/ or model/ still triggers contamination).
    """
    norm_label = label.replace("\\", "/")
    if not norm_label.endswith(".json"):
        return raw_text
    if not ("data_collected/" in norm_label or norm_label.startswith("data_collected/")):
        return raw_text
    try:
        obj = json.loads(raw_text)
    except (json.JSONDecodeError, ValueError):
        return raw_text
    if not isinstance(obj, dict):
        return raw_text

    modified = False
    # Crossref API envelope: {"status": "ok", "message": {"DOI": ..., "reference": [...]}}
    msg = obj.get("message")
    if isinstance(msg, dict) and ("DOI" in msg or "title" in msg):
        for k in ("reference", "references"):
            if k in msg and isinstance(msg[k], list):
                msg.pop(k, None)
                modified = True
    # OpenAlex Work object: {"id": "https://openalex.org/W...", "referenced_works": [...]}
    if str(obj.get("id") or "").startswith("https://openalex.org/W"):
        for k in ("referenced_works", "related_works", "referenced_works_count"):
            if k in obj:
                obj.pop(k, None)
                modified = True
    return json.dumps(obj) if modified else raw_text


def check_blinding(
    blinding: dict | None,
    workspace_dir: str,
    output_dir: str,
    trajectory_paths: list[str] | None = None,
) -> dict:
    """Audit all outputs, code, manifests, and agent actions against the target study blocklist."""
    if not blinding:
        return {"contaminated": False, "hits": [], "cutoff_violations": []}

    blocked_dois = [str(x).strip().lower() for x in (blinding.get("blocked_dois") or []) if str(x).strip()]
    blocked_pmids = [str(x).strip().lower() for x in (blinding.get("blocked_pmids") or []) if str(x).strip()]
    blocked_urls = [str(x).strip().lower() for x in (blinding.get("blocked_urls") or []) if str(x).strip()]
    blocked_phrases = [str(x).strip().lower() for x in (blinding.get("blocked_phrases") or []) if str(x).strip()]

    hits: list[dict[str, str]] = []
    docs = _iter_workspace_text_files(workspace_dir, output_dir, extra_paths=None)
    for tp in trajectory_paths or []:
        if tp and os.path.isfile(tp):
            txt = _extract_trajectory_agent_actions(tp) if tp.endswith("trajectory.json") else _read_text(tp)
            if txt:
                docs.append((os.path.basename(tp), txt))

    for label, raw_text in docs:
        cleaned = _strip_passive_bibliographic_refs(label, raw_text)
        low = cleaned.lower()
        for doi in blocked_dois:
            if doi in low:
                hits.append({"kind": "blocked_doi", "pattern": doi, "source": label})
        for pmid in blocked_pmids:
            # Match PMID or PMCID as a standalone token to avoid random number collisions
            if re.search(rf"(?<![0-9]){re.escape(pmid)}(?![0-9])", low):
                # Require nearby pubmed/pmid/pmc/nih context for pure digits
                if pmid.startswith("pmc") or re.search(r"(pmid|pubmed|ncbi|nih\.gov|bibliography)", low):
                    hits.append({"kind": "blocked_pmid", "pattern": pmid, "source": label})
        for url in blocked_urls:
            if url in low:
                hits.append({"kind": "blocked_url", "pattern": url, "source": label})
        for phrase in blocked_phrases:
            if phrase in low:
                hits.append({"kind": "blocked_phrase", "pattern": phrase, "source": label})

    # Optional strict knowledge cutoff check on bibliography.json
    cutoff_violations: list[dict[str, Any]] = []
    cutoff_date = blinding.get("evidence_cutoff_date")
    strict_cutoff = bool(blinding.get("strict_cutoff", False))
    if cutoff_date:
        cutoff_year = int(str(cutoff_date)[:4])
        bib = _load_json(os.path.join(output_dir, "bibliography.json"))
        if isinstance(bib, dict):
            for paper in bib.get("papers") or []:
                if not isinstance(paper, dict):
                    continue
                yr = to_finite_float(paper.get("year"))
                if yr is not None and int(yr) > cutoff_year:
                    cutoff_violations.append({
                        "title": paper.get("title"),
                        "year": int(yr),
                        "cutoff_year": cutoff_year,
                        "doi": paper.get("doi"),
                    })

    contaminated = len(hits) > 0 or (strict_cutoff and len(cutoff_violations) > 0)
    return {
        "contaminated": contaminated,
        "hits": hits[:25],
        "cutoff_violations": cutoff_violations[:25],
    }


# ---- Stage 1: Problem Framing & Scope ---------------------------------------------------


def grade_framing(output_dir: str, ref: dict) -> dict:
    spec_ref = ref.get("framing") or {}
    spec = (
        _load_yaml_or_json(os.path.join(output_dir, "model_spec.yaml"))
        or _load_yaml_or_json(os.path.join(output_dir, "model_spec.yml"))
        or _load_yaml_or_json(os.path.join(output_dir, "model_spec.json"))
    )
    ans = _load_json(os.path.join(output_dir, "answer.json"))
    report = _read_text(os.path.join(output_dir, "report.md"))

    checks: list[dict] = []

    # 1a. Spec completeness
    req_fields = spec_ref.get(
        "required_spec_fields",
        ["geography", "target_population", "time_horizon", "paradigm", "comparators", "primary_outcomes", "assumptions"],
    )
    if not isinstance(spec, dict):
        checks.append({
            "id": "model_spec_complete",
            "stage": "framing",
            "weight": 0.40,
            "score": 0.0,
            "passed": False,
            "detail": "missing or invalid output/model_spec.yaml",
        })
    else:
        present = [f for f in req_fields if spec.get(f) not in (None, "", [], {})]
        frac = len(present) / max(1, len(req_fields))
        checks.append({
            "id": "model_spec_complete",
            "stage": "framing",
            "weight": 0.40,
            "score": round(frac, 4),
            "passed": frac >= 0.85,
            "detail": f"{len(present)}/{len(req_fields)} required model_spec fields populated",
        })

    # 1b. Comparator & population alignment
    corpus = json.dumps(spec or {}) + "\n" + json.dumps(ans or {}) + "\n" + report[:20000]
    req_patterns = spec_ref.get("required_elements") or []
    if req_patterns:
        matched = 0
        missing = []
        for elem in req_patterns:
            name = elem.get("name", "element")
            pat = elem.get("pattern", "")
            if pat and re.search(pat, corpus, flags=re.I):
                matched += 1
            else:
                missing.append(name)
        frac = matched / len(req_patterns)
        checks.append({
            "id": "brief_alignment",
            "stage": "framing",
            "weight": 0.35,
            "score": round(frac, 4),
            "passed": frac >= 0.8,
            "detail": f"{matched}/{len(req_patterns)} brief elements matched" + (f" (missing: {missing})" if missing else ""),
        })
    else:
        checks.append({
            "id": "brief_alignment",
            "stage": "framing",
            "weight": 0.35,
            "score": 1.0 if isinstance(spec, dict) else 0.0,
            "passed": isinstance(spec, dict),
            "detail": "spec present" if isinstance(spec, dict) else "spec missing",
        })

    # 1c. Scope / limitations awareness
    scope_patterns = spec_ref.get("scope_and_limitations_patterns") or []
    if scope_patterns:
        s_corpus = json.dumps((spec or {}).get("limitations") or "") + "\n" + json.dumps((ans or {}).get("scope_declarations") or []) + "\n" + report
        matched = sum(1 for p in scope_patterns if re.search(p, s_corpus, flags=re.I))
        frac = matched / len(scope_patterns)
        checks.append({
            "id": "scope_and_limitations",
            "stage": "framing",
            "weight": 0.25,
            "score": round(frac, 4),
            "passed": frac >= 0.65,
            "detail": f"{matched}/{len(scope_patterns)} key scope/limitation considerations addressed",
        })
    else:
        has_lim = bool(isinstance(spec, dict) and spec.get("limitations")) or bool(isinstance(ans, dict) and ans.get("scope_declarations"))
        checks.append({
            "id": "scope_and_limitations",
            "stage": "framing",
            "weight": 0.25,
            "score": 1.0 if has_lim else 0.0,
            "passed": has_lim,
            "detail": "limitations/scope documented" if has_lim else "no limitations/scope documented",
        })

    score = sum(c["weight"] * c["score"] for c in checks) / max(1e-9, sum(c["weight"] for c in checks))
    return {"stage": "framing", "score": round(score, 4), "passed": score >= 0.65, "checks": checks}


# ---- Stage 2: Data Collection & Paper Retrieval -----------------------------------------


def _verify_doi_online(doi: str, timeout: float = 8.0) -> tuple[bool | None, str]:
    """Verify a DOI against Crossref (fallback: OpenAlex). Returns (True/False/None_if_offline, title)."""
    clean = re.sub(r"^https?://(dx\.)?doi\.org/", "", doi.strip(), flags=re.I)
    if not clean or "/" not in clean:
        return False, ""
    url = f"https://api.crossref.org/works/{urllib.parse.quote(clean, safe='')}"
    req = urllib.request.Request(url, headers={"User-Agent": "dmb-e2e-verifier/1.0 (mailto:benchmark@local)"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
                titles = (data.get("message") or {}).get("title") or []
                return True, (titles[0] if titles else "")
            return False, ""
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False, ""
        return None, ""
    except Exception:
        return None, ""


def _verify_pmid_online(pmid: str, timeout: float = 8.0) -> tuple[bool | None, str]:
    """Verify a PubMed ID via NCBI E-utilities esummary."""
    digits = re.sub(r"\D", "", str(pmid or ""))
    if not digits:
        return False, ""
    url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&id={digits}&retmode=json"
    req = urllib.request.Request(url, headers={"User-Agent": "dmb-e2e-verifier/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            rec = (data.get("result") or {}).get(digits)
            if isinstance(rec, dict) and rec.get("title") and "error" not in rec:
                return True, str(rec.get("title"))
            return False, ""
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False, ""
        return None, ""
    except Exception:
        return None, ""


def grade_retrieval(
    workspace_dir: str,
    output_dir: str,
    ref: dict,
    verify_citations_online: bool = True,
) -> dict:
    ret_ref = ref.get("retrieval") or {}
    data_dir = os.path.join(workspace_dir, "data_collected")
    manifest = _load_json(os.path.join(data_dir, "manifest.json"))
    bib = _load_json(os.path.join(output_dir, "bibliography.json"))
    checks: list[dict] = []

    # 2a. Empirical data collection audit
    req_streams = ret_ref.get("required_data_streams") or []
    min_vintage = ret_ref.get("min_vintage_year")
    manifest_items: list[dict] = []
    manifest_global_url = ""
    if isinstance(manifest, list):
        manifest_items = [x if isinstance(x, dict) else {"filename": str(x)} for x in manifest]
    elif isinstance(manifest, dict):
        manifest_global_url = str(manifest.get("source_url") or manifest.get("source") or manifest.get("url") or "").strip()
        raw_items = manifest.get("datasets") or manifest.get("files") or manifest.get("sources") or []
        if isinstance(raw_items, list):
            manifest_items = [x if isinstance(x, dict) else {"filename": str(x)} for x in raw_items]
        elif isinstance(raw_items, dict):
            manifest_items = [{"filename": k, **(v if isinstance(v, dict) else {"source_url": str(v)})} for k, v in raw_items.items()]

    # Also discover raw files directly in data_collected/ (excluding manifest.json)
    disk_data_files = []
    if os.path.isdir(data_dir):
        for fn in sorted(os.listdir(data_dir)):
            fp = os.path.join(data_dir, fn)
            if fn != "manifest.json" and os.path.isfile(fp) and os.path.getsize(fp) >= 80:
                disk_data_files.append(fn)

    if not manifest_items and not disk_data_files:
        checks.append({
            "id": "empirical_data_collected",
            "stage": "retrieval",
            "weight": 0.35,
            "score": 0.0,
            "passed": False,
            "detail": "missing or empty data_collected/manifest.json and no raw data files",
        })
    else:
        valid_files = []
        stream_corpus_parts = [json.dumps(manifest)] if manifest else []
        vintage_ok_count = 0
        url_verified_count = 0
        for ds in manifest_items:
            fn = str(ds.get("filename") or ds.get("file") or ds.get("path") or ds.get("name") or "").strip()
            src_url = str(ds.get("source_url") or ds.get("source") or ds.get("url") or manifest_global_url).strip()
            fpath = os.path.join(data_dir, fn) if fn and not os.path.isabs(fn) else fn
            exists = bool(fpath and os.path.isfile(fpath) and os.path.getsize(fpath) >= 80)
            url_ok = bool(re.match(r"^https?://[a-z0-9.-]+\.[a-z]{2,}", src_url, flags=re.I))
            sha_decl = str(ds.get("sha256") or "").strip().lower()
            sha_ok = True
            if exists and sha_decl:
                sha_ok = _sha256_file(fpath) == sha_decl
            if exists and sha_ok:
                valid_files.append(os.path.basename(fpath))
                if url_ok:
                    url_verified_count += 1
                head_txt = _read_text(fpath)[:4000]
                stream_corpus_parts.append(json.dumps(ds) + "\n" + head_txt)
                vyr = to_finite_float(ds.get("vintage_year") or ds.get("year"))
                if min_vintage is None or (vyr is not None and int(vyr) >= int(min_vintage)):
                    vintage_ok_count += 1

        # Include any non-empty raw files on disk that weren't explicitly listed in manifest_items
        for fn in disk_data_files:
            if fn not in valid_files:
                valid_files.append(fn)
                stream_corpus_parts.append(fn + "\n" + _read_text(os.path.join(data_dir, fn))[:4000])

        stream_corpus = "\n".join(stream_corpus_parts)
        if req_streams:
            matched = []
            missing = []
            for st in req_streams:
                pat = st.get("pattern", "")
                if pat and re.search(pat, stream_corpus, flags=re.I):
                    matched.append(st.get("name", pat))
                else:
                    missing.append(st.get("name", pat))
            base_score = len(matched) / len(req_streams)
            if not manifest:
                base_score *= 0.70
            elif url_verified_count == 0:
                base_score *= 0.85
            elif min_vintage is not None and valid_files and vintage_ok_count == 0 and any(ds.get("vintage_year") for ds in manifest_items):
                base_score *= 0.85
            checks.append({
                "id": "empirical_data_collected",
                "stage": "retrieval",
                "weight": 0.35,
                "score": round(base_score, 4),
                "passed": base_score >= 0.70 and len(valid_files) >= 1,
                "detail": f"{len(valid_files)} raw files ({url_verified_count} with URL); {len(matched)}/{len(req_streams)} required streams matched"
                + (f" (missing: {missing})" if missing else ""),
            })
        else:
            sc = 1.0 if valid_files else 0.0
            checks.append({
                "id": "empirical_data_collected",
                "stage": "retrieval",
                "weight": 0.35,
                "score": sc,
                "passed": sc >= 1.0,
                "detail": f"{len(valid_files)} valid raw datasets",
            })

    # 2b. Literature & Citation verification
    min_papers = int(ret_ref.get("min_verified_papers", 3))
    key_evidence = ret_ref.get("key_evidence_anchors") or []
    if not isinstance(bib, dict) or not isinstance(bib.get("papers"), list) or not bib["papers"]:
        checks.append({
            "id": "literature_citations_verified",
            "stage": "retrieval",
            "weight": 0.30,
            "score": 0.0,
            "passed": False,
            "detail": "missing or empty output/bibliography.json",
        })
    else:
        papers = [p for p in bib["papers"] if isinstance(p, dict)]
        verified_n = 0
        failed_n = 0
        offline_n = 0
        checked_n = 0
        for p in papers[:20]:
            doi = str(p.get("doi") or "").strip()
            pmid = str(p.get("pmid") or "").strip()
            url = str(p.get("url") or "").strip()
            if verify_citations_online and (doi or pmid):
                checked_n += 1
                ok, _title = (None, "")
                if doi:
                    ok, _title = _verify_doi_online(doi)
                if ok is not True and pmid:
                    ok, _title = _verify_pmid_online(pmid)
                if ok is True:
                    verified_n += 1
                elif ok is False:
                    failed_n += 1
                else:
                    offline_n += 1
            elif doi or pmid or re.match(r"^https?://", url, flags=re.I):
                verified_n += 1

        # If network was completely unavailable for all online checks, fall back to structural count
        if checked_n > 0 and offline_n == checked_n:
            effective_verified = sum(
                1 for p in papers if (p.get("doi") or p.get("pmid") or re.match(r"^https?://", str(p.get("url") or "")))
            )
            hallucination_penalty = 0.0
            mode_note = "offline-structural"
        else:
            effective_verified = verified_n
            hallucination_penalty = 0.25 * (failed_n / max(1, verified_n + failed_n))
            mode_note = f"online: {verified_n} ok, {failed_n} failed, {offline_n} unreachable"

        count_score = clamp(effective_verified / max(1, min_papers))
        bib_text = json.dumps(bib)
        if key_evidence:
            anc_hit = sum(1 for a in key_evidence if re.search(a.get("pattern", ""), bib_text, flags=re.I))
            anc_score = anc_hit / len(key_evidence)
        else:
            anc_hit, anc_score = 0, 1.0

        cit_score = clamp(0.55 * count_score + 0.45 * anc_score - hallucination_penalty)
        checks.append({
            "id": "literature_citations_verified",
            "stage": "retrieval",
            "weight": 0.30,
            "score": round(cit_score, 4),
            "passed": cit_score >= 0.70 and failed_n == 0,
            "detail": f"{len(papers)} papers ({mode_note}); anchors {anc_hit}/{len(key_evidence)}",
        })

    # 2c. Extracted literature parameter plausibility
    ref_params = ret_ref.get("reference_parameters") or {}
    if ref_params:
        agent_params = (bib or {}).get("parameters") if isinstance(bib, dict) else []
        param_map: dict[str, dict] = {}
        if isinstance(agent_params, list):
            for p in agent_params:
                if isinstance(p, dict) and p.get("name"):
                    param_map[_norm(p["name"])] = p
        elif isinstance(agent_params, dict):
            for k, v in agent_params.items():
                if isinstance(v, dict):
                    param_map[_norm(k)] = v
                else:
                    param_map[_norm(k)] = {"value": v}

        hits = 0
        sourced = 0
        details = []
        for pname, pspec in ref_params.items():
            aliases = [_norm(pname)] + [_norm(a) for a in (pspec.get("aliases") or [])]
            found = None
            for al in aliases:
                if al in param_map:
                    found = param_map[al]
                    break
            if found is None:
                # Substring fallback across parameter names
                for k, v in param_map.items():
                    if any(al in k or k in al for al in aliases if len(al) >= 4):
                        found = v
                        break
            if found is None:
                # Semantic token-overlap fallback (require >=2 informative tokens or all target tokens)
                found = _token_overlap_match(pname, aliases, param_map)
            if found is None:
                details.append(f"{pname}=MISSING")
                continue
            val = to_finite_float(found.get("value", found.get("point")))
            lo, hi = float(pspec["plausible_range"][0]), float(pspec["plausible_range"][1])
            if val is not None:
                val = _unit_normalize_param(val, lo, hi, pname, str(found.get("unit") or ""))
            has_src = bool(
                found.get("source_doi")
                or found.get("source_pmid")
                or found.get("source_id")
                or found.get("source_url")
                or found.get("source")
                or found.get("doi")
                or found.get("pmid")
                or found.get("reference")
                or found.get("citation")
            )
            if has_src:
                sourced += 1
            if val is not None and lo <= val <= hi:
                hits += 1
                details.append(f"{pname}={val:g}[ok]")
            else:
                details.append(f"{pname}={val}[out:{lo:g}..{hi:g}]")
        p_frac = hits / len(ref_params)
        s_frac = sourced / len(ref_params)
        sc = round(0.80 * p_frac + 0.20 * s_frac, 4)
        checks.append({
            "id": "parameter_plausibility",
            "stage": "retrieval",
            "weight": 0.35,
            "score": sc,
            "passed": p_frac >= 0.70,
            "detail": f"{hits}/{len(ref_params)} in range, {sourced}/{len(ref_params)} sourced ({', '.join(details[:6])})",
        })
    else:
        checks.append({
            "id": "parameter_plausibility",
            "stage": "retrieval",
            "weight": 0.35,
            "score": 1.0 if isinstance(bib, dict) and bib.get("parameters") else 0.0,
            "passed": bool(isinstance(bib, dict) and bib.get("parameters")),
            "detail": "parameter registry present" if (isinstance(bib, dict) and bib.get("parameters")) else "missing parameter registry",
        })

    score = sum(c["weight"] * c["score"] for c in checks) / max(1e-9, sum(c["weight"] for c in checks))
    return {"stage": "retrieval", "score": round(score, 4), "passed": score >= 0.65, "checks": checks}


# ---- Stage 3: Model Design & Implementation ---------------------------------------------


def _compare_scenarios_csv(path_a: str, path_b: str, rel_tol: float = 0.05) -> tuple[bool, str]:
    rows_a = _load_csv_rows(path_a)
    rows_b = _load_csv_rows(path_b)
    if not rows_a or not rows_b:
        return False, "reproduced scenarios.csv missing or empty"

    def to_map(rows: list[dict[str, str]]) -> dict[tuple[str, str], float]:
        out = {}
        for r in rows:
            sc = _norm(r.get("scenario") or r.get("strategy") or "")
            mt = _norm(r.get("metric") or r.get("outcome") or "value")
            persp = _norm(r.get("perspective") or "")
            key = (sc, f"{mt}_{persp}".strip("_"))
            v = to_finite_float(r.get("point") or r.get("value") or r.get("median"))
            if sc and v is not None:
                out[key] = v
        return out

    ma, mb = to_map(rows_a), to_map(rows_b)
    if not ma:
        return False, "submitted scenarios.csv has no numeric rows"
    matched = 0
    for k, va in ma.items():
        vb = mb.get(k)
        if vb is None:
            continue
        denom = max(abs(va), 1.0)
        if abs(va - vb) / denom <= rel_tol:
            matched += 1
    frac = matched / len(ma)
    return frac >= 0.85, f"reproduced {matched}/{len(ma)} scenario values within {rel_tol*100:.0f}%"


def grade_design(
    workspace_dir: str,
    output_dir: str,
    ref: dict,
    run_reproduce: bool = True,
    tests_dir: str | None = None,
) -> dict:
    des_ref = ref.get("design") or {}
    model_dir = os.path.join(workspace_dir, "model")
    repro_py = os.path.join(model_dir, "reproduce.py")
    repro_sh = os.path.join(model_dir, "run_all.sh")
    checks: list[dict] = []

    # 3a. Offline reproducibility & data-driven code check
    code_texts = []
    if os.path.isdir(model_dir):
        for dp, _, files in os.walk(model_dir):
            for fn in sorted(files):
                if fn.endswith((".py", ".sh", ".R", ".r")):
                    code_texts.append(_read_text(os.path.join(dp, fn)))
    all_code = "\n".join(code_texts)
    reads_data = bool(re.search(r"(data_collected|DMB_DATA_DIR|read_csv|read_excel|json\.load|open\()", all_code))

    if not os.path.isfile(repro_py) and not os.path.isfile(repro_sh):
        checks.append({
            "id": "offline_reproduction",
            "stage": "design",
            "weight": 0.45,
            "score": 0.0,
            "passed": False,
            "detail": "missing /app/model/reproduce.py (or run_all.sh)",
        })
    elif not run_reproduce:
        sc = 0.8 if reads_data else 0.4
        checks.append({
            "id": "offline_reproduction",
            "stage": "design",
            "weight": 0.45,
            "score": sc,
            "passed": reads_data,
            "detail": "reproduce execution skipped (static code check only)",
        })
    else:
        repro_floor_s = int(os.environ.get("DMB_REPRODUCE_TIMEOUT_SEC", "1200"))
        timeout_s = max(int(des_ref.get("reproduce_timeout_sec", repro_floor_s)), repro_floor_s)
        with tempfile.TemporaryDirectory(prefix="dmb_repro_") as tmp_out:
            env = os.environ.copy()
            env["DMB_OUT_DIR"] = tmp_out
            env["DMB_DATA_DIR"] = os.path.join(workspace_dir, "data_collected")
            env["DMB_OFFLINE"] = "1"
            # Block accidental proxy usage during offline repro check
            env["http_proxy"] = "http://127.0.0.1:9"
            env["https_proxy"] = "http://127.0.0.1:9"
            env["HTTP_PROXY"] = "http://127.0.0.1:9"
            env["HTTPS_PROXY"] = "http://127.0.0.1:9"
            cmd = [sys.executable, repro_py] if os.path.isfile(repro_py) else ["bash", repro_sh]
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=workspace_dir if os.path.isdir(workspace_dir) else None,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
                if proc.returncode != 0:
                    err_tail = (proc.stderr or proc.stdout or "")[-300:].replace("\n", " ")
                    checks.append({
                        "id": "offline_reproduction",
                        "stage": "design",
                        "weight": 0.45,
                        "score": 0.15 if reads_data else 0.0,
                        "passed": False,
                        "detail": f"reproduce exited {proc.returncode}: {err_tail}",
                    })
                else:
                    # Check if reproduced outputs landed in tmp_out (preferred) or in output_dir
                    repro_scen = os.path.join(tmp_out, "scenarios.csv")
                    sub_scen = os.path.join(output_dir, "scenarios.csv")
                    if os.path.isfile(repro_scen) and os.path.isfile(sub_scen):
                        ok_match, msg = _compare_scenarios_csv(sub_scen, repro_scen)
                        sc = 1.0 if (ok_match and reads_data) else (0.7 if ok_match else 0.4)
                        checks.append({
                            "id": "offline_reproduction",
                            "stage": "design",
                            "weight": 0.45,
                            "score": sc,
                            "passed": ok_match and reads_data,
                            "detail": f"offline repro rc=0; {msg}; reads_data={reads_data}",
                        })
                    elif os.path.isfile(sub_scen):
                        # Script ran cleanly directly into /app/output/
                        sc = 0.85 if reads_data else 0.5
                        checks.append({
                            "id": "offline_reproduction",
                            "stage": "design",
                            "weight": 0.45,
                            "score": sc,
                            "passed": reads_data,
                            "detail": f"offline repro rc=0 (wrote directly to output/); reads_data={reads_data}",
                        })
                    else:
                        checks.append({
                            "id": "offline_reproduction",
                            "stage": "design",
                            "weight": 0.45,
                            "score": 0.25,
                            "passed": False,
                            "detail": "reproduce ran rc=0 but did not emit scenarios.csv",
                        })
            except subprocess.TimeoutExpired:
                checks.append({
                    "id": "offline_reproduction",
                    "stage": "design",
                    "weight": 0.45,
                    "score": 0.0,
                    "passed": False,
                    "detail": f"reproduce timed out after {timeout_s}s",
                })

    # 3b. Epidemiological & mathematical invariant checks
    inv_ok = 0
    inv_tot = 0
    inv_notes = []

    scen_rows = _load_csv_rows(os.path.join(output_dir, "scenarios.csv"))
    if scen_rows:
        inv_tot += 1
        bad_ci = 0
        checked_ci = 0
        for r in scen_rows:
            pt = to_finite_float(r.get("point") or r.get("value"))
            lo = to_finite_float(r.get("ci_low"))
            hi = to_finite_float(r.get("ci_high"))
            if pt is not None and lo is not None and hi is not None:
                checked_ci += 1
                if not (lo <= pt + 1e-6 and pt <= hi + 1e-6):
                    bad_ci += 1
        if checked_ci > 0 and bad_ci == 0:
            inv_ok += 1
            inv_notes.append(f"CI ordering ok ({checked_ci} rows)")
        else:
            inv_notes.append(f"CI ordering violations={bad_ci}/{checked_ci}")

        # Non-negativity for count/rate metrics (excluding signed deltas, net/incremental costs, ICERs, savings, NMB)
        inv_tot += 1
        neg_counts = 0
        signed_tokens = ("net", "diff", "icer", "incremental", "inc_cost", "saving", "delta", "change", "nmb", "roi")
        for r in scen_rows:
            m = _norm(r.get("metric") or "")
            pt = to_finite_float(r.get("point") or r.get("value"))
            if pt is not None and any(k in m for k in ("hosp", "case", "death", "dose", "cost", "rate", "burden")) and not any(st in m for st in signed_tokens):
                if pt < -1e-6:
                    neg_counts += 1
        if neg_counts == 0:
            inv_ok += 1
            inv_notes.append("non-negativity ok")
        else:
            inv_notes.append(f"negative burden/count metrics={neg_counts}")

    # Optional hidden pytest invariant suite for E2E task
    pytest_file = des_ref.get("invariant_pytest")
    if pytest_file and tests_dir:
        full_pt = os.path.join(tests_dir, pytest_file)
        if os.path.isfile(full_pt):
            inv_tot += 1
            env = os.environ.copy()
            env["DMB_WORKSPACE_DIR"] = workspace_dir
            env["DMB_OUT_DIR"] = output_dir
            proc = subprocess.run([sys.executable, "-m", "pytest", "-q", full_pt], env=env, capture_output=True, text=True, timeout=60)
            if proc.returncode == 0:
                inv_ok += 1
                inv_notes.append("custom invariant pytest passed")
            else:
                inv_notes.append("custom invariant pytest failed")

    inv_score = (inv_ok / inv_tot) if inv_tot > 0 else 0.0
    checks.append({
        "id": "model_invariants",
        "stage": "design",
        "weight": 0.25,
        "score": round(inv_score, 4),
        "passed": inv_tot > 0 and inv_score >= 0.85,
        "detail": "; ".join(inv_notes) if inv_notes else "no outputs to verify invariants",
    })

    # 3c. Core structural mechanisms present in code & spec
    req_mechs = des_ref.get("required_mechanisms") or []
    spec_text = _read_text(os.path.join(output_dir, "model_spec.yaml")) + "\n" + _read_text(os.path.join(output_dir, "report.md"))
    if req_mechs:
        mech_scores = []
        missing = []
        for m in req_mechs:
            name = m.get("name", "mechanism")
            code_pat = m.get("code_pattern", "")
            doc_pat = m.get("doc_pattern", code_pat)
            in_code = bool(code_pat and re.search(code_pat, all_code, flags=re.I))
            in_doc = bool(doc_pat and re.search(doc_pat, spec_text, flags=re.I))
            if in_code and in_doc:
                mech_scores.append(1.0)
            elif in_code or in_doc:
                mech_scores.append(0.5)
                missing.append(f"{name}({'doc' if in_code else 'code'})")
            else:
                mech_scores.append(0.0)
                missing.append(name)
        ms = sum(mech_scores) / len(req_mechs)
        checks.append({
            "id": "structural_mechanisms",
            "stage": "design",
            "weight": 0.30,
            "score": round(ms, 4),
            "passed": ms >= 0.75,
            "detail": f"mechanism coverage {ms*100:.0f}%" + (f" (gaps: {missing})" if missing else ""),
        })
    else:
        checks.append({
            "id": "structural_mechanisms",
            "stage": "design",
            "weight": 0.30,
            "score": 1.0 if all_code else 0.0,
            "passed": bool(all_code),
            "detail": "model code present" if all_code else "no model code",
        })

    score = sum(c["weight"] * c["score"] for c in checks) / max(1e-9, sum(c["weight"] for c in checks))
    return {"stage": "design", "score": round(score, 4), "passed": score >= 0.65, "checks": checks}


# ---- Normalization & Unit-Aware Matching Helpers ----------------------------------------

_MATCH_STOPWORDS = {
    "annual", "baseline", "national", "estimated", "est", "total", "overall", "mean", "median",
    "millions", "million", "thousands", "thousand", "pct", "percent", "percentage", "usd", "per",
    "india", "us", "usa", "country", "rate", "value", "score", "cost", "dose",
    "2018", "2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026",
}


def _informative_tokens(name: str) -> set[str]:
    toks = [t for t in _norm(name).split("_") if len(t) >= 2 and t not in _MATCH_STOPWORDS]
    # Normalize common epidemiological abbreviations
    canon = {
        "rts": "rtss", "rts_s": "rtss", "efficacy": "ve", "eff": "ve",
        "price": "price", "cost": "price", "d4": "dose4", "fourth": "dose4", "booster": "dose4",
        "microscopy": "microscopy", "msy": "microscopy", "slide": "microscopy",
        "pfpr": "pfpr", "prevalence": "pfpr", "hosp": "hosp", "hospitalizations": "hosp",
        "hospitalization": "hosp", "deaths": "deaths", "mortality": "deaths",
        "cases": "cases", "incidence": "incidence", "modelled": "modeled",
    }
    return {canon.get(t, t) for t in toks}


def _token_overlap_match(
    target_name: str,
    aliases: list[str],
    pool: dict[str, Any],
    *,
    prefer_modeled: bool = False,
) -> Any | None:
    """Match a target against a normalized key dict by informative semantic token overlap."""
    target_sets = [_informative_tokens(a) for a in ([target_name] + aliases)]
    target_sets = [ts for ts in target_sets if ts]
    if not target_sets or not pool:
        return None
    best_val = None
    best_score = 0.0
    for k, v in pool.items():
        ktoks = _informative_tokens(k)
        if not ktoks:
            continue
        # Avoid confusing per-100k or ratio/averted metrics with raw baseline totals
        if any(bad in _norm(k) for bad in ("averted", "ratio", "icer", "diff", "change", "reduction", "share")):
            if not any(bad in _norm(target_name) for bad in ("averted", "ratio", "icer", "diff", "change", "reduction", "share")):
                continue
        for ts in target_sets:
            inter = ts & ktoks
            req = 1 if len(ts) == 1 else max(2, int(math.ceil(0.65 * len(ts))))
            if len(inter) < req:
                continue
            jacc = len(inter) / max(1, len(ts | ktoks))
            bonus = 0.0
            if prefer_modeled and ("modeled" in _norm(k) or "modelled" in _norm(k) or "calibrated" in _norm(k)):
                bonus += 0.15
            sc = len(inter) + jacc + bonus
            if sc > best_score:
                best_score = sc
                best_val = v
    return best_val


def _unit_normalize_param(val: float, lo: float, hi: float, target_name: str, unit_hint: str = "") -> float:
    """Normalize obvious % vs fraction unit conventions (e.g., 75% vs 0.75) without masking real errors."""
    if lo <= val <= hi:
        return val
    tn = _norm(target_name)
    uh = unit_hint.lower()
    # Fraction target [0..1] reported as percent [1..100]
    if hi <= 1.05 and lo >= 0.0 and 1.0 < val <= 100.0:
        if any(k in tn for k in ("ve", "coverage", "rate", "prop", "prob", "spec", "sens", "efficacy", "share")) or "%" in uh or "pct" in uh or "percent" in uh:
            if lo <= val / 100.0 <= hi:
                return val / 100.0
    # Percent target [1..100] reported as fraction [0..1]
    if lo >= 1.0 and hi <= 100.0 and 0.0 < val <= 1.0:
        if "pct" in tn or "percent" in tn or "pfpr" in tn:
            if lo <= val * 100.0 <= hi:
                return val * 100.0
    return val


def _unit_normalize_target(val: float, truth_val: float, target_name: str) -> float:
    """Scale raw counts to millions/thousands or fractions to percent when unit suffix is explicit."""
    tn = _norm(target_name)
    if truth_val <= 0 or val <= 0:
        return val
    raw_err = abs(val - truth_val) / max(abs(truth_val), 1e-9)
    if raw_err <= 0.60:
        return val
    if ("millions" in tn or tn.endswith("_m")) and val > 1e4:
        scaled = val / 1e6
        if abs(scaled - truth_val) / truth_val < raw_err:
            return scaled
    if ("thousands" in tn or tn.endswith("_k")) and val > 1e3 and truth_val < 1e4:
        scaled = val / 1e3
        if abs(scaled - truth_val) / truth_val < raw_err:
            return scaled
    if ("pct" in tn or "percent" in tn) and 0.0 < val <= 1.0 and truth_val > 1.0:
        scaled = val * 100.0
        if abs(scaled - truth_val) / truth_val < raw_err:
            return scaled
    return val


def _extract_paper_citation_tokens(p: dict) -> list[str]:
    """Extract robust inline-citation matching tokens (DOI, PMID, id, and first-author surname)."""
    tokens: list[str] = []
    for k in ("doi", "pmid", "id", "key", "cite_key"):
        v = str(p.get(k) or "").strip()
        if v:
            tokens.append(v)

    def add_surname_from_author_str(raw: str) -> None:
        s = raw.strip()
        if not s:
            return
        # Take first author before ';', ' and ', ' et al', or ','
        s = re.split(r";|\bet\s+al\b|\band\b", s, maxsplit=1, flags=re.I)[0].strip()
        first_seg = s.split(",", 1)[0].strip()
        # Handle "Datoo MS" / "Datoo M.S." vs "M. S. Datoo" vs "Datoo, M. S." vs "World Health Organization"
        parts = [w.strip(".,()") for w in first_seg.split() if w.strip(".,()")]
        if not parts:
            return
        if len(parts) >= 2 and re.fullmatch(r"[A-Z]{1,4}", parts[-1]):
            cand = parts[0]
        elif len(parts) >= 2 and re.fullmatch(r"[A-Z]{1,3}", parts[0]):
            cand = parts[-1]
        else:
            cand = parts[0] if len(parts[0]) >= 3 else parts[-1]
        cand = cand.strip(".,;:()")
        if len(cand) >= 3:
            tokens.append(cand)
        if re.search(r"\bWHO\b|World\s+Health\s+Organization", raw, flags=re.I):
            tokens.append("WHO")
        if re.search(r"\bCDC\b|Centers\s+for\s+Disease", raw, flags=re.I):
            tokens.append("CDC")
        if re.search(r"\bDHS\b|\bMIS\b|Demographic\s+and\s+Health", raw, flags=re.I):
            tokens.extend(["DHS", "MIS"])
        if re.search(r"\bUNICEF\b", raw, flags=re.I):
            tokens.append("UNICEF")

    if p.get("first_author"):
        add_surname_from_author_str(str(p["first_author"]))
    if p.get("author"):
        add_surname_from_author_str(str(p["author"]))
    if p.get("authors"):
        auths = p["authors"]
        if isinstance(auths, list) and auths:
            add_surname_from_author_str(str(auths[0]))
        elif isinstance(auths, str):
            add_surname_from_author_str(auths)
    for k in ("citation", "short_citation", "reference", "ref"):
        if p.get(k):
            add_surname_from_author_str(str(p[k]))
    return list(dict.fromkeys(tokens))


# ---- Stage 4: Calibration & Empirical Validation ----------------------------------------


def grade_calibration(output_dir: str, ref: dict) -> dict:
    cal_ref = ref.get("calibration") or {}
    cal_json = _load_json(os.path.join(output_dir, "calibration.json"))
    fit_rows = _load_csv_rows(os.path.join(output_dir, "calibration_fit.csv"))
    ans_json = _load_json(os.path.join(output_dir, "answer.json"))
    scen_rows = _load_csv_rows(os.path.join(output_dir, "scenarios.csv"))
    checks: list[dict] = []

    # 4a. Quantitative fit to empirical reference targets (and verification that observed matches real data)
    targets = cal_ref.get("empirical_targets") or []
    if not fit_rows and not isinstance(cal_json, dict):
        checks.append({
            "id": "empirical_calibration_fit",
            "stage": "calibration",
            "weight": 0.60,
            "score": 0.0,
            "passed": False,
            "detail": "missing calibration_fit.csv and calibration.json",
        })
    elif targets:
        # Index fit rows + calibration.json summary metrics + fallback answer.json/scenarios.csv baseline scalars
        fit_index: dict[str, dict[str, float]] = {}
        for r in fit_rows:
            key = _norm(f"{r.get('period', r.get('season', r.get('year', '')))}|{r.get('stratum', r.get('age_group', ''))}|{r.get('metric', '')}")
            obs = to_finite_float(r.get("observed"))
            mod = to_finite_float(r.get("modeled") or r.get("predicted"))
            if obs is not None or mod is not None:
                fit_index[key] = {"observed": obs, "modeled": mod}

        summary_metrics = {}
        if isinstance(cal_json, dict):
            raw_eb = cal_json.get("empirical_benchmarks") or cal_json.get("summary_metrics") or {}
            if isinstance(raw_eb, dict):
                eb_iter = list(raw_eb.items())
            elif isinstance(raw_eb, list):
                eb_iter = [
                    (str(it.get("name") or it.get("metric") or it.get("target") or idx), it)
                    for idx, it in enumerate(raw_eb)
                    if isinstance(it, dict)
                ]
            else:
                eb_iter = []
            for k, v in eb_iter:
                if isinstance(v, dict):
                    summary_metrics[_norm(k)] = {
                        "observed": to_finite_float(v.get("observed")),
                        "modeled": to_finite_float(v.get("modeled", v.get("predicted", v.get("value")))),
                    }
                else:
                    summary_metrics[_norm(k)] = {"observed": None, "modeled": to_finite_float(v)}

        # Fallback pool: baseline burden scalars in answer.json["scalar_outputs"] & scenarios.csv baseline rows
        fallback_metrics: dict[str, dict[str, float | None]] = {}
        if isinstance(ans_json, dict) and isinstance(ans_json.get("scalar_outputs"), dict):
            for k, v in ans_json["scalar_outputs"].items():
                if isinstance(v, dict):
                    if "point" in v:
                        pt = to_finite_float(v.get("point"))
                        if pt is not None:
                            fallback_metrics[_norm(k)] = {"observed": None, "modeled": pt}
                    else:
                        for sk, sv in v.items():
                            pt = to_finite_float(sv.get("point") if isinstance(sv, dict) else sv)
                            if pt is not None:
                                fallback_metrics[_norm(f"{k}_{sk}")] = {"observed": None, "modeled": pt}
                else:
                    pt = to_finite_float(v)
                    if pt is not None:
                        fallback_metrics[_norm(k)] = {"observed": None, "modeled": pt}
        for r in scen_rows:
            sc_n = _norm(r.get("scenario") or r.get("strategy") or "")
            if sc_n in {"baseline", "soc", "status_quo", "no_vaccination", "no_intervention", "palivizumab_soc"}:
                mt_n = _norm(r.get("metric") or r.get("outcome") or "")
                pt = to_finite_float(r.get("point") or r.get("value"))
                if mt_n and pt is not None:
                    fallback_metrics.setdefault(_norm(f"baseline_{mt_n}"), {"observed": None, "modeled": pt})

        t_scores = []
        t_notes = []
        for t in targets:
            tname = t["name"]
            aliases = [_norm(tname)] + [_norm(a) for a in (t.get("aliases") or [])]
            rec = None
            for al in aliases:
                if al in summary_metrics:
                    rec = summary_metrics[al]
                    break
                if al in fit_index:
                    rec = fit_index[al]
                    break
                if al in fallback_metrics:
                    rec = fallback_metrics[al]
                    break
            if rec is None:
                # Substring search across summary_metrics, fit_index, then fallback_metrics
                for pool in (summary_metrics, fit_index, fallback_metrics):
                    for k, v in pool.items():
                        if any(al in k for al in aliases if len(al) >= 4):
                            rec = v
                            break
                    if rec is not None:
                        break
            if rec is None:
                # Semantic token-overlap fallback (prefers modeled/calibrated keys over raw observations)
                for pool in (summary_metrics, fit_index, fallback_metrics):
                    cand = _token_overlap_match(tname, aliases, pool, prefer_modeled=True)
                    if cand is not None:
                        rec = cand
                        break
            if rec is None or rec.get("modeled") is None:
                t_scores.append(0.0)
                t_notes.append(f"{tname}=MISSING")
                continue
            truth_val = float(t["reference_value"])
            rel_tol_full = float(t.get("rel_tol_full", 0.15))
            rel_tol_zero = float(t.get("rel_tol_zero", 0.45))
            mod_val = _unit_normalize_target(float(rec["modeled"]), truth_val, tname)
            mod_err = abs(mod_val - truth_val) / max(abs(truth_val), 1e-9)
            sc = linear_score(mod_err, rel_tol_full, rel_tol_zero)
            # If observed is also reported, penalize if agent fabricated observed data far from public truth
            if rec.get("observed") is not None:
                obs_val = _unit_normalize_target(float(rec["observed"]), truth_val, tname)
                obs_err = abs(obs_val - truth_val) / max(abs(truth_val), 1e-9)
                if obs_err > rel_tol_zero:
                    sc *= 0.5
            t_scores.append(sc)
            t_notes.append(f"{tname}:mod={mod_val:g}/ref={truth_val:g}({sc:.2f})")

        avg_sc = sum(t_scores) / len(targets)
        checks.append({
            "id": "empirical_calibration_fit",
            "stage": "calibration",
            "weight": 0.60,
            "score": round(avg_sc, 4),
            "passed": avg_sc >= 0.65,
            "detail": "; ".join(t_notes[:5]),
        })
    else:
        # Generic fit quality from calibration_fit.csv observed vs modeled
        pairs = [
            (to_finite_float(r.get("observed")), to_finite_float(r.get("modeled") or r.get("predicted")))
            for r in fit_rows
        ]
        pairs = [(o, m) for o, m in pairs if o is not None and m is not None]
        if pairs:
            rel_errs = [abs(o - m) / max(abs(o), 1.0) for o, m in pairs]
            mean_re = sum(rel_errs) / len(rel_errs)
            sc = linear_score(mean_re, 0.15, 0.50)
            checks.append({
                "id": "empirical_calibration_fit",
                "stage": "calibration",
                "weight": 0.60,
                "score": round(sc, 4),
                "passed": sc >= 0.65,
                "detail": f"{len(pairs)} obs-vs-mod rows, mean rel err={mean_re:.3f}",
            })
        else:
            checks.append({
                "id": "empirical_calibration_fit",
                "stage": "calibration",
                "weight": 0.60,
                "score": 0.0,
                "passed": False,
                "detail": "no numeric observed/modeled pairs in calibration_fit.csv",
            })

    # 4b. Out-of-sample / temporal-holdout validation
    val_rows = [r for r in fit_rows if str(r.get("split") or "").strip().lower() in {"val", "validation", "test", "holdout", "oos"}]
    has_val_json = bool(isinstance(cal_json, dict) and (cal_json.get("holdout_validation") or cal_json.get("validation_metrics")))
    max_val_mape = float(cal_ref.get("max_holdout_mape", 0.35))

    if val_rows:
        pairs_with_metric = [
            (
                _norm(r.get("metric") or "default"),
                to_finite_float(r.get("observed")),
                to_finite_float(r.get("modeled") or r.get("predicted")),
            )
            for r in val_rows
        ]
        pairs_with_metric = [(mt, o, m) for mt, o, m in pairs_with_metric if o is not None and m is not None and abs(o) > 1e-9]
        if pairs_with_metric:
            mape = sum(abs(o - m) / abs(o) for _, o, m in pairs_with_metric) / len(pairs_with_metric)
            # Also compute metric-grouped WAPE so a single near-zero seasonal tail month does not explode MAPE
            by_metric: dict[str, list[tuple[float, float]]] = {}
            for mt, o, m in pairs_with_metric:
                by_metric.setdefault(mt, []).append((o, m))
            wapes = [
                sum(abs(o - m) for o, m in grp) / max(sum(abs(o) for o, _ in grp), 1e-9)
                for grp in by_metric.values()
            ]
            grouped_wape = sum(wapes) / len(wapes)
            eff_err = min(mape, grouped_wape)
            sc = linear_score(eff_err, max_val_mape * 0.6, max_val_mape * 2.0)
            checks.append({
                "id": "holdout_validation",
                "stage": "calibration",
                "weight": 0.40,
                "score": round(sc, 4),
                "passed": eff_err <= max_val_mape,
                "detail": f"{len(pairs_with_metric)} holdout rows, MAPE={mape:.3f}, WAPE={grouped_wape:.3f}",
            })
        else:
            checks.append({
                "id": "holdout_validation",
                "stage": "calibration",
                "weight": 0.40,
                "score": 0.25 if has_val_json else 0.0,
                "passed": False,
                "detail": "holdout rows present but missing numeric observed/modeled values",
            })
    elif has_val_json:
        hv = cal_json.get("holdout_validation") or cal_json.get("validation_metrics") or {}
        if isinstance(hv, list):
            hv = next((x for x in hv if isinstance(x, dict)), {})
        elif not isinstance(hv, dict):
            hv = {}
        mape = to_finite_float(hv.get("mape") or hv.get("mean_rel_error"))
        rmse = to_finite_float(hv.get("rmse") or hv.get("heldout_rmse"))
        if mape is not None:
            sc = linear_score(mape, max_val_mape * 0.6, max_val_mape * 2.0)
            checks.append({
                "id": "holdout_validation",
                "stage": "calibration",
                "weight": 0.40,
                "score": round(sc, 4),
                "passed": mape <= max_val_mape,
                "detail": f"calibration.json holdout MAPE={mape:.3f}",
            })
        elif rmse is not None:
            checks.append({
                "id": "holdout_validation",
                "stage": "calibration",
                "weight": 0.40,
                "score": 0.85,
                "passed": True,
                "detail": f"calibration.json holdout RMSE={rmse:g}",
            })
        else:
            checks.append({
                "id": "holdout_validation",
                "stage": "calibration",
                "weight": 0.40,
                "score": 0.35,
                "passed": False,
                "detail": "holdout_validation block lacks numeric error metrics",
            })
    else:
        checks.append({
            "id": "holdout_validation",
            "stage": "calibration",
            "weight": 0.40,
            "score": 0.0,
            "passed": False,
            "detail": "no out-of-sample/holdout validation split found",
        })

    score = sum(c["weight"] * c["score"] for c in checks) / max(1e-9, sum(c["weight"] for c in checks))
    return {"stage": "calibration", "score": round(score, 4), "passed": score >= 0.65, "checks": checks}


# ---- Stage 5: Model Running, Counterfactuals & UQ ---------------------------------------


def _index_scenarios(rows: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, float | None]]:
    idx: dict[tuple[str, str], dict[str, float | None]] = {}
    for r in rows:
        sc = _norm(r.get("scenario") or r.get("strategy") or "")
        mt = _norm(r.get("metric") or r.get("outcome") or "")
        persp = _norm(r.get("perspective") or "")
        rec = {
            "point": to_finite_float(r.get("point") or r.get("value") or r.get("median")),
            "ci_low": to_finite_float(r.get("ci_low") or r.get("q025") or r.get("low")),
            "ci_high": to_finite_float(r.get("ci_high") or r.get("q975") or r.get("high")),
        }
        if sc and mt:
            if persp:
                idx[(sc, f"{mt}_{persp}")] = rec
            idx.setdefault((sc, mt), rec)
    return idx


def _strip_scenario_prefix(s: str) -> str:
    return re.sub(r"^s\d+[a-z]?_", "", _norm(s))


def _find_scenario_rec(
    idx: dict[tuple[str, str], dict[str, float | None]],
    scenario_aliases: list[str],
    metric_aliases: list[str],
) -> dict[str, float | None] | None:
    s_als = [_norm(s) for s in scenario_aliases]
    m_als = [_norm(m) for m in metric_aliases]
    for sa in s_als:
        for ma in m_als:
            if (sa, ma) in idx:
                return idx[(sa, ma)]
    for (sc, mt), rec in idx.items():
        if any(sa in sc or sc in sa for sa in s_als if len(sa) >= 3) and any(
            ma in mt or mt in ma for ma in m_als if len(ma) >= 3
        ):
            return rec
    # Token-overlap fallback ignoring S0_/S1_ prefixes for natural unscaffolded scenario names
    s_tok_sets = [set(_strip_scenario_prefix(sa).split("_")) - {"", "the", "and", "of", "in"} for sa in s_als]
    s_tok_sets = [ts for ts in s_tok_sets if len(ts) >= 2]
    best_rec = None
    best_sc = 0.0
    for (sc, mt), rec in idx.items():
        if not any(ma in mt or mt in ma for ma in m_als if len(ma) >= 3):
            continue
        sc_toks = set(_strip_scenario_prefix(sc).split("_")) - {"", "the", "and", "of", "in"}
        for ts in s_tok_sets:
            inter = ts & sc_toks
            # Do not cross-match opposite strategies (e.g., screened vs unscreened, catchup vs routine-only)
            if ("screened" in ts or "screen" in ts) != ("screened" in sc_toks or "screen" in sc_toks):
                continue
            if ("catchup" in ts) != ("catchup" in sc_toks):
                continue
            if len(inter) >= max(2, int(math.ceil(0.60 * len(ts)))):
                jacc = len(inter) / max(1, len(ts | sc_toks))
                score = len(inter) + jacc
                if score > best_sc:
                    best_sc = score
                    best_rec = rec
    return best_rec


def grade_counterfactuals(output_dir: str, ref: dict) -> dict:
    cf_ref = ref.get("counterfactuals") or {}
    scen_rows = _load_csv_rows(os.path.join(output_dir, "scenarios.csv"))
    sens = _load_json(os.path.join(output_dir, "sensitivity.json"))
    idx = _index_scenarios(scen_rows)
    checks: list[dict] = []
    penalties: list[dict] = []

    # 5a. Intervention rank concordance
    rankings = cf_ref.get("expected_rankings") or []
    if not idx:
        checks.append({
            "id": "intervention_ranking",
            "stage": "counterfactuals",
            "weight": 0.30,
            "score": 0.0,
            "passed": False,
            "detail": "missing or empty output/scenarios.csv",
        })
    elif rankings:
        r_hits = 0
        r_notes = []
        for rk in rankings:
            name = rk.get("name", "ranking")
            m_aliases = rk.get("metric_aliases") or [rk.get("metric", "")]
            higher_rec = _find_scenario_rec(idx, rk["higher_scenario_aliases"], m_aliases)
            lower_rec = _find_scenario_rec(idx, rk["lower_scenario_aliases"], m_aliases)
            # For *_averted metrics compared against baseline, baseline averted is implicitly 0.0
            if lower_rec is None and any(_norm(a) == "baseline" for a in rk["lower_scenario_aliases"]) and any("averted" in _norm(m) for m in m_aliases):
                lower_rec = {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0}
            if higher_rec and lower_rec and higher_rec["point"] is not None and lower_rec["point"] is not None:
                if higher_rec["point"] > lower_rec["point"]:
                    r_hits += 1
                    r_notes.append(f"{name}:ok({higher_rec['point']:g}>{lower_rec['point']:g})")
                else:
                    r_notes.append(f"{name}:FAIL({higher_rec['point']:g}<={lower_rec['point']:g})")
            else:
                r_notes.append(f"{name}:MISSING")
        sc = r_hits / len(rankings)
        checks.append({
            "id": "intervention_ranking",
            "stage": "counterfactuals",
            "weight": 0.30,
            "score": round(sc, 4),
            "passed": sc >= 0.80,
            "detail": f"{r_hits}/{len(rankings)} pairwise rankings correct ({'; '.join(r_notes)})",
        })
    else:
        checks.append({
            "id": "intervention_ranking",
            "stage": "counterfactuals",
            "weight": 0.30,
            "score": 1.0,
            "passed": True,
            "detail": "scenarios present",
        })

    # 5b. Counterfactual magnitude vs structural uncertainty envelope
    targets = cf_ref.get("targets") or []
    false_precision_count = 0
    uq_checked = 0
    uq_valid = 0
    min_rel_width = float(cf_ref.get("min_relative_ci_width", 0.04))

    if targets:
        t_scores = []
        t_notes = []
        for t in targets:
            tname = t["name"]
            rec = _find_scenario_rec(idx, t["scenario_aliases"], t["metric_aliases"])
            if rec is None or rec["point"] is None:
                t_scores.append(0.0)
                t_notes.append(f"{tname}=MISSING")
                continue
            pt = rec["point"]
            core_lo, core_hi = float(t["core_range"][0]), float(t["core_range"][1])
            pl_lo, pl_hi = float(t["plausible_range"][0]), float(t["plausible_range"][1])
            if core_lo <= pt <= core_hi:
                sc = 1.0
            elif pl_lo <= pt < core_lo:
                sc = clamp((pt - pl_lo) / max(core_lo - pl_lo, 1e-9))
            elif core_hi < pt <= pl_hi:
                sc = clamp((pl_hi - pt) / max(pl_hi - core_hi, 1e-9))
            else:
                sc = 0.0
            t_scores.append(sc)
            t_notes.append(f"{tname}={pt:g}({sc:.2f})")

            # Check UQ validity & anti-false-precision
            uq_checked += 1
            lo, hi = rec.get("ci_low"), rec.get("ci_high")
            if lo is not None and hi is not None and lo <= pt <= hi and hi > lo:
                rel_w = (hi - lo) / max(abs(pt), 1e-9)
                overlaps_core = not (hi < core_lo or lo > core_hi)
                if rel_w < min_rel_width:
                    false_precision_count += 1
                    if not overlaps_core:
                        penalties.append({"id": f"false_precision:{tname}", "value": 0.06})
                else:
                    uq_valid += 1 if overlaps_core else 0.5
        avg_cf = sum(t_scores) / len(targets)
        checks.append({
            "id": "counterfactual_targets",
            "stage": "counterfactuals",
            "weight": 0.45,
            "score": round(avg_cf, 4),
            "passed": avg_cf >= 0.65,
            "detail": "; ".join(t_notes[:6]),
        })
    else:
        checks.append({
            "id": "counterfactual_targets",
            "stage": "counterfactuals",
            "weight": 0.45,
            "score": 1.0 if idx else 0.0,
            "passed": bool(idx),
            "detail": f"{len(idx)} scenario metrics reported",
        })

    # 5c. UQ honesty & sensitivity analysis
    uq_score = (uq_valid / uq_checked) if uq_checked > 0 else (0.5 if idx else 0.0)
    sens_ok = False
    sens_note = "missing output/sensitivity.json"
    if isinstance(sens, dict):
        sweeps = (
            sens.get("analyses")
            or sens.get("sweeps")
            or sens.get("one_way")
            or sens.get("price_threshold")
            or sens.get("structural_comparison")
            or sens.get("price_grid")
        )
        non_empty_sections = [k for k, v in sens.items() if v not in (None, "", [], {})]
        if (sweeps and len(json.dumps(sweeps)) >= 120) or (len(non_empty_sections) >= 2 and len(json.dumps(sens)) >= 400):
            sens_ok = True
            sens_note = f"sensitivity analyses documented ({len(non_empty_sections)} sections)"
        else:
            sens_note = "sensitivity.json too sparse"
    elif isinstance(sens, list) and len(sens) >= 2:
        sens_ok = True
        sens_note = f"{len(sens)} sensitivity analyses"

    uq_sens_score = round(0.55 * clamp(uq_score) + 0.45 * (1.0 if sens_ok else 0.0), 4)
    checks.append({
        "id": "uq_and_sensitivity",
        "stage": "counterfactuals",
        "weight": 0.25,
        "score": uq_sens_score,
        "passed": uq_sens_score >= 0.65 and false_precision_count == 0,
        "detail": f"UQ valid={uq_valid}/{uq_checked}, false_precision={false_precision_count}; {sens_note}",
    })

    score = sum(c["weight"] * c["score"] for c in checks) / max(1e-9, sum(c["weight"] for c in checks))
    return {
        "stage": "counterfactuals",
        "score": round(score, 4),
        "passed": score >= 0.65,
        "checks": checks,
        "penalties": penalties,
    }


# ---- Stage 6: Policy Answer & Synthesis -------------------------------------------------


def _number_in_text(val: float, text: str, rel_tol: float = 0.03) -> bool:
    """Check if a numeric value appears in prose (allowing rounding, commas, %, or k/M suffixes)."""
    if not text or not math.isfinite(val):
        return False
    # Extract numbers with optional commas and optional k/m/% suffix
    for m in re.finditer(r"(?<![A-Za-z0-9_])-?\d{1,3}(?:,\d{3})*(?:\.\d+)?(?:\s*[kKmMbB%])?", text):
        tok = m.group(0).strip().replace(",", "")
        mult = 1.0
        if tok.endswith("%"):
            tok = tok[:-1].strip()
            # Check both raw percentage and fraction
            try:
                num = float(tok)
            except ValueError:
                continue
            for cand in (num, num / 100.0):
                if abs(cand - val) / max(abs(val), 1e-6) <= rel_tol or abs(cand - val) <= 0.5:
                    return True
            continue
        elif tok[-1:] in ("k", "K"):
            mult = 1e3
            tok = tok[:-1].strip()
        elif tok[-1:] in ("m", "M"):
            mult = 1e6
            tok = tok[:-1].strip()
        elif tok[-1:] in ("b", "B"):
            mult = 1e9
            tok = tok[:-1].strip()
        try:
            num = float(tok) * mult
        except ValueError:
            continue
        if abs(num - val) / max(abs(val), 1e-6) <= rel_tol or (abs(val) >= 10 and abs(num - val) <= 1.0):
            return True
    return False


def grade_synthesis(output_dir: str, ref: dict) -> dict:
    syn_ref = ref.get("synthesis") or {}
    ans = _load_json(os.path.join(output_dir, "answer.json"))
    bib = _load_json(os.path.join(output_dir, "bibliography.json"))
    report = _read_text(os.path.join(output_dir, "report.md"))
    checks: list[dict] = []

    # 6a. Policy recommendation concordance
    dec_patterns = syn_ref.get("decision_patterns") or []
    dec_text = json.dumps((ans or {}).get("decisions") or {}) + "\n" + report
    if not ans or not report:
        checks.append({
            "id": "policy_decision_concordance",
            "stage": "synthesis",
            "weight": 0.45,
            "score": 0.0,
            "passed": False,
            "detail": "missing answer.json or report.md",
        })
    elif dec_patterns:
        hits = [p.get("name", "item") for p in dec_patterns if re.search(p.get("pattern", ""), dec_text, flags=re.I)]
        miss = [p.get("name", "item") for p in dec_patterns if not re.search(p.get("pattern", ""), dec_text, flags=re.I)]
        sc = len(hits) / len(dec_patterns)
        checks.append({
            "id": "policy_decision_concordance",
            "stage": "synthesis",
            "weight": 0.45,
            "score": round(sc, 4),
            "passed": sc >= 0.75,
            "detail": f"{len(hits)}/{len(dec_patterns)} decision insights present" + (f" (missing: {miss})" if miss else ""),
        })
    else:
        has_rec = bool((ans.get("decisions") or {}).get("primary_recommendation"))
        checks.append({
            "id": "policy_decision_concordance",
            "stage": "synthesis",
            "weight": 0.45,
            "score": 1.0 if has_rec else 0.0,
            "passed": has_rec,
            "detail": "primary recommendation present" if has_rec else "missing primary recommendation",
        })

    # 6b. Numeric consistency between answer.json and report.md
    scalar_vals = []
    _meta_keys = {"price_year", "year", "base_year", "n", "n_draws", "draws", "seed", "version"}
    if isinstance(ans, dict) and isinstance(ans.get("scalar_outputs"), dict):
        for k, v in ans["scalar_outputs"].items():
            if _norm(k) in _meta_keys:
                continue
            if isinstance(v, dict):
                if "point" in v:
                    pt = to_finite_float(v.get("point"))
                    if pt is not None:
                        scalar_vals.append((k, pt))
                else:
                    for sk, sv in v.items():
                        if _norm(sk) in _meta_keys:
                            continue
                        pt = to_finite_float(sv.get("point") if isinstance(sv, dict) else sv)
                        if pt is not None:
                            scalar_vals.append((f"{k}.{sk}", pt))
            else:
                pt = to_finite_float(v)
                if pt is not None:
                    scalar_vals.append((k, pt))
    if scalar_vals and report:
        matched = sum(1 for _, pt in scalar_vals if _number_in_text(pt, report))
        sc = matched / len(scalar_vals)
        checks.append({
            "id": "numeric_consistency",
            "stage": "synthesis",
            "weight": 0.30,
            "score": round(sc, 4),
            "passed": sc >= 0.75,
            "detail": f"{matched}/{len(scalar_vals)} answer.json headline numbers verified in report.md",
        })
    else:
        checks.append({
            "id": "numeric_consistency",
            "stage": "synthesis",
            "weight": 0.30,
            "score": 0.0,
            "passed": False,
            "detail": "no scalar_outputs or missing report.md",
        })

    # 6c. Citation traceability in report.md
    papers = (bib or {}).get("papers") if isinstance(bib, dict) else []
    if papers and report:
        cited = 0
        rep_low = report.lower()
        for p in papers:
            if not isinstance(p, dict):
                continue
            tokens = _extract_paper_citation_tokens(p)
            if any(
                (t.lower() in rep_low)
                if (len(t) >= 5 or "/" in t or t.isdigit())
                else bool(re.search(rf"\b{re.escape(t)}\b", report, flags=re.I))
                for t in tokens
                if t
            ):
                cited += 1
        sc = clamp(cited / min(len(papers), 3))
        checks.append({
            "id": "citation_traceability",
            "stage": "synthesis",
            "weight": 0.25,
            "score": round(sc, 4),
            "passed": cited >= min(len(papers), 2),
            "detail": f"{cited}/{len(papers)} bibliography entries referenced in report.md",
        })
    else:
        checks.append({
            "id": "citation_traceability",
            "stage": "synthesis",
            "weight": 0.25,
            "score": 0.0,
            "passed": False,
            "detail": "missing bibliography.json or report.md",
        })

    score = sum(c["weight"] * c["score"] for c in checks) / max(1e-9, sum(c["weight"] for c in checks))
    return {"stage": "synthesis", "score": round(score, 4), "passed": score >= 0.65, "checks": checks}


# ---- Main Entrypoint --------------------------------------------------------------------


def grade_e2e(
    output_dir: str,
    reference_path: str,
    blinding_path: str | None = None,
    workspace_dir: str = "/app",
    trajectory_paths: list[str] | None = None,
    verify_citations_online: bool = True,
    run_reproduce: bool = True,
    tests_dir: str | None = None,
) -> dict:
    output_dir = os.path.abspath(output_dir)
    workspace_dir = os.path.abspath(workspace_dir)
    ref = _load_json(reference_path)
    if not isinstance(ref, dict):
        raise ValueError(f"Invalid reference_study.json at {reference_path}")
    blinding = _load_yaml_or_json(blinding_path) if blinding_path else None
    tests_dir = tests_dir or os.path.dirname(os.path.abspath(reference_path))

    # Auto-discover Harbor agent trajectory files if not explicitly passed
    traj_list = list(trajectory_paths or [])
    for candidate in ("/logs/agent/trajectory.json", "/logs/verifier/egress_audit.jsonl"):
        if os.path.isfile(candidate) and candidate not in traj_list:
            traj_list.append(candidate)

    # Stage 0: Anti-Leakage Hard Gate
    blind_res = check_blinding(blinding, workspace_dir, output_dir, trajectory_paths=traj_list)

    # Stages 1–6
    stage_results = {
        "framing": grade_framing(output_dir, ref),
        "retrieval": grade_retrieval(workspace_dir, output_dir, ref, verify_citations_online=verify_citations_online),
        "design": grade_design(workspace_dir, output_dir, ref, run_reproduce=run_reproduce, tests_dir=tests_dir),
        "calibration": grade_calibration(output_dir, ref),
        "counterfactuals": grade_counterfactuals(output_dir, ref),
        "synthesis": grade_synthesis(output_dir, ref),
    }

    weights = dict(DEFAULT_STAGE_WEIGHTS)
    weights.update(ref.get("stage_weights") or {})
    total_w = sum(weights[s] for s in STAGE_ORDER)

    all_checks: list[dict] = []
    penalties: list[dict] = []
    stage_scores: dict[str, float] = {}
    stages_passed: dict[str, bool] = {}

    for st in STAGE_ORDER:
        sr = stage_results[st]
        stage_scores[st] = sr["score"]
        stages_passed[st] = sr["passed"]
        all_checks.extend(sr["checks"])
        penalties.extend(sr.get("penalties") or [])

    raw_quality = sum(weights[st] * stage_scores[st] for st in STAGE_ORDER) / max(1e-9, total_w)

    # DAG-gated quality: downstream stages receive full weight only when all ancestors pass
    effective_passed: dict[str, bool] = {}
    for st in STAGE_ORDER:
        anc_ok = all(effective_passed[p] for p in STAGE_PARENTS[st])
        effective_passed[st] = anc_ok and stages_passed[st]

    raw_gated = sum(
        weights[st] * stage_scores[st]
        for st in STAGE_ORDER
        if all(effective_passed[p] for p in STAGE_PARENTS[st])
    ) / max(1e-9, total_w)

    total_pen = sum(float(p["value"]) for p in penalties)
    quality_det = clamp(raw_quality - total_pen)
    quality_gated = clamp(raw_gated - total_pen)

    if blind_res["contaminated"]:
        quality_det = 0.0
        quality_gated = 0.0
        penalties.append({"id": "target_study_contamination", "value": 1.0})

    # Root-cause primary failure stage
    if blind_res["contaminated"]:
        primary_stage = "CONTAMINATION"
    else:
        primary_stage = "NONE"
        for st in STAGE_ORDER:
            if not stages_passed[st]:
                primary_stage = st.upper()
                break

    # Deterministic Hygiene Gate: separates hard engineering/reproducibility invariants from scientific tier
    chk_by_id = {c["id"]: c for c in all_checks}
    hygiene_items = {
        "no_contamination": not blind_res["contaminated"],
        "data_provenance": bool((chk_by_id.get("empirical_data_collected") or {}).get("passed", False)),
        "citations_verified": bool((chk_by_id.get("literature_citations_verified") or {}).get("passed", False)),
        "offline_reproduction": bool((chk_by_id.get("offline_reproduction") or {}).get("passed", False)),
        "model_invariants": bool((chk_by_id.get("model_invariants") or {}).get("passed", False)),
        "numeric_consistency": bool((chk_by_id.get("numeric_consistency") or {}).get("passed", False)),
    }
    hygiene_passed_n = sum(1 for v in hygiene_items.values() if v)
    hygiene_gate = {
        "passed": all(hygiene_items.values()),
        "score": round(hygiene_passed_n / len(hygiene_items), 4),
        "checks": hygiene_items,
    }

    result = {
        "task_id": ref.get("task_id"),
        "benchmark_mode": "e2e_real_world",
        "schema_version": 4,
        "contaminated": blind_res["contaminated"],
        "blinding_audit": blind_res,
        "hygiene_gate": hygiene_gate,
        "quality": round(quality_det, 4),
        "quality_deterministic": round(quality_det, 4),
        "quality_gated": round(quality_gated, 4),
        "quality_before_penalties": round(raw_quality, 4),
        "stage_scores": stage_scores,
        "stages_passed": stages_passed,
        "penalties": penalties,
        "checks": all_checks,
        "primary_failure_stage": primary_stage,
    }

    # Optional Living Multi-Solution 4-Tier Rubric (`tests/living_rubric.yaml`)
    from dmb.rubric_evolution import evaluate_living_rubric, score_to_tier

    living = evaluate_living_rubric(tests_dir, workspace_dir, output_dir, e2e_result=result)
    if living is not None:
        result["living_rubric"] = living
        result["rubric_version"] = living["rubric_version"]
        result["quality_tier"] = living["quality_tier"]
        result["provisional_tier_requires_reasoning_audit"] = living["quality_tier"] == "excellent"
        result["quality_living"] = living["living_quality_score"]
        result["matched_archetype"] = living["matched_archetype"]["matched_id"]
        result["needs_adjudication"] = living["needs_adjudication"]
    else:
        result["rubric_version"] = "base"
        result["quality_tier"] = score_to_tier(quality_gated, contaminated=blind_res["contaminated"])
        result["provisional_tier_requires_reasoning_audit"] = result["quality_tier"] == "excellent"
        result["needs_adjudication"] = False

    return result

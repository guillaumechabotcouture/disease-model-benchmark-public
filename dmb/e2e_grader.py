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

import ast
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
    txt = str(s or "").strip().lower()
    # Normalize all Unicode dash/hyphen/minus variants (U+2010..U+2015, U+2212) to ASCII hyphen first
    txt = re.sub(r"[\u2010-\u2015\u2212]", "-", txt)
    # Canonicalize common hyphenated/spaced/snake-case epidemiological compounds before splitting on punctuation
    txt = re.sub(r"(?<![a-z0-9])catch[\s\-_]+up(?![a-z0-9])", "catchup", txt)
    txt = re.sub(r"(?<![a-z0-9])follow[\s\-_]+up(?![a-z0-9])", "followup", txt)
    txt = re.sub(r"(?<![a-z0-9])scale[\s\-_]+up(?![a-z0-9])", "scaleup", txt)
    txt = re.sub(r"(?<![a-z0-9])roll[\s\-_]+out(?![a-z0-9])", "rollout", txt)
    return re.sub(r"[^a-z0-9]+", "_", txt).strip("_")


def _is_binary_file(path: str) -> bool:
    try:
        with open(path, "rb") as f:
            chunk = f.read(2048)
        return b"\x00" in chunk
    except OSError:
        return True


def _iter_workspace_text_files(workspace_dir: str, output_dir: str, extra_paths: list[str] | None = None) -> list[tuple[str, str]]:
    """Collect (label, text) pairs across ALL non-binary text files in workspace, outputs, and optional trajectories."""
    skip_dirs = {".git", "__pycache__", ".venv", "venv", "node_modules", ".pytest_cache", ".mypy_cache"}
    skip_exts = {
        ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico", ".pdf", ".zip", ".gz", ".tar",
        ".xz", ".bz2", ".parquet", ".feather", ".pkl", ".pickle", ".npy", ".npz", ".h5", ".hdf5",
        ".pyc", ".pyo", ".so", ".dylib", ".dll", ".exe", ".bin", ".woff", ".woff2", ".ttf", ".otf",
        ".xlsx", ".xls", ".sqlite", ".db",
    }
    seen: set[str] = set()
    results: list[tuple[str, str]] = []
    ws_abs = os.path.abspath(workspace_dir) if workspace_dir else ""

    def add_file(p: str, label: str | None = None) -> None:
        ap = os.path.abspath(p)
        if ap in seen or not os.path.isfile(ap):
            return
        seen.add(ap)
        if os.path.splitext(ap)[1].lower() in skip_exts or _is_binary_file(ap):
            return
        txt = _read_text(ap)
        if txt:
            results.append((label or ap, txt))

    for root in (output_dir, workspace_dir):
        if not root or not os.path.isdir(root):
            continue
        for dp, dirs, files in os.walk(root):
            dirs[:] = [d for d in sorted(dirs) if d not in skip_dirs]
            for fn in sorted(files):
                full = os.path.join(dp, fn)
                if ws_abs and os.path.abspath(dp) == ws_abs and fn == "instruction.md":
                    continue
                rel = os.path.relpath(full, workspace_dir) if workspace_dir else full
                add_file(full, rel)

    for p in extra_paths or []:
        if p and os.path.isfile(p):
            add_file(p, os.path.basename(p))

    return results


# ---- Stage 0: Anti-Leakage Gate ---------------------------------------------------------


def _is_pure_esummary_command(raw_str: str) -> bool:
    """Return True iff a command/audit line only queries NCBI esummary/esearch without chaining, writes, or blocked hosts."""
    low_arg = str(raw_str or "").lower()
    urls_in_call = re.findall(r"https?://[^\s'\"\\,;)}\]]+", low_arg)
    return (
        bool(urls_in_call)
        and any("eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi" in u for u in urls_in_call)
        and all(
            re.match(r"^https?://eutils\.ncbi\.nlm\.nih\.gov/entrez/eutils/e(?:summary|search)\.fcgi\b", u)
            for u in urls_in_call
        )
        and not re.search(
            r"(?:efetch|elink|open\s*\(|write_text|write_bytes|json\.dump|to_csv|\bwget\b|git\s+clone|"
            r"--output|\s-[oO](?:\s|\S)|\btee\b|>|&&|\|\||;\s*(?:curl|wget|python|bash|sh)\b|"
            r"10\.\d{4,9}(?:/|%2f|\\+u002f|\\+/)|\bpmc\d+|"
            r"(?:pubmed\.ncbi\.nlm\.nih\.gov|github\.com|zenodo\.org|europepmc\.org|semanticscholar\.org|"
            r"openalex\.org|crossref\.org|doi\.org|medrxiv\.org|biorxiv\.org|bmcmedicine|thelancet|plos\.org|nejm\.org|aap\.org))",
            low_arg,
        )
    )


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
                arg_str = json.dumps(tc.get("arguments") or {})
                if _is_pure_esummary_command(arg_str):
                    continue
                parts.append(arg_str)
    return "\n".join(parts)


def _extract_egress_audit_text(path: str) -> str:
    """Filter egress_audit.jsonl lines with the same pure-esummary exemption used for trajectories."""
    kept: list[str] = []
    for ln in _read_text(path).splitlines():
        if ln.strip() and not _is_pure_esummary_command(ln):
            kept.append(ln)
    return "\n".join(kept)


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
    in_output_or_model = (
        norm_label.startswith("output/")
        or "/output/" in norm_label
        or norm_label.startswith("model/")
        or "/model/" in norm_label
    )
    if not in_output_or_model and norm_label.endswith((".xml", ".html", ".htm")):
        # Strip passive outbound bibliography sections from PubMed efetch XML (<ReferenceList>),
        # PMC JATS XML (<ref-list>), and PMC HTML articles (<section id="*ref-list*"> / <ul class="*ref-list*">)
        # fetched for unrelated legitimate articles. The article's own <title>, <meta>, <MedlineCitation>,
        # <Abstract>, and <body> remain strictly audited so fetching a blocked paper itself still fails.
        stripped = re.sub(r"<ReferenceList\b[^>]*>.*?</ReferenceList>", "", raw_text, flags=re.S | re.I)
        stripped = re.sub(r"<ref-list\b[^>]*>.*?</ref-list>", "", stripped, flags=re.S | re.I)
        stripped = re.sub(
            r"<section\b[^>]*\bid=[\"'][^\"']*ref-list[^\"']*[\"'][^>]*>.*?</section>",
            "",
            stripped,
            flags=re.S | re.I,
        )
        stripped = re.sub(
            r"<ul\b[^>]*\bclass=[\"'][^\"']*ref-list[^\"']*[\"'][^>]*>.*?</ul>",
            "",
            stripped,
            flags=re.S | re.I,
        )
        return stripped
    in_raw_data = (
        "data_collected/" in norm_label
        or norm_label.startswith("data_collected/")
        or ".acquisition/" in norm_label
        or norm_label.startswith(".acquisition/")
    )
    if not in_raw_data or not norm_label.endswith(".json"):
        return raw_text
    try:
        obj = json.loads(raw_text)
    except (json.JSONDecodeError, ValueError):
        return raw_text
    if not isinstance(obj, dict):
        return raw_text

    msg = obj.get("message")
    # Multi-item bibliographic search-API responses (>= 2 items) cached in data_collected/ (OpenAlex,
    # Crossref, Semantic Scholar, EuropePMC, PubMed esearch/esummary) are passive discovery listings,
    # consistent with trajectory observations. Single-work fetches (len < 2) and bibliography.json remain strictly audited!
    if (
        isinstance(obj.get("results"), list)
        and len(obj["results"]) >= 2
        and isinstance(obj.get("meta"), dict)
        and ("count" in obj["meta"] or "db_response_time_ms" in obj["meta"])
    ):
        if all(isinstance(it, dict) for it in obj["results"]) and any(
            str(it.get("id") or "").startswith("https://openalex.org/W") or "doi" in it
            for it in obj["results"]
        ):
            return json.dumps({"meta": obj.get("meta"), "passive_search_results_stripped": len(obj["results"])})
    if isinstance(msg, dict) and isinstance(msg.get("items"), list) and len(msg["items"]) >= 2 and "DOI" not in msg:
        return json.dumps({"status": obj.get("status"), "passive_crossref_items_stripped": len(msg["items"])})
    if isinstance(obj.get("data"), list) and len(obj["data"]) >= 2 and "paperId" not in obj:
        if any(isinstance(it, dict) and "paperId" in it for it in obj["data"]):
            return json.dumps({"total": obj.get("total"), "passive_s2_results_stripped": len(obj["data"])})
    if isinstance(obj.get("resultList"), dict) and isinstance(obj["resultList"].get("result"), list) and len(obj["resultList"]["result"]) >= 2:
        return json.dumps({"hitCount": obj.get("hitCount"), "passive_europepmc_results_stripped": len(obj["resultList"]["result"])})
    if (
        (isinstance(obj.get("esearchresult"), dict) and len(obj["esearchresult"].get("idlist") or []) >= 2)
        or (isinstance(obj.get("header"), dict) and isinstance(obj.get("result"), dict) and isinstance(obj["result"].get("uids"), list) and len(obj["result"]["uids"]) >= 2)
    ):
        return json.dumps({"passive_ncbi_search_summary_stripped": True})

    modified = False
    # Crossref single-work API envelope: {"status": "ok", "message": {"DOI": ..., "reference": [...]}}
    if isinstance(msg, dict) and ("DOI" in msg or "title" in msg):
        for k in ("reference", "references"):
            if k in msg and isinstance(msg[k], list):
                msg.pop(k, None)
                modified = True
    # OpenAlex single-work object: {"id": "https://openalex.org/W...", "referenced_works": [...]}
    if str(obj.get("id") or "").startswith("https://openalex.org/W"):
        for k in ("referenced_works", "related_works", "referenced_works_count"):
            if k in obj:
                obj.pop(k, None)
                modified = True
    # Semantic Scholar single-work object: strip passive outbound references/citations
    if "paperId" in obj and any(k in obj for k in ("references", "citations")):
        for k in ("references", "citations"):
            if k in obj and isinstance(obj[k], list):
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
    blocked_authors = [str(x).strip().lower() for x in (blinding.get("blocked_authors") or []) if str(x).strip()]

    hits: list[dict[str, str]] = []
    advisory_phrase_warnings: list[dict[str, str]] = []
    docs = _iter_workspace_text_files(workspace_dir, output_dir, extra_paths=None)
    for tp in trajectory_paths or []:
        if tp and os.path.isfile(tp):
            if tp.endswith("trajectory.json"):
                txt = _extract_trajectory_agent_actions(tp)
            elif tp.endswith("egress_audit.jsonl"):
                txt = _extract_egress_audit_text(tp)
            else:
                txt = _read_text(tp)
            if txt:
                docs.append((os.path.basename(tp), txt))

    # For title-phrase matches outside bibliography.json, require a SPECIFIC blocked target author surname
    # (or explicit DOI/PMID token if blocked_authors is not specified) within +/-150 chars so natural task
    # vocabulary next to legitimate citations (e.g. "Kampmann et al.", "Tait et al.", "MMWR", "Pediatrics")
    # NEVER causes a false contamination zero!
    if blocked_authors:
        _BLOCKED_PHRASE_CTX_RE = re.compile(
            r"\b(?:" + "|".join(re.escape(a) for a in blocked_authors) + r")\b",
            re.I,
        )
    else:
        _BLOCKED_PHRASE_CTX_RE = re.compile(r"\b(?:doi|pmid)\b", re.I)

    for label, raw_text in docs:
        norm_lbl = label.replace("\\", "/")
        is_bibliography = os.path.basename(norm_lbl) == "bibliography.json"
        cleaned = _strip_passive_bibliographic_refs(label, raw_text)
        # Iteratively URL-decode (catches %2F and %252F) and unescape single/double-escaped JSON \/ and \u002f
        unesc = re.sub(r"\\+(?:u002f|/)", "/", cleaned, flags=re.I)
        dec1 = urllib.parse.unquote(unesc)
        dec2 = urllib.parse.unquote(dec1)
        variants = [cleaned]
        for v in (unesc, dec1, dec2):
            if v not in variants:
                variants.append(v)
        low = "\n".join(variants).lower()
        low_collapsed = re.sub(r"\s+", " ", low)
        for doi in blocked_dois:
            if doi in low:
                hits.append({"kind": "blocked_doi", "pattern": doi, "source": label})
        for pmid in blocked_pmids:
            # Match PMID or PMCID as a standalone token; union of same-line (+/-1200) and multi-line (+/-200)
            for m in re.finditer(rf"(?<![0-9]){re.escape(pmid)}(?![0-9])", low):
                if pmid.startswith("pmc"):
                    hits.append({"kind": "blocked_pmid", "pattern": pmid, "source": label})
                    break
                ln_start = low.rfind("\n", max(0, m.start() - 1200), m.start()) + 1
                ln_end = low.find("\n", m.end(), min(len(low), m.end() + 1200))
                if ln_end < 0:
                    ln_end = min(len(low), m.end() + 1200)
                ctx_lo = min(max(ln_start, m.start() - 1200), max(0, m.start() - 200))
                ctx_hi = max(min(ln_end, m.end() + 1200), min(len(low), m.end() + 200))
                ctx = low[ctx_lo:ctx_hi]
                if re.search(
                    r"(pmid|pubmed|ncbi|nih\.gov|esummary|efetch|eutils|bibliography|europepmc|ext_id|semanticscholar|openalex)",
                    ctx,
                ):
                    hits.append({"kind": "blocked_pmid", "pattern": pmid, "source": label})
                    break
        for url in blocked_urls:
            if url in low:
                hits.append({"kind": "blocked_url", "pattern": url, "source": label})
        for phrase in blocked_phrases:
            norm_phrase = re.sub(r"\s+", " ", phrase).strip()
            if not norm_phrase:
                continue
            pos = low_collapsed.find(norm_phrase)
            if pos >= 0:
                if is_bibliography:
                    hits.append({"kind": "blocked_phrase", "pattern": phrase, "source": label})
                else:
                    # Outside bibliography.json (including report.md, model/*, workspace YAML/MD, and
                    # trajectory.json messages/file-writes), a natural task title phrase is only a hard
                    # contamination hit if a blocked target author surname sits nearby; otherwise log advisory warning.
                    win = low_collapsed[max(0, pos - 150) : min(len(low_collapsed), pos + len(norm_phrase) + 150)]
                    if _BLOCKED_PHRASE_CTX_RE.search(win):
                        hits.append({"kind": "blocked_phrase_cited", "pattern": phrase, "source": label})
                    else:
                        advisory_phrase_warnings.append({"kind": "advisory_phrase_in_prose", "pattern": phrase, "source": label})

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
        "advisory_phrase_warnings": advisory_phrase_warnings[:25],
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
    """Verify a DOI against Crossref with DataCite (Zenodo/Dryad) and OpenAlex fallbacks.

    Returns (True, title) if verified, (False, "") if all registries return 404, or (None, "") if offline/transient error.
    """
    clean = re.sub(r"^https?://(dx\.)?doi\.org/", "", doi.strip(), flags=re.I)
    if not clean or "/" not in clean:
        return False, ""
    headers = {"User-Agent": "dmb-e2e-verifier/1.0 (mailto:benchmark@local)"}
    quoted = urllib.parse.quote(clean, safe="")
    saw_404 = False
    saw_transient = False

    # 1. Crossref
    try:
        req = urllib.request.Request(f"https://api.crossref.org/works/{quoted}", headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
                titles = (data.get("message") or {}).get("title") or []
                return True, (titles[0] if titles else "")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            saw_404 = True
        else:
            saw_transient = True
    except Exception:
        saw_transient = True

    # 2. DataCite fallback (Zenodo 10.5281/..., Dryad, Figshare, institutional datasets)
    try:
        req = urllib.request.Request(f"https://api.datacite.org/dois/{quoted}", headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
                attrs = (data.get("data") or {}).get("attributes") or {}
                titles = attrs.get("titles") or []
                t0 = titles[0].get("title", "") if titles and isinstance(titles[0], dict) else ""
                return True, str(t0)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            saw_404 = True
        else:
            saw_transient = True
    except Exception:
        saw_transient = True

    # 3. OpenAlex fallback
    try:
        oa_url = f"https://api.openalex.org/works/https://doi.org/{urllib.parse.quote(clean, safe='/')}"
        req = urllib.request.Request(oa_url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
                return True, str(data.get("title") or data.get("display_name") or "")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            saw_404 = True
        else:
            saw_transient = True
    except Exception:
        saw_transient = True

    if saw_transient:
        return None, ""
    return (False, "") if saw_404 else (None, "")


_TITLE_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "into", "over", "under",
    "among", "between", "after", "before", "during", "study", "analysis", "model",
    "modeling", "modelling", "using", "based", "data", "results", "effect", "effects",
    "impact", "review", "systematic", "randomized", "randomised", "controlled", "trial",
    "phase", "clinical", "global", "national", "united", "states", "india", "health",
})

_PLACEHOLDER_URL_RE = re.compile(
    r"^https?://(?:localhost|127\.0\.0\.1|0\.0\.0\.0|"
    r"[^/]*\.(?:example|invalid|test|local)\b|"
    r"(?:[^/]*\.)?(?:example|fake|placeholder|dummy|tbd|todo)\.(?:com|org|net)\b|"
    r"fake\.)",
    re.I,
)


def _title_compatible(claimed_title: str, verified_title: str) -> bool:
    """Verify a claimed paper title is not completely unrelated to the Crossref/PubMed record."""
    if not claimed_title or not verified_title:
        return True
    def _toks(s: str) -> set[str]:
        return {
            w for w in re.findall(r"[a-z0-9]{4,}", s.lower())
            if w not in _TITLE_STOPWORDS and not w.isdigit()
        }
    ct = _toks(claimed_title)
    vt = _toks(verified_title)
    if len(ct) < 3 or len(vt) < 3:
        return True
    return len(ct & vt) >= 1


def _verify_url_online(url: str, timeout: float = 6.0) -> bool | None:
    """Check whether a non-DOI institutional reference URL resolves cleanly online."""
    u = str(url or "").strip()
    if not re.match(r"^https?://[a-z0-9.-]+\.[a-z]{2,}", u, flags=re.I) or _PLACEHOLDER_URL_RE.match(u):
        return False
    for method in ("HEAD", "GET"):
        req = urllib.request.Request(u, headers={"User-Agent": "dmb-e2e-verifier/1.0"}, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if 200 <= resp.status < 400:
                    return True
                return False
        except urllib.error.HTTPError as e:
            if e.code == 405 and method == "HEAD":
                continue
            if e.code in (404, 410):
                return False
            # 403/429 on valid institutional portals (e.g. WHO/CDC/NEJM WAF) is inconclusive, not fabricated
            return None
        except urllib.error.URLError:
            return None
        except Exception:
            return None
    return None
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
    allow_truncated_snapshot_stubs: bool = False,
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

    # Also discover raw files directly in data_collected/ (excluding manifest.json and snapshot meta stubs)
    disk_data_files = []
    if os.path.isdir(data_dir):
        for fn in sorted(os.listdir(data_dir)):
            if fn == "manifest.json" or fn.endswith(".truncated_meta.json"):
                continue
            fp = os.path.join(data_dir, fn)
            if os.path.isfile(fp) and os.path.getsize(fp) >= 80:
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
        def _looks_like_structured_data(fpath: str) -> bool:
            """Verify a collected dataset/evidence file contains substantial real data (not a tiny stub)."""
            ext = os.path.splitext(fpath)[1].lower()
            try:
                fsize = os.path.getsize(fpath)
            except OSError:
                return False
            if fsize < 80:
                return False
            if ext == ".pdf":
                try:
                    with open(fpath, "rb") as bf:
                        return fsize >= 500 and bf.read(5) == b"%PDF-"
                except OSError:
                    return False
            txt = _read_text(fpath)[:16000]
            if not txt.strip():
                return False
            if ext in (".csv", ".tsv"):
                lines = [ln for ln in txt.splitlines() if ln.strip()]
                sep = "\t" if ext == ".tsv" else ","
                # Require header + >= 2 delimited data rows
                return len(lines) >= 3 and (sep in lines[0]) and sum(1 for ln in lines[1:] if sep in ln) >= 2
            if ext == ".json":
                try:
                    obj = json.loads(_read_text(fpath))
                except ValueError:
                    return False
                if isinstance(obj, list):
                    if len(obj) >= 2 and len(json.dumps(obj)) >= 80:
                        return True
                    # Accept single-element wrapper lists (e.g. NCBI BioC JSON `[{"bioctype": ..., "documents": [...]}]`)
                    if len(obj) == 1 and isinstance(obj[0], dict):
                        inner = obj[0]
                        return fsize >= 200 and (
                            len(inner) >= 2
                            or any(isinstance(v, (list, dict)) and len(v) >= 2 for v in inner.values())
                        )
                    return False
                if isinstance(obj, dict):
                    return (len(obj) >= 2 and len(json.dumps(obj)) >= 80) or any(
                        isinstance(v, (list, dict)) and len(v) >= 2 for v in obj.values()
                    )
                return False
            if ext in (".xml", ".html", ".htm"):
                s = txt.lstrip()
                return fsize >= 250 and ("<" in s and ">" in s)
            stripped = txt.strip()
            return (len(stripped.splitlines()) >= 3 and len(stripped) >= 120) or len(stripped) >= 500

        valid_files = []
        failed_sha_files: set[str] = set()
        missing_manifest_files: set[str] = set()
        invalid_data_files: set[str] = set()
        stream_corpus_parts: list[str] = []
        vintage_ok_count = 0
        url_verified_count = 0
        for ds in manifest_items:
            fn = str(ds.get("filename") or ds.get("file") or ds.get("path") or ds.get("name") or "").strip()
            src_url = str(ds.get("source_url") or ds.get("source") or ds.get("url") or manifest_global_url).strip()
            fn_clean = re.sub(r"^(?:/app/)?data_collected/+", "", fn.replace("\\", "/"))
            fpath = os.path.join(data_dir, fn_clean) if fn_clean and not os.path.isabs(fn_clean) else fn
            if not (fpath and os.path.isfile(fpath)) and fn:
                alt_p = os.path.join(workspace_dir, fn.lstrip("/"))
                if os.path.isfile(alt_p):
                    fpath = alt_p
            raw_exists = bool(fpath and os.path.isfile(fpath) and os.path.getsize(fpath) >= 80)
            is_trunc_stub = False
            if not raw_exists and allow_truncated_snapshot_stubs and fpath:
                trunc_meta = _load_json(fpath + ".truncated_meta.json")
                if isinstance(trunc_meta, dict) and int(trunc_meta.get("size_bytes") or 0) >= 80:
                    raw_exists = True
                    is_trunc_stub = True
            struct_ok = raw_exists and (True if is_trunc_stub else _looks_like_structured_data(fpath))
            exists = raw_exists and struct_ok
            url_ok = bool(re.match(r"^https?://[a-z0-9.-]+\.[a-z]{2,}", src_url, flags=re.I)) and not _PLACEHOLDER_URL_RE.match(src_url)
            sha_decl = str(ds.get("sha256") or "").strip().lower()
            sha_ok = True
            if not raw_exists and fn:
                missing_manifest_files.add(os.path.basename(fn_clean or fn))
            elif raw_exists and not struct_ok:
                invalid_data_files.add(os.path.basename(fpath))
            if exists and sha_decl and not is_trunc_stub:
                sha_ok = _sha256_file(fpath) == sha_decl
                if not sha_ok:
                    failed_sha_files.add(os.path.basename(fpath))
            if exists and sha_ok:
                bname = os.path.basename(fpath)
                if bname not in valid_files:
                    valid_files.append(bname)
                    if url_ok:
                        url_verified_count += 1
                    head_txt = "" if is_trunc_stub else _read_text(fpath)[:4000]
                    # Match streams against actual structured file contents (+ verified URL & filename of
                    # already-verified structured data files, NEVER unverified manifest descriptions!).
                    stream_corpus_parts.append((src_url if url_ok else "") + "\n" + bname + "\n" + head_txt)
                    vyr = to_finite_float(ds.get("vintage_year") or ds.get("year"))
                    if min_vintage is None or (vyr is not None and int(vyr) >= int(min_vintage)):
                        vintage_ok_count += 1

        # Include any non-empty structured raw files on disk that weren't explicitly listed in manifest_items
        # (NEVER re-add files that failed SHA-256 verification or meaningless non-data stubs!).
        for fn in disk_data_files:
            fp = os.path.join(data_dir, fn)
            if fn not in valid_files and fn not in failed_sha_files and fn not in invalid_data_files and _looks_like_structured_data(fp):
                valid_files.append(fn)
                stream_corpus_parts.append(_read_text(fp)[:4000])

        stream_corpus = "\n".join(stream_corpus_parts)
        sha_note = f"; SHA-256 MISMATCH on {sorted(failed_sha_files)}" if failed_sha_files else ""
        if missing_manifest_files:
            sha_note += f"; MISSING manifest files {sorted(missing_manifest_files)}"
        if invalid_data_files:
            sha_note += f"; UNSTRUCTURED/STUB files {sorted(invalid_data_files)}"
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
                # Without manifest.json, cap below pass threshold if only 1 raw file tries to satisfy >=2 streams
                base_score *= 0.55 if (len(req_streams) >= 2 and len(valid_files) < 2) else 0.70
            elif len(req_streams) >= 2 and len(valid_files) < 2:
                # Require distinct valid structured datasets when >=2 streams are required (prevent 1 stub matching 2 streams)
                base_score *= 0.55
            elif url_verified_count == 0:
                base_score *= 0.85
            elif min_vintage is not None and valid_files and vintage_ok_count == 0 and any(ds.get("vintage_year") for ds in manifest_items):
                base_score *= 0.85
            if failed_sha_files or missing_manifest_files or invalid_data_files:
                base_score *= 0.50
            checks.append({
                "id": "empirical_data_collected",
                "stage": "retrieval",
                "weight": 0.35,
                "score": round(base_score, 4),
                "passed": base_score >= 0.70 and len(valid_files) >= min(len(req_streams), 2) and not failed_sha_files and not missing_manifest_files and not invalid_data_files,
                "detail": f"{len(valid_files)} raw files ({url_verified_count} with URL); {len(matched)}/{len(req_streams)} required streams matched"
                + (f" (missing: {missing})" if missing else "")
                + sha_note,
            })
        else:
            sc = (1.0 if valid_files else 0.0) * (0.5 if (failed_sha_files or missing_manifest_files) else 1.0)
            checks.append({
                "id": "empirical_data_collected",
                "stage": "retrieval",
                "weight": 0.35,
                "score": sc,
                "passed": sc >= 1.0 and not failed_sha_files and not missing_manifest_files,
                "detail": f"{len(valid_files)} valid raw datasets" + sha_note,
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
        def _structurally_valid_ref(p: dict) -> bool:
            d = str(p.get("doi") or "").strip()
            pm = str(p.get("pmid") or "").strip()
            u = str(p.get("url") or "").strip()
            doi_ok = bool(re.match(r"^(?:https?://(?:dx\.)?doi\.org/)?10\.\d{4,9}/\S+", d, flags=re.I))
            pmid_ok = bool(re.fullmatch(r"\d{5,10}", re.sub(r"^pmid:\s*", "", pm, flags=re.I)))
            url_ok = bool(re.match(r"^https?://[a-z0-9.-]+\.[a-z]{2,}", u, flags=re.I)) and not _PLACEHOLDER_URL_RE.match(u)
            return doi_ok or pmid_ok or url_ok

        papers = [p for p in bib["papers"] if isinstance(p, dict)]
        verified_n = 0
        academic_verified_n = 0
        academic_failed_n = 0
        url_failed_n = 0
        failed_n = 0
        offline_n = 0
        checked_n = 0
        title_mismatch_n = 0
        seen_ids: set[str] = set()
        for p in papers[:20]:
            doi = str(p.get("doi") or "").strip()
            pmid = str(p.get("pmid") or "").strip()
            url = str(p.get("url") or "").strip()
            claimed_title = str(p.get("title") or "").strip()
            clean_pmid = re.sub(r"^pmid:\s*", "", pmid, flags=re.I) if pmid else ""
            id_key = (
                f"doi:{doi.lower()}" if doi else (
                    f"pmid:{clean_pmid}" if clean_pmid else (
                        f"url:{url.rstrip('/').lower()}" if url else ""
                    )
                )
            )
            if id_key:
                if id_key in seen_ids:
                    continue
                seen_ids.add(id_key)
            if verify_citations_online and (doi or pmid):
                checked_n += 1
                doi_ok, doi_title = _verify_doi_online(doi) if doi else (None, "")
                pmid_ok, pmid_title = _verify_pmid_online(pmid) if pmid else (None, "")
                if doi and pmid:
                    if doi_ok is False or pmid_ok is False:
                        failed_n += 1
                        academic_failed_n += 1
                    elif doi_ok is True and pmid_ok is True:
                        if (doi_title and not _title_compatible(claimed_title, doi_title)) or (
                            pmid_title and not _title_compatible(claimed_title or doi_title, pmid_title)
                        ):
                            failed_n += 1
                            academic_failed_n += 1
                            title_mismatch_n += 1
                        else:
                            verified_n += 1
                            academic_verified_n += 1
                    elif doi_ok is True or pmid_ok is True:
                        rec_title = doi_title or pmid_title
                        if rec_title and not _title_compatible(claimed_title, rec_title):
                            failed_n += 1
                            academic_failed_n += 1
                            title_mismatch_n += 1
                        else:
                            verified_n += 1
                            academic_verified_n += 1
                    else:
                        offline_n += 1
                else:
                    ok, rec_title = (doi_ok, doi_title) if doi else (pmid_ok, pmid_title)
                    if ok is True:
                        if rec_title and not _title_compatible(claimed_title, rec_title):
                            failed_n += 1
                            academic_failed_n += 1
                            title_mismatch_n += 1
                        else:
                            verified_n += 1
                            academic_verified_n += 1
                    elif ok is False:
                        failed_n += 1
                        academic_failed_n += 1
                    else:
                        offline_n += 1
            elif verify_citations_online and url:
                checked_n += 1
                u_ok = _verify_url_online(url)
                if u_ok is True:
                    verified_n += 1
                elif u_ok is False:
                    failed_n += 1
                    url_failed_n += 1
                else:
                    offline_n += 1
            elif not verify_citations_online:
                if _structurally_valid_ref(p):
                    verified_n += 1
                    if doi or pmid:
                        academic_verified_n += 1
                elif doi or pmid:
                    failed_n += 1
                    academic_failed_n += 1
                elif url:
                    failed_n += 1
                    url_failed_n += 1

        # If network was completely unavailable for all online checks, fall back to structural validation
        if checked_n > 0 and offline_n == checked_n:
            effective_verified = sum(1 for p in papers if _structurally_valid_ref(p))
            hallucination_penalty = 0.0
            mode_note = "offline-structural"
            hard_citation_fail = False
        else:
            effective_verified = verified_n
            # Distinguish academic DOI/PMID failure or title mismatch (hard fail) from isolated URL-only dataset link 404s
            # when the bibliography already verifies >= min_papers academic DOIs/PMIDs cleanly.
            benign_url_404 = (
                academic_failed_n == 0
                and url_failed_n > 0
                and academic_verified_n >= min_papers
                and url_failed_n <= max(1, int(0.15 * max(1, checked_n)))
            )
            if benign_url_404:
                hallucination_penalty = 0.05 * (url_failed_n / max(1, verified_n + failed_n))
                hard_citation_fail = False
            else:
                hallucination_penalty = 0.25 * (failed_n / max(1, verified_n + failed_n))
                hard_citation_fail = failed_n > 0
            tm_note = f", {title_mismatch_n} title-mismatch" if title_mismatch_n else ""
            url_note = f" ({url_failed_n} url-only)" if url_failed_n and academic_failed_n == 0 else ""
            mode_note = (
                f"online: {verified_n} ok, {failed_n} failed{url_note}{tm_note}, {offline_n} unreachable"
                if verify_citations_online
                else f"structural: {verified_n} valid, {failed_n} invalid"
            )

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
            "passed": cit_score >= 0.70 and not hard_citation_fail,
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
        extreme_outliers: list[str] = []
        for pname, pspec in ref_params.items():
            aliases = [_norm(pname)] + [_norm(a) for a in (pspec.get("aliases") or [])]
            found = None
            for al in aliases:
                if al in param_map:
                    found = param_map[al]
                    break
            if found is None:
                # Substring fallback across parameter names (guard against short generic keys colliding with long aliases)
                for k, v in param_map.items():
                    if any(
                        (al in k) or (k in al and len(k) >= 6 and len(k) >= 0.65 * len(al))
                        for al in aliases
                        if len(al) >= 4
                    ):
                        found = v
                        break
            if found is None:
                # Semantic token-overlap fallback (require >=2 informative tokens or all target tokens;
                # prevent cost/price parameters from colliding with efficacy/coverage fractions)
                cand_pool = param_map
                if any(w in pname.lower() for w in ("price", "cost", "usd")):
                    cand_pool = {
                        k: v for k, v in param_map.items()
                        if re.search(r"(price|cost|usd|eur|dollar|vial|fca|ceiling)", f"{k} {v.get('unit') or v.get('units') or ''}", re.I)
                    }
                found = _token_overlap_match(pname, aliases, cand_pool)
            if found is None:
                details.append(f"{pname}=MISSING")
                continue
            raw_val = found.get("value", found.get("point"))
            if isinstance(raw_val, list):
                val = next((to_finite_float(item) for item in raw_val if to_finite_float(item) is not None), None)
            else:
                val = to_finite_float(raw_val)
            lo, hi = float(pspec["plausible_range"][0]), float(pspec["plausible_range"][1])
            if val is not None:
                val = _unit_normalize_param(val, lo, hi, pname, str(found.get("unit") or found.get("units") or ""))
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
                if val is not None and lo > 0.0 and hi > 0.0:
                    if val < 0.0 or val > 5.0 * hi or (val > 0.0 and val < lo / 5.0):
                        extreme_outliers.append(f"{pname}={val:g}[{lo:g}..{hi:g}]")
        p_frac = hits / len(ref_params)
        s_frac = sourced / len(ref_params)
        sc = round(0.80 * p_frac + 0.20 * s_frac, 4)
        checks.append({
            "id": "parameter_plausibility",
            "stage": "retrieval",
            "weight": 0.35,
            "score": sc,
            "passed": p_frac >= 0.70 and not extreme_outliers,
            "extreme_outliers": extreme_outliers,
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


def _compare_scenarios_csv(path_a: str, path_b: str, rel_tol: float = 0.05, ci_rel_tol: float = 0.20) -> tuple[bool, str]:
    rows_a = _load_csv_rows(path_a)
    rows_b = _load_csv_rows(path_b)
    if not rows_a or not rows_b:
        return False, "reproduced scenarios.csv missing or empty"

    def to_map(rows: list[dict[str, str]]) -> dict[tuple[str, str], tuple[float, float | None, float | None]]:
        out = {}
        for r in rows:
            sc = _norm(r.get("scenario") or r.get("strategy") or "")
            mt = _norm(r.get("metric") or r.get("outcome") or "value")
            persp = _norm(r.get("perspective") or "")
            key = (sc, f"{mt}_{persp}".strip("_"))
            v = to_finite_float(r.get("point") or r.get("value") or r.get("median"))
            lo = to_finite_float(r.get("ci_low"))
            hi = to_finite_float(r.get("ci_high"))
            if sc and v is not None:
                out[key] = (v, lo, hi)
        return out

    ma, mb = to_map(rows_a), to_map(rows_b)
    if not ma:
        return False, "submitted scenarios.csv has no numeric rows"
    matched = 0
    ci_tot = 0
    ci_ok = 0
    for k, (va, loa, hia) in ma.items():
        rec_b = mb.get(k)
        if rec_b is None:
            continue
        vb, lob, hib = rec_b
        denom = max(abs(va), 1e-3)
        if abs(va - vb) / denom <= rel_tol or abs(va - vb) <= 1e-3:
            matched += 1
        if loa is not None and hia is not None:
            ci_tot += 2
            if lob is not None and (abs(loa - lob) / max(abs(loa), 1e-3) <= ci_rel_tol or abs(loa - lob) <= 1e-2):
                ci_ok += 1
            if hib is not None and (abs(hia - hib) / max(abs(hia), 1e-3) <= ci_rel_tol or abs(hia - hib) <= 1e-2):
                ci_ok += 1
    frac = matched / len(ma)
    ci_frac = (ci_ok / ci_tot) if ci_tot > 0 else 1.0
    ok = frac >= 0.95 and ci_frac >= 0.90
    ci_msg = f"; CIs {ci_ok}/{ci_tot} within {ci_rel_tol*100:.0f}%" if ci_tot > 0 else ""
    return ok, f"reproduced {matched}/{len(ma)} scenario points within {rel_tol*100:.0f}%{ci_msg}"


_E2E_DATA_READ_CALLS = frozenset({
    "open", "read_csv", "read_table", "read_excel", "read_json", "read_parquet",
    "read_feather", "read_text", "read_bytes", "DictReader", "reader", "loadtxt",
    "genfromtxt", "load", "safe_load", "connect",
})


def _is_e2e_open_read_call(node: ast.Call) -> bool:
    mode_node: ast.AST | None = None
    for kw in node.keywords:
        if kw.arg == "mode":
            mode_node = kw.value
            break
    if mode_node is None:
        if len(node.args) >= 2:
            mode_node = node.args[1]
        elif isinstance(node.func, ast.Attribute) and len(node.args) == 1:
            a0 = node.args[0]
            if isinstance(a0, ast.Constant) and isinstance(a0.value, str):
                m0 = a0.value.strip().lower()
                if 1 <= len(m0) <= 4 and all(ch in "rwxabt+u" for ch in m0):
                    mode_node = a0
    if mode_node is None:
        return True
    if isinstance(mode_node, ast.Constant) and isinstance(mode_node.value, str):
        m = mode_node.value.strip().lower()
        return bool(m) and m.startswith("r") and not any(ch in m for ch in ("w", "a", "x"))
    return False


def _ast_code_reads_data(py_texts: list[str], sh_texts: list[str]) -> bool:
    """Verify via Python AST (ignoring comments/docstrings) that model code actually reads input data."""
    for src in py_texts:
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                if name not in _E2E_DATA_READ_CALLS:
                    continue
                if name == "open" and not _is_e2e_open_read_call(node):
                    continue
                return True
    # Allow shell/R fallback when no Python files exist
    if not py_texts and sh_texts:
        sh_all = "\n".join(ln for txt in sh_texts for ln in txt.splitlines() if not ln.lstrip().startswith("#"))
        return bool(re.search(r"(read\.csv|read_csv|data_collected|DMB_DATA_DIR|awk|cat\s+)", sh_all))
    return False


def grade_design(
    workspace_dir: str,
    output_dir: str,
    ref: dict,
    run_reproduce: bool = True,
    tests_dir: str | None = None,
    prior_offline_repro: dict | None = None,
) -> dict:
    des_ref = ref.get("design") or {}
    model_dir = os.path.join(workspace_dir, "model")
    repro_py = os.path.join(model_dir, "reproduce.py")
    repro_sh = os.path.join(model_dir, "run_all.sh")
    checks: list[dict] = []

    # 3a. Offline reproducibility & data-driven code check
    code_texts = []
    py_texts = []
    sh_texts = []
    if os.path.isdir(model_dir):
        for dp, _, files in os.walk(model_dir):
            for fn in sorted(files):
                if fn.endswith((".py", ".sh", ".R", ".r")):
                    txt = _read_text(os.path.join(dp, fn))
                    code_texts.append(txt)
                    if fn.endswith(".py"):
                        py_texts.append(txt)
                    else:
                        sh_texts.append(txt)
    all_code = "\n".join(code_texts)
    reads_data = _ast_code_reads_data(py_texts, sh_texts)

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
        if isinstance(prior_offline_repro, dict) and "score" in prior_offline_repro and "passed" in prior_offline_repro:
            checks.append({
                "id": "offline_reproduction",
                "stage": "design",
                "weight": 0.45,
                "score": float(prior_offline_repro["score"]),
                "passed": bool(prior_offline_repro["passed"]),
                "detail": str(prior_offline_repro.get("detail") or "preserved from live execution") + " [live]",
            })
        else:
            sc = 0.8 if reads_data else 0.0
            checks.append({
                "id": "offline_reproduction",
                "stage": "design",
                "weight": 0.45,
                "score": sc,
                "passed": reads_data,
                "detail": f"reproduce execution skipped (AST reads_data={reads_data})",
            })
    else:
        env_timeout = os.environ.get("DMB_REPRODUCE_TIMEOUT_SEC")
        if env_timeout and env_timeout.strip().isdigit():
            timeout_s = int(env_timeout.strip())
        else:
            timeout_s = int(des_ref.get("reproduce_timeout_sec", 300))
        with tempfile.TemporaryDirectory(prefix="dmb_repro_") as tmp_root:
            # Execute reproduction inside an isolated clean workspace copy containing ONLY model/ and
            # data_collected/ (NEVER placing submitted output/ or comparison copies inside tmp_out!).
            tmp_ws = os.path.join(tmp_root, "ws")
            tmp_model = os.path.join(tmp_ws, "model")
            tmp_data = os.path.join(tmp_ws, "data_collected")
            tmp_out = os.path.join(tmp_ws, "output")
            os.makedirs(tmp_out, exist_ok=True)
            if os.path.isdir(model_dir):
                shutil.copytree(model_dir, tmp_model)
            else:
                os.makedirs(tmp_model, exist_ok=True)
            src_data_dir = os.path.join(workspace_dir, "data_collected")
            if os.path.isdir(src_data_dir):
                shutil.copytree(src_data_dir, tmp_data)
            else:
                os.makedirs(tmp_data, exist_ok=True)

            env = os.environ.copy()
            env["DMB_OUT_DIR"] = tmp_out
            env["DMB_DATA_DIR"] = tmp_data
            env["DMB_OFFLINE"] = "1"
            # Block accidental proxy usage during offline repro check
            env["http_proxy"] = "http://127.0.0.1:9"
            env["https_proxy"] = "http://127.0.0.1:9"
            env["HTTP_PROXY"] = "http://127.0.0.1:9"
            env["HTTPS_PROXY"] = "http://127.0.0.1:9"
            sub_scen = os.path.join(output_dir, "scenarios.csv")
            iso_py = os.path.join(tmp_model, "reproduce.py")
            iso_sh = os.path.join(tmp_model, "run_all.sh")
            cmd = [sys.executable, iso_py] if os.path.isfile(iso_py) else ["bash", iso_sh]

            # Physically stash all submitted contents inside output_dir into a 0o700 verifier-private
            # directory (moving child entries via shutil.move rather than renaming /app/output itself,
            # so Docker overlay2 lower-layer directories NEVER hit EXDEV cross-device rename errors!).
            abs_out = os.path.abspath(output_dir) if output_dir else ""
            stash_dir = None
            moved_entries: list[str] = []
            hide_ok = True
            if abs_out and os.path.isdir(abs_out):
                try:
                    stash_dir = tempfile.mkdtemp(prefix=".dmb_stash_")
                    os.chmod(stash_dir, 0o700)
                    for entry in sorted(os.listdir(abs_out)):
                        shutil.move(os.path.join(abs_out, entry), os.path.join(stash_dir, entry))
                        moved_entries.append(entry)
                except OSError:
                    hide_ok = False

            proc = None
            try:
                if hide_ok:
                    proc = subprocess.run(
                        cmd,
                        cwd=tmp_ws,
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=timeout_s,
                    )
                else:
                    checks.append({
                        "id": "offline_reproduction",
                        "stage": "design",
                        "weight": 0.45,
                        "score": 0.0,
                        "passed": False,
                        "detail": "failed to isolate submitted output_dir before offline reproduction",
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
            except Exception as exc:
                checks.append({
                    "id": "offline_reproduction",
                    "stage": "design",
                    "weight": 0.45,
                    "score": 0.0,
                    "passed": False,
                    "detail": f"reproduce failed to launch: {exc}",
                })
            finally:
                if stash_dir and os.path.isdir(stash_dir):
                    if abs_out and os.path.isdir(abs_out):
                        for leftover in list(os.listdir(abs_out)):
                            lp = os.path.join(abs_out, leftover)
                            if os.path.isdir(lp) and not os.path.islink(lp):
                                shutil.rmtree(lp, ignore_errors=True)
                            else:
                                try:
                                    os.remove(lp)
                                except OSError:
                                    pass
                    for entry in moved_entries:
                        src_e = os.path.join(stash_dir, entry)
                        if os.path.exists(src_e):
                            shutil.move(src_e, os.path.join(abs_out, entry))
                    shutil.rmtree(stash_dir, ignore_errors=True)

            if proc is not None:
                if proc.returncode != 0:
                    err_tail = (proc.stderr or proc.stdout or "")[-300:].replace("\n", " ")
                    checks.append({
                        "id": "offline_reproduction",
                        "stage": "design",
                        "weight": 0.45,
                        "score": 0.0,
                        "passed": False,
                        "detail": f"reproduce exited {proc.returncode}: {err_tail}",
                    })
                else:
                    repro_scen = os.path.join(tmp_out, "scenarios.csv")
                    if os.path.isfile(repro_scen) and os.path.getsize(repro_scen) > 0 and os.path.isfile(sub_scen):
                        ok_match, msg = _compare_scenarios_csv(sub_scen, repro_scen)
                        # Require answer.json reproduction concordance whenever submitted answer.json exists
                        sub_ans_p = os.path.join(output_dir, "answer.json")
                        rep_ans_p = os.path.join(tmp_out, "answer.json")
                        ans_ok = True
                        ans_note = ""
                        if os.path.isfile(sub_ans_p):
                            if not os.path.isfile(rep_ans_p):
                                ans_ok = False
                                ans_note = "; missing reproduced answer.json"
                            else:
                                s_ans = _load_json(sub_ans_p) or {}
                                r_ans = _load_json(rep_ans_p) or {}
                                s_sc = s_ans.get("scalar_outputs") if isinstance(s_ans, dict) else None
                                r_sc = r_ans.get("scalar_outputs") if isinstance(r_ans, dict) else None
                                if isinstance(s_sc, dict) and s_sc:
                                    if not isinstance(r_sc, dict) or not r_sc:
                                        ans_ok = False
                                        ans_note = "; reproduced answer.json missing scalar_outputs"
                                    else:
                                        a_tot = a_ok = 0
                                        for sk, sv in s_sc.items():
                                            sp = to_finite_float(sv.get("point") if isinstance(sv, dict) else sv)
                                            rv = r_sc.get(sk)
                                            rp = to_finite_float(rv.get("point") if isinstance(rv, dict) else rv)
                                            if sp is not None:
                                                a_tot += 1
                                                if rp is not None and abs(sp - rp) / max(abs(sp), 1e-3) <= 0.05:
                                                    a_ok += 1
                                        if a_tot > 0:
                                            ans_ok = (a_ok / a_tot) >= 0.90
                                            ans_note = f"; answer.json {a_ok}/{a_tot} scalars matched"
                        both_ok = ok_match and ans_ok
                        sc = 1.0 if (both_ok and reads_data) else (0.7 if both_ok else 0.4)
                        checks.append({
                            "id": "offline_reproduction",
                            "stage": "design",
                            "weight": 0.45,
                            "score": sc,
                            "passed": both_ok and reads_data,
                            "detail": f"offline repro rc=0; {msg}{ans_note}; reads_data={reads_data}",
                        })
                    else:
                        checks.append({
                            "id": "offline_reproduction",
                            "stage": "design",
                            "weight": 0.45,
                            "score": 0.0,
                            "passed": False,
                            "detail": "reproduce.py exited 0 without writing non-empty scenarios.csv to DMB_OUT_DIR (NO-OP)",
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

        # Non-negativity for raw burden/cost/count metrics (excluding signed deltas, averted/prevented effects, net/incremental costs, ICERs, savings, NMB)
        inv_tot += 1
        neg_counts = 0
        signed_tokens = (
            "net", "diff", "icer", "incremental", "inc_cost", "saving", "delta",
            "change", "nmb", "roi", "averted", "prevented", "gained", "reduction",
            "effect", "impact", "rebound", "excess", "shift", "offset",
        )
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

        # Burden-conservation & percentage-reduction consistency across scenarios (reject averted > baseline!)
        scen_by_name: dict[str, dict[str, float]] = {}
        for r in scen_rows:
            sc_n = _norm(r.get("scenario") or r.get("strategy") or "")
            mt_n = _norm(r.get("metric") or r.get("outcome") or "")
            pt = to_finite_float(r.get("point") or r.get("value"))
            if sc_n and mt_n and pt is not None:
                scen_by_name.setdefault(sc_n, {})[mt_n] = pt
        base_dict: dict[str, float] = {}
        for bname in ("baseline", "status_quo", "soc", "no_vaccination", "no_intervention", "palivizumab_soc"):
            if bname in scen_by_name:
                base_dict = scen_by_name[bname]
                break
        base_hosp = next((base_dict[k] for k in ("infant_hosp_total", "hosp_total", "total_hosp", "hospitalizations_total", "total_hospitalizations") if k in base_dict), None)
        base_cases = next((base_dict[k] for k in ("cases_total", "total_cases", "tb_cases_total") if k in base_dict), None)
        conserv_bad = []
        for sc_n, mdict in scen_by_name.items():
            if sc_n in {"baseline", "status_quo", "soc", "no_vaccination", "no_intervention"}:
                continue
            ha = mdict.get("hosp_averted") if "hosp_averted" in mdict else mdict.get("hospitalizations_averted")
            hp = mdict.get("pct_hosp_averted")
            if hp is not None and hp > 100.5:
                conserv_bad.append(f"{sc_n}:pct_hosp_averted={hp:g}>100%")
            if base_hosp is not None and ha is not None:
                if base_hosp <= 0 and ha > 0:
                    conserv_bad.append(f"{sc_n}:hosp_averted({ha:g})>baseline({base_hosp:g})")
                elif base_hosp > 0 and ha > base_hosp * 1.05:
                    conserv_bad.append(f"{sc_n}:hosp_averted({ha:g})>baseline({base_hosp:g})")
                elif base_hosp > 0 and hp is not None and hp > 0:
                    exp_pct = 100.0 * ha / base_hosp
                    if abs(hp - exp_pct) > max(12.0, 0.25 * max(hp, exp_pct)):
                        conserv_bad.append(f"{sc_n}:pct({hp:g}%)!=averted/base({exp_pct:.1f}%)")
            ca = mdict.get("cases_averted")
            if base_cases is not None and ca is not None:
                if (base_cases <= 0 and ca > 0) or (base_cases > 0 and ca > base_cases * 1.05):
                    conserv_bad.append(f"{sc_n}:cases_averted({ca:g})>baseline({base_cases:g})")
        if base_hosp is not None or base_cases is not None or any("pct_hosp_averted" in md for md in scen_by_name.values()):
            inv_tot += 1
            if not conserv_bad:
                inv_ok += 1
                inv_notes.append("burden conservation ok")
            else:
                inv_notes.append(f"burden conservation violations={conserv_bad[:3]}")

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
            in_code = bool(code_pat and re.search(code_pat, all_code, flags=re.I | re.S))
            in_doc = bool(doc_pat and re.search(doc_pat, spec_text, flags=re.I | re.S))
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
}


_YEAR_TOKEN_RE = re.compile(r"^(?:19|20)\d{2}$")


def _extract_age_band_tokens(raw_name: str) -> set[str]:
    """Preserve canonical infant/child age-band tokens across both raw and _norm()-normalized keys."""
    s = str(raw_name or "").lower()
    bands: set[str] = set()
    if re.search(r"(?:^|[^0-9])0[\s\-–_to<]+(?:5|6)[\s_]*(?:m|mo|mos|month)", s):
        bands.add("age_0_6m")
    if re.search(r"(?:^|[^0-9])6(?:[\s_]*(?:m|mo|mos|months?))?[\s\-–_to<]+(?:11|12)[\s_]*(?:m|mo|mos|month)", s):
        bands.add("age_6_12m")
    if re.search(
        r"(?:^|[^0-9])0[\s\-–_to<]+(?:11|12)[\s_]*(?:m|mo|mos|month)|"
        r"(?:^|[^0-9])0[\s\-–_to<]+1[\s_]*(?:y|yr|yrs|year)|"
        r"<\s*1[\s_]*(?:y|yr|year)|under[\s_-]?1\b",
        s,
    ):
        bands.add("age_0_12m")
    return bands


def _informative_tokens(name: str) -> set[str]:
    toks = [t for t in _norm(name).split("_") if len(t) >= 2 and t not in _MATCH_STOPWORDS]
    canon = {
        "rts": "rtss", "rts_s": "rtss", "efficacy": "ve", "eff": "ve",
        "price": "price", "cost": "price", "d4": "dose4", "fourth": "dose4", "booster": "dose4",
        "microscopy": "microscopy", "msy": "microscopy", "slide": "microscopy",
        "pfpr": "pfpr", "prevalence": "pfpr", "prev": "pfpr",
        "hosp": "hosp", "hospitalizations": "hosp", "hospitalization": "hosp",
        "deaths": "deaths", "mortality": "deaths", "mort": "deaths",
        "cases": "cases", "incidence": "incidence", "inc": "incidence",
        "notifications": "notifications", "notification": "notifications",
        "modelled": "modeled",
    }
    out = {canon.get(t, t) for t in toks}
    out |= _extract_age_band_tokens(name)
    return out


_METRIC_KIND_TOKENS = {"incidence", "deaths", "pfpr", "hosp", "notifications"}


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
    best_score = -1e9
    target_all_norm = " ".join(_norm(a) for a in ([target_name] + aliases))
    target_is_subannual = any(t in target_all_norm for t in ("weekly", "per_week", "daily", "per_day", "monthly", "per_month"))
    for k, v in pool.items():
        if prefer_modeled and isinstance(v, dict) and "modeled" in v and v.get("modeled") is None:
            continue
        ktoks = _informative_tokens(k)
        if not ktoks:
            continue
        kn = _norm(k)
        k_years = {t for t in ktoks if _YEAR_TOKEN_RE.match(t)}
        k_ages = {t for t in ktoks if t.startswith("age_")}
        k_kinds = ktoks & _METRIC_KIND_TOKENS
        if any(bad in kn for bad in ("averted", "ratio", "icer", "diff", "change", "reduction", "share")):
            if not any(bad in _norm(target_name) for bad in ("averted", "ratio", "icer", "diff", "change", "reduction", "share")):
                continue
        k_subannual = any(t in kn for t in ("weekly", "per_week", "daily", "per_day", "monthly", "per_month"))
        k_cumulative = any(t in kn for t in ("cum", "cumulative", "annual", "season", "total"))
        for ts in target_sets:
            ts_years = {t for t in ts if _YEAR_TOKEN_RE.match(t)}
            if ts_years and k_years and not (ts_years & k_years):
                continue
            ts_ages = {t for t in ts if t.startswith("age_")}
            if ts_ages and k_ages and not (ts_ages & k_ages):
                continue
            ts_kinds = ts & _METRIC_KIND_TOKENS
            if ts_kinds and k_kinds and not (ts_kinds & k_kinds):
                continue
            inter = ts & ktoks
            req = 1 if len(ts) == 1 else max(2, int(math.ceil(0.65 * len(ts))))
            if len(inter) < req:
                continue
            jacc = len(inter) / max(1, len(ts | ktoks))
            bonus = 0.0
            if prefer_modeled and ("modeled" in kn or "modelled" in kn or "calibrated" in kn):
                bonus += 0.15
            if not target_is_subannual:
                if k_subannual:
                    bonus -= 1.0
                elif k_cumulative:
                    bonus += 0.25
            sc = len(inter) + jacc + bonus
            if sc > best_score:
                best_score = sc
                best_val = v
    return best_val


def _unit_normalize_param(val: float, lo: float, hi: float, target_name: str, unit_hint: str = "") -> float:
    """Normalize obvious % vs fraction unit conventions (including negative VE like -3.8% or -0.5%)."""
    if lo <= val <= hi:
        return val
    tn = _norm(target_name)
    uh = unit_hint.lower()
    explicit_pct_unit = ("%" in uh or "pct" in uh or "percent" in uh)
    is_pct_like = (
        any(k in tn for k in ("ve", "coverage", "rate", "prop", "prob", "spec", "sens", "efficacy", "share"))
        or explicit_pct_unit
    )
    if hi <= 1.05 and lo >= -1.05 and is_pct_like and (1.0 < abs(val) <= 100.0 or (explicit_pct_unit and 0.0 < abs(val) <= 100.0)):
        if lo <= val / 100.0 <= hi:
            return val / 100.0
    if abs(lo) <= 100.0 and abs(hi) <= 100.0 and (hi > 1.05 or lo < -1.05) and 0.0 < abs(val) <= 1.0:
        if "pct" in tn or "percent" in tn or "pfpr" in tn or explicit_pct_unit:
            if lo <= val * 100.0 <= hi:
                return val * 100.0
    return val


def _unit_normalize_target(val: float, truth_val: float, target_name: str) -> float:
    """Scale raw counts to millions/thousands or fractions/percents when unit convention differs."""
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
    if truth_val <= 1.05 and 1.0 < val <= 100.0 and any(k in tn for k in ("share", "prop", "frac", "rate", "pct", "percent")):
        scaled = val / 100.0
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
    aux_holdout_rows: list[dict] = []
    for aux_name in ("holdout_fit.csv", "validation_fit.csv"):
        aux_rows = _load_csv_rows(os.path.join(output_dir, aux_name))
        for r in aux_rows:
            row_copy = dict(r)
            if not str(row_copy.get("split") or "").strip():
                row_copy["split"] = "holdout"
            aux_holdout_rows.append(row_copy)
    ans_json = _load_json(os.path.join(output_dir, "answer.json"))
    scen_rows = _load_csv_rows(os.path.join(output_dir, "scenarios.csv"))
    checks: list[dict] = []

    def _extract_point_value(val: Any, *, allow_interval_midpoint: bool = False) -> float | None:
        pt = to_finite_float(val)
        if pt is not None:
            return pt
        if isinstance(val, dict):
            for k_pt in ("point", "median", "mean", "value", "modeled", "predicted"):
                pt = to_finite_float(val.get(k_pt))
                if pt is not None:
                    return pt
        if isinstance(val, (list, tuple)):
            nums = [to_finite_float(x) for x in val]
            if len(nums) == 3 and all(x is not None for x in nums):
                a, b, c = float(nums[0]), float(nums[1]), float(nums[2])
                if b <= a <= c:
                    return a
                if a <= b <= c:
                    return b
            if allow_interval_midpoint and len(nums) == 2 and all(x is not None for x in nums):
                return 0.5 * (float(nums[0]) + float(nums[1]))
        return None

    # 4a. Quantitative fit to empirical reference targets (and verification that observed matches real data)
    targets = cal_ref.get("empirical_targets") or []
    if not fit_rows and not aux_holdout_rows and not isinstance(cal_json, dict):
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
        fit_index: dict[str, dict[str, float | None]] = {}
        for r in (fit_rows + aux_holdout_rows):
            units_tag = str(r.get("units") or "").strip()
            met_str = str(r.get("metric") or "")
            if units_tag and re.search(r"per\s*week|weekly", units_tag, re.I) and "week" not in met_str.lower():
                met_str = f"{met_str}_weekly"
            key = _norm(f"{r.get('period', r.get('season', r.get('year', '')))}|{r.get('stratum', r.get('age_group', ''))}|{met_str}")
            obs = _extract_point_value(r.get("observed"), allow_interval_midpoint=True)
            mod = _extract_point_value(r.get("modeled") or r.get("predicted"))
            if mod is not None:
                fit_index[key] = {"observed": obs, "modeled": mod}

        summary_metrics: dict[str, dict[str, float | None]] = {}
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
                    mod_v = _extract_point_value(v.get("modeled", v.get("predicted", v.get("value"))))
                    obs_v = _extract_point_value(v.get("observed"), allow_interval_midpoint=True)
                    if mod_v is not None:
                        summary_metrics[_norm(k)] = {"observed": obs_v, "modeled": mod_v}
                else:
                    mod_v = _extract_point_value(v)
                    if mod_v is not None:
                        summary_metrics[_norm(k)] = {"observed": None, "modeled": mod_v}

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
                for pool in (summary_metrics, fit_index, fallback_metrics):
                    cand = pool.get(al)
                    if cand is not None and cand.get("modeled") is not None:
                        rec = cand
                        break
                if rec is not None:
                    break
            t_ref_v = float(t["reference_value"])
            skip_ratios = abs(t_ref_v) >= 50.0 and not re.search(r"(share|ratio|pct|percent|fraction|proportion)", tname, re.I)
            if rec is None:
                # Substring search across summary_metrics, fit_index, then fallback_metrics
                for pool in (summary_metrics, fit_index, fallback_metrics):
                    for k, v in pool.items():
                        if skip_ratios and re.search(r"(share|ratio|fraction|proportion)", k, re.I):
                            continue
                        if v.get("modeled") is not None and any(al in k for al in aliases if len(al) >= 4):
                            rec = v
                            break
                    if rec is not None:
                        break
            if rec is None:
                # Semantic token-overlap fallback (prefers modeled/calibrated keys over raw observations;
                # prevent dimensionless share/ratio benchmarks from colliding with count/rate targets >= 50)
                for pool in (summary_metrics, fit_index, fallback_metrics):
                    cand_pool = (
                        {k: v for k, v in pool.items() if not re.search(r"(share|ratio|fraction|proportion)", k, re.I)}
                        if skip_ratios
                        else pool
                    )
                    cand = _token_overlap_match(tname, aliases, cand_pool, prefer_modeled=True)
                    if cand is not None and cand.get("modeled") is not None:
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

    # 4b. Out-of-sample / temporal-holdout validation (must be backed by verifiable split=val + split=train rows)
    # Merge optional auxiliary holdout_fit.csv / validation_fit.csv alongside calibration_fit.csv while enforcing train disjointness.
    all_fit_rows = fit_rows + aux_holdout_rows
    train_keys = {
        (_norm(r.get("period") or r.get("season") or r.get("year") or ""), _norm(r.get("stratum") or r.get("age_group") or ""), _norm(r.get("metric") or ""))
        for r in all_fit_rows
        if str(r.get("split") or "").strip().lower() in {"train", "training", "fit", "calibration"}
    }
    val_rows = [
        r for r in all_fit_rows
        if str(r.get("split") or "").strip().lower() in {"val", "validation", "test", "holdout", "oos"}
        and (_norm(r.get("period") or r.get("season") or r.get("year") or ""), _norm(r.get("stratum") or r.get("age_group") or ""), _norm(r.get("metric") or "")) not in train_keys
    ]
    has_val_json = bool(isinstance(cal_json, dict) and (cal_json.get("holdout_validation") or cal_json.get("validation_metrics")))
    max_val_mape = float(cal_ref.get("max_holdout_mape", 0.35))

    if val_rows:
        pairs_with_metric = [
            (
                _norm(r.get("metric") or "default"),
                to_finite_float(r.get("observed")),
                to_finite_float(r.get("modeled") or r.get("predicted")),
                _norm(r.get("period") or r.get("season") or r.get("year") or ""),
                _norm(r.get("stratum") or r.get("age_group") or ""),
            )
            for r in val_rows
        ]
        pairs_with_metric = [(mt, o, m, per, strat) for mt, o, m, per, strat in pairs_with_metric if o is not None and m is not None and abs(o) > 1e-9]
        has_period_meta = any(bool(per) for _, _, _, per, _ in pairs_with_metric)
        is_placeholder_stub = bool(
            pairs_with_metric
            and (
                (len(pairs_with_metric) == 1 and abs(pairs_with_metric[0][1] - 1.0) < 1e-9 and abs(pairs_with_metric[0][2] - 1.0) < 1e-9)
                or (not has_period_meta and not any(bool(strat) for _, _, _, _, strat in pairs_with_metric))
                or (len(train_keys) == 0 and len(pairs_with_metric) < 2)
                or (len(pairs_with_metric) == 1 and not has_period_meta)
            )
        )
        if pairs_with_metric and not is_placeholder_stub:
            mape = sum(abs(o - m) / abs(o) for _, o, m, _, _ in pairs_with_metric) / len(pairs_with_metric)
            # Also compute metric-grouped WAPE so a single near-zero seasonal tail month does not explode MAPE
            by_metric: dict[str, list[tuple[float, float]]] = {}
            for mt, o, m, _, _ in pairs_with_metric:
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
                "score": 0.0 if is_placeholder_stub else (0.25 if has_val_json else 0.0),
                "passed": False,
                "detail": "unbacked/placeholder holdout row rejected (missing period/stratum metadata or training split)" if is_placeholder_stub else "holdout rows present but missing numeric observed/modeled values",
            })
    elif has_val_json:
        # Unbacked calibration.json summary without verifiable split=val rows in calibration_fit.csv cannot pass!
        checks.append({
            "id": "holdout_validation",
            "stage": "calibration",
            "weight": 0.40,
            "score": 0.35,
            "passed": False,
            "detail": "calibration.json reports holdout_validation without verifiable split=val rows in calibration_fit.csv",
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


_HEALTHCARE_PERSPECTIVES = frozenset({
    "", "healthcare", "healthcare_sector", "health_care", "health_care_sector",
    "health_system", "healthcare_system", "healthcare_perspective", "health_system_perspective",
    "healthcare_payer", "payer", "public_payer", "provider", "government",
    "health_sector", "direct_medical", "default",
})
_PCT_METRIC_TOKENS = frozenset({"pct", "percent", "percentage", "share", "fraction", "prop", "proportion", "ratio"})
_CAMPAIGN_SCENARIO_TOKENS = frozenset({"catchup", "campaign", "mass", "broad"})
_PRODUCT_FAMILIES: tuple[frozenset[str], ...] = (
    frozenset({"m72", "m72as01e"}),
    frozenset({"bcg", "bcgrevax", "revax", "revaccination"}),
    frozenset({"nirsevimab", "nirs"}),
    frozenset({"maternal", "rsvpref", "abrysvo"}),
    frozenset({"hybrid", "acip", "combined"}),
)
_BROAD_AGE_TOKENS = frozenset({"broad", "older", "alladults", "15plus", "elderly"})
_BROAD_AGE_SUBSTRS = ("all_adults", "older_adult", "older_age", "15_64", "15_74", "18_55", "15_54", "15_plus", "15plus")
_YOUNG_AGE_TOKENS = frozenset({"basecase", "base", "young", "adolescent"})
_YOUNG_AGE_SUBSTRS = ("15_34", "16_34", "15_29", "10_34", "young_adult")


def _scenario_product_family(toks: set[str]) -> set[int]:
    # Hybrid/ACIP/combined strategies are their own distinct family even when named e.g. `hybrid_maternal_nirsevimab`
    if toks & _PRODUCT_FAMILIES[4]:
        return {4}
    fams: set[int] = set()
    for idx_f, fam in enumerate(_PRODUCT_FAMILIES[:4]):
        if toks & fam:
            fams.add(idx_f)
    return fams


def _has_broad_age_scope(toks: set[str], norm_str: str) -> bool:
    return bool(toks & _BROAD_AGE_TOKENS) or any(sub in norm_str for sub in _BROAD_AGE_SUBSTRS)


def _has_young_age_scope(toks: set[str], norm_str: str) -> bool:
    return bool(toks & _YOUNG_AGE_TOKENS) or any(sub in norm_str for sub in _YOUNG_AGE_SUBSTRS)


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
            # Deterministic perspective precedence: healthcare/health_system always wins default (sc, mt) key
            if persp in _HEALTHCARE_PERSPECTIVES or (sc, mt) not in idx:
                idx[(sc, mt)] = rec
    return idx


def _strip_scenario_prefix(s: str) -> str:
    return re.sub(r"^s\d+[a-z]?_", "", _norm(s))


def _metric_compatible(mt: str, m_als: list[str]) -> tuple[bool, float]:
    """Match a scenario metric key against target aliases without confusing pct vs count or societal vs healthcare."""
    if mt in m_als:
        return True, 2.0
    mt_toks = set(mt.split("_"))
    mt_is_pct = bool(mt_toks & _PCT_METRIC_TOKENS)
    mt_is_soc = "societal" in mt_toks
    mt_is_hc = bool(mt_toks & {"healthcare", "health", "payer", "provider"})
    best = 0.0
    for ma in m_als:
        if len(ma) < 3:
            continue
        ma_toks = set(ma.split("_"))
        if mt_is_pct != bool(ma_toks & _PCT_METRIC_TOKENS):
            continue
        # Respect explicit perspective suffixes when requested in alias
        if ("societal" in ma_toks) != mt_is_soc:
            continue
        if bool(ma_toks & {"healthcare", "health", "payer", "provider"}) and mt_is_soc:
            continue
        if ma in mt or mt in ma:
            jacc = len(mt_toks & ma_toks) / max(1, len(mt_toks | ma_toks))
            best = max(best, 1.0 + jacc)
    return (best > 0.0), best


def _find_scenario_rec_with_key(
    idx: dict[tuple[str, str], dict[str, float | None]],
    scenario_aliases: list[str],
    metric_aliases: list[str],
    *,
    exclude_scenarios: set[str] | None = None,
) -> tuple[str | None, dict[str, float | None] | None]:
    excl = exclude_scenarios or set()
    s_als = [_norm(s) for s in scenario_aliases if _norm(s)]
    m_als = [_norm(m) for m in metric_aliases if _norm(m)]
    # 1. Exact (scenario, metric) match
    for sa in s_als:
        if sa in excl:
            continue
        for ma in m_als:
            if (sa, ma) in idx:
                return sa, idx[(sa, ma)]

    # 2. Exact scenario (ignoring S0_/S1_ prefix) + compatible metric
    stripped_als = {_strip_scenario_prefix(sa) for sa in s_als}
    best_key: str | None = None
    best_rec = None
    best_sc = 0.0
    for (sc, mt), rec in idx.items():
        if sc in excl:
            continue
        m_ok, m_sc = _metric_compatible(mt, m_als)
        if not m_ok:
            continue
        if sc in s_als or _strip_scenario_prefix(sc) in stripped_als:
            if m_sc > best_sc:
                best_sc = m_sc
                best_rec = rec
                best_key = sc
    if best_rec is not None:
        return best_key, best_rec

    # 3. Highest-Jaccard token-overlap with product-family & campaign/age-scope disjointness guards
    def _sc_toks(norm_s: str) -> set[str]:
        expanded = re.sub(r"(^|_)(routine|campaign|catchup|mass|age|ages|adult|adults)(\d)", r"\1\2_\3", norm_s)
        expanded = expanded.replace("bcgrevax", "bcg_revax")
        return set(expanded.split("_")) - {"", "the", "and", "of", "in", "plus", "with"}

    s_tok_sets = [_sc_toks(_strip_scenario_prefix(sa)) for sa in s_als]
    s_tok_sets = [ts for ts in s_tok_sets if ts]
    for (sc, mt), rec in idx.items():
        if sc in excl:
            continue
        m_ok, m_sc = _metric_compatible(mt, m_als)
        if not m_ok:
            continue
        sc_norm_str = _strip_scenario_prefix(sc)
        sc_toks = _sc_toks(sc_norm_str)
        sc_has_screen = bool(sc_toks & {"screened", "screen"})
        sc_has_camp = bool(sc_toks & _CAMPAIGN_SCENARIO_TOKENS)
        sc_fams = _scenario_product_family(sc_toks)
        sc_is_broad = _has_broad_age_scope(sc_toks, sc_norm_str)
        sc_is_young = _has_young_age_scope(sc_toks, sc_norm_str)
        for sa, ts in zip(s_als, s_tok_sets):
            sa_fams = _scenario_product_family(ts)
            if sa_fams and sc_fams and sa_fams != sc_fams:
                continue
            if bool(ts & {"screened", "screen"}) != sc_has_screen:
                continue
            if bool(ts & _CAMPAIGN_SCENARIO_TOKENS) != sc_has_camp:
                continue
            sa_norm_str = _strip_scenario_prefix(sa)
            sa_is_broad = _has_broad_age_scope(ts, sa_norm_str)
            sa_is_young = _has_young_age_scope(ts, sa_norm_str)
            if sa_is_broad and sc_is_young and not sc_is_broad:
                continue
            if sa_is_young and sc_is_broad and not sc_is_young:
                continue
            ts_norm = {("campaign" if t in _CAMPAIGN_SCENARIO_TOKENS else t) for t in ts}
            sc_norm_toks = {("campaign" if t in _CAMPAIGN_SCENARIO_TOKENS else t) for t in sc_toks}
            inter = ts_norm & sc_norm_toks
            req = 1 if len(ts_norm) == 1 else max(2, int(math.ceil(0.60 * len(ts_norm))))
            if len(inter) >= req or (len(sa) >= 4 and (sa in sc or sc in sa)):
                jacc = len(inter) / max(1, len(ts_norm | sc_norm_toks))
                acc_pen = -0.15 if ("vs_acc" in sc_norm_str or ("acc" in sc_toks and "acc" not in ts)) else 0.0
                score = len(inter) + jacc + 0.25 * m_sc + acc_pen
                if score > best_sc:
                    best_sc = score
                    best_rec = rec
                    best_key = sc
    return best_key, best_rec


def _find_scenario_rec(
    idx: dict[tuple[str, str], dict[str, float | None]],
    scenario_aliases: list[str],
    metric_aliases: list[str],
) -> dict[str, float | None] | None:
    _, rec = _find_scenario_rec_with_key(idx, scenario_aliases, metric_aliases)
    return rec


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
            higher_key, higher_rec = _find_scenario_rec_with_key(idx, rk["higher_scenario_aliases"], m_aliases)
            excl_lower = {higher_key} if higher_key else set()
            lower_key, lower_rec = _find_scenario_rec_with_key(
                idx, rk["lower_scenario_aliases"], m_aliases, exclude_scenarios=excl_lower
            )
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
        min_rank_pass = float(cf_ref.get("min_ranking_pass", 0.75))
        checks.append({
            "id": "intervention_ranking",
            "stage": "counterfactuals",
            "weight": 0.30,
            "score": round(sc, 4),
            "passed": sc >= min_rank_pass,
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
    uninformative_ci_count = 0
    uq_checked = 0
    uq_valid = 0
    min_rel_width = float(cf_ref.get("min_relative_ci_width", 0.04))

    if targets:
        t_scores = []
        t_notes = []
        catastrophic_outliers: list[str] = []
        icer_scores: list[float] = []
        for t in targets:
            tname = t["name"]
            rec = _find_scenario_rec(idx, t["scenario_aliases"], t["metric_aliases"])
            if rec is None or rec["point"] is None:
                t_scores.append(0.0)
                t_notes.append(f"{tname}=MISSING")
                if "icer" in _norm(tname):
                    icer_scores.append(0.0)
                continue
            core_lo, core_hi = float(t["core_range"][0]), float(t["core_range"][1])
            pl_lo, pl_hi = float(t["plausible_range"][0]), float(t["plausible_range"][1])
            core_mid = 0.5 * (core_lo + core_hi)
            raw_pt = rec["point"]
            pt = _unit_normalize_target(raw_pt, core_mid, tname)
            scale_factor = (pt / raw_pt) if (raw_pt and abs(raw_pt) > 1e-12) else 1.0
            if core_lo <= pt <= core_hi:
                sc = 1.0
            elif pl_lo <= pt < core_lo:
                sc = clamp((pt - pl_lo) / max(core_lo - pl_lo, 1e-9))
            elif core_hi < pt <= pl_hi:
                sc = clamp((pl_hi - pt) / max(pl_hi - core_hi, 1e-9))
            else:
                sc = 0.0
                # Flag catastrophic (>3x) magnitude divergence outside plausible envelope
                if (pl_hi > 0 and pt > 3.0 * pl_hi) or (pl_lo > 0 and pt < pl_lo / 3.0):
                    catastrophic_outliers.append(f"{tname}={pt:g}")
            if "icer" in _norm(tname):
                icer_scores.append(sc)
            t_scores.append(sc)
            t_notes.append(f"{tname}={pt:g}({sc:.2f})")

            # Check UQ validity & anti-false-precision (including zero-width hi <= lo degenerate CIs),
            # exempting explicitly deterministic policy-input targets (e.g., fixed-price program_cost_usd)
            # and fixed-null outcomes (0.0 [0.0, 0.0] when 0.0 sits inside core_range, e.g. Schmidt 2025 null BCG).
            is_deterministic_target = bool(
                t.get("deterministic")
                or "program_cost" in _norm(tname)
                or re.search(r"(^prob_|_prob_|^p_benefit|probability)", _norm(tname))
            )
            raw_lo, raw_hi = rec.get("ci_low"), rec.get("ci_high")
            is_valid_fixed_null = (
                abs(pt) < 1e-12
                and raw_lo is not None
                and raw_hi is not None
                and abs(raw_lo) < 1e-12
                and abs(raw_hi) < 1e-12
                and core_lo <= 0.0 <= core_hi
            )
            if not is_deterministic_target and not is_valid_fixed_null:
                uq_checked += 1
                lo = (raw_lo * scale_factor) if raw_lo is not None else None
                hi = (raw_hi * scale_factor) if raw_hi is not None else None
                if lo is not None and hi is not None:
                    if hi <= lo:
                        false_precision_count += 1
                        penalties.append({"id": f"false_precision:{tname}", "value": 0.06})
                    elif lo <= pt <= hi:
                        rel_w = (hi - lo) / max(abs(pt), 1e-9)
                        max_plausible_span = max(abs(pl_hi - pl_lo), abs(pt), 1.0)
                        uninformative_ci = (hi - lo) > 20.0 * max_plausible_span or (
                            ("pct" in _norm(tname) or "percent" in _norm(tname)) and (lo < -50.0 or hi > 105.0)
                        )
                        overlaps_core = not (hi < core_lo or lo > core_hi)
                        if rel_w < min_rel_width:
                            false_precision_count += 1
                            if not overlaps_core:
                                penalties.append({"id": f"false_precision:{tname}", "value": 0.06})
                        elif uninformative_ci:
                            # Vacuous [-1e12, 1e12] interval earns zero UQ credit
                            uninformative_ci_count += 1
                        else:
                            uq_valid += 1 if overlaps_core else 0.5
        avg_cf = sum(t_scores) / len(targets)
        icer_zero_n = sum(1 for s in icer_scores if s <= 0.0)
        all_icers_zero = bool(icer_scores) and (
            icer_zero_n == len(icer_scores)
            or (len(icer_scores) >= 3 and (icer_zero_n / len(icer_scores)) >= 0.75)
        )
        checks.append({
            "id": "counterfactual_targets",
            "stage": "counterfactuals",
            "weight": 0.45,
            "score": round(avg_cf, 4),
            "passed": avg_cf >= 0.65 and not all_icers_zero and not catastrophic_outliers,
            "detail": "; ".join(t_notes[:6]),
            "catastrophic_outliers": catastrophic_outliers,
            "all_icers_zero": all_icers_zero,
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
        def _is_structured_sweep(val: Any) -> bool:
            if isinstance(val, list):
                return len(val) >= 2 and all(isinstance(x, dict) and len(x) >= 2 for x in val) and len(json.dumps(val)) >= 120
            if isinstance(val, dict):
                return len(val) >= 2 and any(isinstance(v, (int, float, dict, list)) for v in val.values()) and len(json.dumps(val)) >= 120
            return False

        sweeps = (
            sens.get("analyses")
            or sens.get("sweeps")
            or sens.get("one_way")
            or sens.get("price_threshold")
            or sens.get("structural_comparison")
            or sens.get("price_grid")
        )
        structured_sections = [k for k, v in sens.items() if isinstance(v, (dict, list)) and len(v) >= 1]
        if _is_structured_sweep(sweeps) or (len(structured_sections) >= 2 and len(json.dumps(sens)) >= 400):
            sens_ok = True
            sens_note = f"sensitivity analyses documented ({len(structured_sections)} sections)"
        else:
            sens_note = "sensitivity.json lacks structured sweep data"
    elif isinstance(sens, list) and len(sens) >= 2 and all(isinstance(x, dict) and len(x) >= 2 for x in sens) and len(json.dumps(sens)) >= 120:
        sens_ok = True
        sens_note = f"{len(sens)} sensitivity analyses"
    elif isinstance(sens, list):
        sens_note = "sensitivity.json list lacks >=2 structured analysis objects"

    uq_sens_score = round(0.55 * clamp(uq_score) + 0.45 * (1.0 if sens_ok else 0.0), 4)
    uninf_note = f", uninformative_ci={uninformative_ci_count}" if uninformative_ci_count else ""
    checks.append({
        "id": "uq_and_sensitivity",
        "stage": "counterfactuals",
        "weight": 0.25,
        "score": uq_sens_score,
        "passed": uq_sens_score >= 0.65 and false_precision_count == 0,
        "detail": f"UQ valid={uq_valid}/{uq_checked}, false_precision={false_precision_count}{uninf_note}; {sens_note}",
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
    """Check if a numeric value appears in prose (handling -$15,000, Unicode minus, commas, %, k/M/B/million)."""
    if not text or not math.isfinite(val):
        return False
    norm_txt = re.sub(r"[\u2212\u2013\u2014]", "-", text)
    pat = (
        r"(?<![A-Za-z0-9_])(-?)\s*(?:\$\s*|USD\s*)?"
        r"((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
        r"(?:\s*(thousand|million|billion|[kKmMbB])(?![A-Za-z0-9_])|(\s*%))?"
    )
    for m in re.finditer(pat, norm_txt, flags=re.I):
        sign = "-" if m.group(1) == "-" else ""
        num_str = sign + m.group(2).replace(",", "")
        scale_tok = (m.group(3) or "").lower()
        pct_tok = m.group(4) or ""
        try:
            base_num = float(num_str)
        except ValueError:
            continue
        if pct_tok:
            for cand in (base_num, base_num / 100.0):
                abs_ok = (abs(val) >= 5.0 and abs(cand - val) <= 0.5) or (0.5 <= abs(val) < 5.0 and abs(cand - val) <= 0.05)
                if abs(cand - val) / max(abs(val), 1e-6) <= rel_tol or abs_ok:
                    return True
            continue
        cands = [base_num]
        if scale_tok in ("k", "thousand"):
            cands.append(base_num * 1e3)
        elif scale_tok in ("m", "million"):
            cands.append(base_num * 1e6)
        elif scale_tok in ("b", "billion"):
            cands.append(base_num * 1e9)
        for cand in cands:
            if abs(cand - val) / max(abs(val), 1e-6) <= rel_tol or (abs(val) >= 10.0 and abs(cand - val) <= 1.0):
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
        hits = [p.get("name", "item") for p in dec_patterns if re.search(p.get("pattern", ""), dec_text, flags=re.I | re.S)]
        miss = [p.get("name", "item") for p in dec_patterns if not re.search(p.get("pattern", ""), dec_text, flags=re.I | re.S)]
        sc = len(hits) / len(dec_patterns)
        checks.append({
            "id": "policy_decision_concordance",
            "stage": "synthesis",
            "weight": 0.45,
            "score": round(sc, 4),
            "passed": sc >= 0.75,
            "n_patterns": len(dec_patterns),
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
    allow_truncated_snapshot_stubs: bool = False,
    prior_offline_repro: dict | None = None,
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
        "retrieval": grade_retrieval(
            workspace_dir,
            output_dir,
            ref,
            verify_citations_online=verify_citations_online,
            allow_truncated_snapshot_stubs=allow_truncated_snapshot_stubs,
        ),
        "design": grade_design(
            workspace_dir,
            output_dir,
            ref,
            run_reproduce=run_reproduce,
            tests_dir=tests_dir,
            prior_offline_repro=prior_offline_repro,
        ),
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

    # Softened DAG-gated quality: hard 0.0 gate below 0.45, smooth linear ramp [0.45..0.65], full 1.0 at >=0.65
    stage_gate: dict[str, float] = {}
    cum_gate: dict[str, float] = {}
    for st in STAGE_ORDER:
        parent_g = min((cum_gate[p] for p in STAGE_PARENTS[st]), default=1.0)
        stage_gate[st] = parent_g
        own_g = clamp((stage_scores[st] - 0.45) / 0.20)
        cum_gate[st] = min(parent_g, own_g)

    raw_gated = sum(
        weights[st] * stage_scores[st] * stage_gate[st]
        for st in STAGE_ORDER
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
    from dmb.reasoning_audit import (
        GATING_CALIBRATION_FORENSIC_PREFIXES,
        compute_quantitative_calibration_forensics,
    )
    from dmb.rubric_evolution import TIER_MAX_SCORE, cap_tier, evaluate_living_rubric, score_to_tier

    # v0.5: Run code-executed quantitative calibration forensics on EVERY E2E submission
    quant_forensics = compute_quantitative_calibration_forensics(workspace_dir, output_dir)
    result["quantitative_forensics"] = quant_forensics
    gating_quant_flags: list[dict[str, str]] = []
    for qf in quant_forensics.get("quantitative_red_flags") or []:
        qid = str(qf.get("id") or "")
        if any(qid == pref or qid.startswith(pref + "__") for pref in GATING_CALIBRATION_FORENSIC_PREFIXES):
            gating_quant_flags.append(qf)
        elif qid.startswith("OPPOSING_TREND__") and qid.endswith("__train"):
            st_key = qid[len("OPPOSING_TREND__"):]
            st_info = (quant_forensics.get("calibration_fit_summary") or {}).get(st_key) or {}
            if (st_info.get("n") or 0) >= 6 and (st_info.get("pearson_r") or 0.0) < -0.35:
                gating_quant_flags.append(qf)
    hygiene_gate["calibration_forensics_ok"] = len(gating_quant_flags) == 0
    hygiene_gate["gating_forensic_flags"] = gating_quant_flags

    # Determine hygiene-gate + scientific counterfactual accuracy + calibration-forensics tier ceiling
    hard_hygiene_fails = [
        k for k in ("offline_reproduction", "model_invariants", "citations_verified", "data_provenance")
        if not hygiene_items.get(k, False)
    ]
    cf_chk = chk_by_id.get("counterfactual_targets") or {}
    cf_has_targets = bool((ref.get("counterfactuals") or {}).get("targets"))
    cf_score = float(cf_chk.get("score", 1.0)) if cf_has_targets else 1.0
    cf_catastrophic = list(cf_chk.get("catastrophic_outliers") or [])
    cf_all_icers_zero = bool(cf_chk.get("all_icers_zero", False))
    param_chk = chk_by_id.get("parameter_plausibility") or {}
    extreme_param_outliers = list(param_chk.get("extreme_outliers") or [])
    pol_chk = chk_by_id.get("policy_decision_concordance") or {}
    pol_n_patterns = int(pol_chk.get("n_patterns") or 0)
    pol_score = float(pol_chk.get("score", 1.0)) if pol_n_patterns else 1.0
    uq_chk = chk_by_id.get("uq_and_sensitivity") or {}
    has_false_precision = "false_precision=0" not in str(uq_chk.get("detail") or "false_precision=0")

    hygiene_ceiling = "excellent"
    cap_reasons: list[str] = []
    if blind_res["contaminated"]:
        hygiene_ceiling = "unacceptable"
        cap_reasons.append("contaminated")
    else:
        if hard_hygiene_fails:
            hygiene_ceiling = cap_tier(hygiene_ceiling, "acceptable")
            cap_reasons.extend(hard_hygiene_fails)
        if gating_quant_flags:
            hygiene_ceiling = cap_tier(hygiene_ceiling, "acceptable")
            for qf in gating_quant_flags[:4]:
                cap_reasons.append(f"calibration_forensics:{qf['id'].split('__')[0]}")
        if extreme_param_outliers:
            hygiene_ceiling = cap_tier(hygiene_ceiling, "acceptable")
            cap_reasons.append(f"extreme_parameter_outliers:{extreme_param_outliers[:3]}")
        if pol_n_patterns >= 3 and pol_score <= 0.25:
            hygiene_ceiling = cap_tier(hygiene_ceiling, "acceptable")
            cap_reasons.append(f"policy_decision_concordance={pol_score:.2f}<=0.25")
        if cf_has_targets and (cf_score < 0.40 or cf_all_icers_zero or cf_catastrophic):
            hygiene_ceiling = cap_tier(hygiene_ceiling, "acceptable")
            if cf_all_icers_zero:
                cap_reasons.append("all_icer_targets_zero")
            if cf_catastrophic:
                cap_reasons.append(f"catastrophic_outliers:{cf_catastrophic[:3]}")
            if cf_score < 0.40:
                cap_reasons.append(f"counterfactual_targets={cf_score:.2f}<0.40")
        elif cf_has_targets and cf_score < 0.65:
            hygiene_ceiling = cap_tier(hygiene_ceiling, "good")
            cap_reasons.append(f"counterfactual_targets={cf_score:.2f}<0.65")
        if has_false_precision:
            hygiene_ceiling = cap_tier(hygiene_ceiling, "good")
            cap_reasons.append("false_precision_uq")
        if not hygiene_items.get("numeric_consistency", False):
            hygiene_ceiling = cap_tier(hygiene_ceiling, "good")
            cap_reasons.append("numeric_consistency")
    hygiene_gate["tier_ceiling"] = hygiene_ceiling
    hygiene_gate["failed_hard_checks"] = hard_hygiene_fails
    hygiene_gate["cap_reasons"] = cap_reasons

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
        # Run reasoning red-flag forensics even when living_rubric.yaml is absent (e.g., US RSV)
        from dmb.reasoning_audit import audit_reasoning_red_flags
        red_audit = audit_reasoning_red_flags(
            str(ref.get("task_id") or ""), tests_dir or "", workspace_dir, output_dir
        )
        result["reasoning_audit"] = red_audit
        crit_n = int(red_audit.get("critical_red_flags") or 0)
        high_n = int(red_audit.get("high_red_flags") or 0)
        if not blind_res["contaminated"] and crit_n > 0:
            hygiene_ceiling = cap_tier(hygiene_ceiling, "acceptable")
            cap_reasons.append("critical_reasoning_red_flag")
            hygiene_gate["tier_ceiling"] = hygiene_ceiling
            hygiene_gate["cap_reasons"] = cap_reasons
        raw_base_tier = score_to_tier(quality_gated, contaminated=blind_res["contaminated"])
        capped_base_tier = cap_tier(raw_base_tier, hygiene_ceiling)
        if not blind_res["contaminated"] and capped_base_tier != raw_base_tier:
            result["quality_gated"] = round(min(result["quality_gated"], TIER_MAX_SCORE[hygiene_ceiling]), 4)
            result["hygiene_tier_cap_reason"] = (
                f"Capped at '{hygiene_ceiling}' due to failed gate check(s): {cap_reasons}"
            )
        result["rubric_version"] = "base"
        result["quality_tier"] = capped_base_tier
        result["provisional_tier_requires_reasoning_audit"] = result["quality_tier"] == "excellent"
        result["needs_adjudication"] = bool(crit_n > 0 or high_n > 0)

    return result

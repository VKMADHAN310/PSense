#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
regex_filter.py
========
Enterprise-grade regex keyword/phrase detector with YAML-driven config.

Key API
-------
- RegexFilter.from_yaml(path)        -> RegexFilter
- RegexFilter.is_match(text: str)    -> bool
- RegexFilter.matches(text: str)     -> list[MatchResult]
- check_with_yaml(yaml_path, text)   -> bool

YAML Schema (flexible)
----------------------
Option A (full objects with flags, ids, and enable switch):
  version: "1.0"
  default_flags: [IGNORECASE]
  patterns:
    - id: PII_EMAIL
      pattern: "\\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}\\b"
      flags: [IGNORECASE]
      description: "Email addresses"
      enabled: true
    - id: SYS_EXEC
      pattern: "\\beval\\b|\\bexec\\b"
      flags: [IGNORECASE]
      description: "Dangerous eval/exec usage"
      enabled: true

Option B (just a list of regex strings):
  patterns:
    - "\\bpassword\\b"
    - "(?i)secret"

Notes
-----
- Flags supported: IGNORECASE, MULTILINE, DOTALL, VERBOSE, ASCII.
- Invalid or disabled patterns are safely skipped (logged).
- Compiled patterns are cached and the YAML can be hot-reloaded via
  `reload_if_changed()` if the file is updated on disk.

"""

from __future__ import annotations

import dataclasses
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import yaml

# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------
_LOG = logging.getLogger(__name__)
if not _LOG.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    _LOG.addHandler(handler)
    _LOG.setLevel(logging.INFO)

# -----------------------------------------------------------------------------
# Datamodel
# -----------------------------------------------------------------------------
_FLAG_MAP: Dict[str, int] = {
    "IGNORECASE": re.IGNORECASE,
    "I": re.IGNORECASE,
    "MULTILINE": re.MULTILINE,
    "M": re.MULTILINE,
    "DOTALL": re.DOTALL,
    "S": re.DOTALL,
    "VERBOSE": re.VERBOSE,
    "X": re.VERBOSE,
    "ASCII": re.ASCII,
    "A": re.ASCII,
    # (Python 3 defaults to Unicode; LOCALE is intentionally excluded.)
}

def _flags_from_names(names: Optional[Sequence[str]]) -> int:
    if not names:
        return 0
    flags = 0
    for n in names:
        key = str(n).strip().upper()
        if key in _FLAG_MAP:
            flags |= _FLAG_MAP[key]
        else:
            _LOG.warning("Unknown regex flag '%s' (ignored).", n)
    return flags

@dataclasses.dataclass(frozen=True)
class PatternSpec:
    id: str
    pattern: str
    flags: int = 0
    description: str = ""
    enabled: bool = True

@dataclasses.dataclass(frozen=True)
class MatchResult:
    pattern_id: str
    description: str
    span: Tuple[int, int]
    snippet: str

# -----------------------------------------------------------------------------
# Loader / Normalizer
# -----------------------------------------------------------------------------
def _normalize_config(raw: dict) -> Tuple[List[PatternSpec], int, str]:
    """
    Convert a permissive YAML shape into a list[PatternSpec], default_flags, version.
    """
    if not isinstance(raw, dict):
        raise ValueError("Top-level YAML must be a mapping/object.")

    version = str(raw.get("version", "") or "")
    default_flags = _flags_from_names(raw.get("default_flags"))

    patterns_field = raw.get("patterns")
    if patterns_field is None:
        raise ValueError("YAML must include 'patterns'.")

    specs: List[PatternSpec] = []

    # Case 1: list of strings
    if isinstance(patterns_field, list) and all(isinstance(x, str) for x in patterns_field):
        for i, pat in enumerate(patterns_field):
            specs.append(PatternSpec(id=f"PATTERN_{i+1}", pattern=pat, flags=default_flags, description=""))
        return specs, default_flags, version

    # Case 2: list of objects
    if isinstance(patterns_field, list):
        for i, obj in enumerate(patterns_field):
            if not isinstance(obj, dict):
                _LOG.warning("Skipping non-object pattern at index %d.", i)
                continue
            pid = str(obj.get("id") or f"PATTERN_{i+1}")
            pat = obj.get("pattern")
            if not isinstance(pat, str) or not pat:
                _LOG.warning("Skipping pattern '%s': missing/invalid 'pattern'.", pid)
                continue
            enabled = bool(obj.get("enabled", True))
            desc = str(obj.get("description") or "")
            flags = default_flags | _flags_from_names(obj.get("flags"))
            specs.append(PatternSpec(id=pid, pattern=pat, flags=flags, description=desc, enabled=enabled))
        return specs, default_flags, version

    raise ValueError("Unsupported 'patterns' format in YAML.")

# -----------------------------------------------------------------------------
# Core filter
# -----------------------------------------------------------------------------
class RegexFilter:
    """
    Compiled regex filter driven by YAML.

    Usage:
        filt = RegexFilter.from_yaml("path/to/config.yaml")
        if filt.is_match("user input"):
            ...
    """

    def __init__(
        self,
        specs: Iterable[PatternSpec],
        *,
        source_path: Optional[Union[str, Path]] = None,
        version: str = "",
        default_flags: int = 0,
    ) -> None:
        self._lock = threading.RLock()
        self._source_path = Path(source_path) if source_path else None
        self._version = version
        self._default_flags = default_flags
        self._mtime: Optional[float] = None

        self._specs: List[PatternSpec] = []
        self._compiled: List[Tuple[PatternSpec, re.Pattern]] = []
        self._compile(specs)

        if self._source_path and self._source_path.exists():
            self._mtime = self._source_path.stat().st_mtime

    # ---- Factory methods ----------------------------------------------------
    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "RegexFilter":
        p = Path(path)
        with p.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        specs, default_flags, version = _normalize_config(raw)
        return cls(specs, source_path=p, version=version, default_flags=default_flags)

    @classmethod
    def from_dict(cls, cfg: Dict) -> "RegexFilter":
        specs, default_flags, version = _normalize_config(cfg)
        return cls(specs, version=version, default_flags=default_flags)

    # ---- Compilation & reload ----------------------------------------------
    def _compile(self, specs: Iterable[PatternSpec]) -> None:
        compiled: List[Tuple[PatternSpec, re.Pattern]] = []
        kept: List[PatternSpec] = []

        for s in specs:
            if not s.enabled:
                _LOG.info("Pattern '%s' is disabled; skipping.", s.id)
                continue
            try:
                pat = re.compile(s.pattern, s.flags)
                compiled.append((s, pat))
                kept.append(s)
            except re.error as ex:
                _LOG.error("Invalid regex '%s' (%s): %s", s.id, s.pattern, ex)

        with self._lock:
            self._specs = kept
            self._compiled = compiled
            _LOG.info("Loaded %d/%d patterns.", len(self._compiled), len(list(specs)))

    def reload_if_changed(self) -> bool:
        """
        If constructed from a file, reload when the mtime changes.
        Returns True if reloaded, False otherwise.
        """
        if not self._source_path:
            return False
        try:
            mtime = self._source_path.stat().st_mtime
        except FileNotFoundError:
            return False

        if self._mtime is None or mtime > self._mtime:
            _LOG.info("Detected change in '%s'; reloading.", self._source_path)
            with self._source_path.open("r", encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}
            specs, default_flags, version = _normalize_config(raw)
            self._default_flags = default_flags
            self._version = version
            self._compile(specs)
            self._mtime = mtime
            return True
        return False

    # ---- Matching -----------------------------------------------------------
    def is_match(self, text: str) -> bool:
        """
        Return True if any configured pattern matches the input string.
        """
        with self._lock:
            for spec, pat in self._compiled:
                if pat.search(text):
                    return True
        return False

    def matches(self, text: str, *, max_results: Optional[int] = None) -> List[MatchResult]:
        """
        Return detailed matches (id, description, span, snippet).
        """
        results: List[MatchResult] = []
        with self._lock:
            for spec, pat in self._compiled:
                m = pat.search(text)
                if m:
                    span = m.span()
                    snippet = text[max(0, span[0]-20): min(len(text), span[1]+20)]
                    results.append(MatchResult(spec.id, spec.description, span, snippet))
                    if max_results and len(results) >= max_results:
                        break
        return results

    # ---- Introspection ------------------------------------------------------
    @property
    def version(self) -> str:
        return self._version

    @property
    def count(self) -> int:
        return len(self._compiled)

    @property
    def patterns(self) -> List[PatternSpec]:
        return list(self._specs)

# -----------------------------------------------------------------------------
# Convenience one-shot helper
# -----------------------------------------------------------------------------
def check_with_yaml(yaml_path: Union[str, Path], text: str) -> bool:
    """
    Convenience function: load YAML & test once (not cached).
    Prefer RegexFilter.from_yaml(...) for hot paths.
    """
    filt = RegexFilter.from_yaml(yaml_path)
    return filt.is_match(text)

# -----------------------------------------------------------------------------
# CLI for quick manual testing
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="YAML-driven regex keyword detector")
    ap.add_argument("--yaml", required=True, help="Path to YAML config")
    ap.add_argument("--text", required=True, help="Input string to test")
    ap.add_argument("--watch", action="store_true", help="Continuously reload on file changes")
    args = ap.parse_args()

    rf = RegexFilter.from_yaml(args.yaml)
    _LOG.info("Loaded %d patterns (version='%s').", rf.count, rf.version or "n/a")

    def run_once():
        hit = rf.is_match(args.text)
        if hit:
            matches = rf.matches(args.text, max_results=3)
            _LOG.info("MATCH: True (examples: %s)", ", ".join(m.pattern_id for m in matches) if matches else "?")
        else:
            _LOG.info("MATCH: False")

    if not args.watch:
        run_once()
    else:
        _LOG.info("Watching '%s' for changes. Press Ctrl+C to stop.", args.yaml)
        try:
            while True:
                rf.reload_if_changed()
                run_once()
                time.sleep(1.0)
        except KeyboardInterrupt:
            pass

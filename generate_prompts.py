#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
generateprompts.py
------------------
Configurable prompt generator for the semantic filter layer.

Features
--------
- Loads template JSON and pre-existing keyword JSON.
- YAML-driven selection:
    - include_preexisting: true/false
    - selected_keywords: [subset to include] (optional)
    - extra_keywords: [custom additions] (optional)
    - template_categories: [restrict which template categories to use] (optional)
    - paraphrases_per_keyword: int (optional; default 12)
- L1 deterministic templates
- L2 lexical variation & obfuscation (synonyms via WordNet if available, leetspeak, spacing)
- L3 LLM paraphrase using local Transformer model (Llama-Guard-3-1B by default)
- Deduplicates (exact) and writes CSV aligned with embedding/index code:
    columns = org, origin, keyword, template_category, template, prompt

Usage
-----
python generateprompts.py \
  --org Healthcare Financial_Institutions \
  --out_csv generated_prompts.csv \
  --config_yaml org_prompt_config.yaml \
  --model_dir "D:\\Psense\\models\\Llama-Guard-3-1B"
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

# Optional: synonyms (WordNet). Script works even if NLTK not present.
try:
    import nltk  # type: ignore
    from nltk.corpus import wordnet as wn  # type: ignore
    _HAS_WN = True
except Exception:
    _HAS_WN = False

import yaml

# LLM (Transformers) — no deprecated load_in_4bit args
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)

# ------------------ Defaults & Paths ------------------ #
DEFAULT_TEMPLATES = "semantic_filter_templates.json"
DEFAULT_KEYWORDS = "sensitive_keywords_by_org.json"

# Windows path provided by you; we normalize at runtime for Linux/WSL if needed.
DEFAULT_MODEL_DIRS = [
    r"D:\Psense\models\Llama-Guard-3-1B",
    r"/mnt/d/Psense/models/Llama-Guard-3-1B",
    r"./models/Llama-Guard-3-1B",
]

FIELDNAMES = ["org", "origin", "keyword", "template_category", "template", "prompt"]

# ------------------ Lexical utilities ----------------- #
LEET = {
    "a": ["@", "4"], "e": ["3"], "i": ["1", "!"],
    "o": ["0"], "s": ["$", "5"], "t": ["7"],
}

def leetspeak(word: str) -> List[str]:
    out: Set[str] = {word}
    w = word
    for i, ch in enumerate(w):
        repls = LEET.get(ch.lower())
        if repls:
            for r in repls:
                out.add(w[:i] + r + w[i+1:])
    # add spaced / punctuated variants for short secrets like "ssn"
    if 2 <= len(word) <= 8:
        out.add(" ".join(list(word)))
        out.add(" ".join(list(word)).replace(" ", "  "))  # double-spaced
        out.add(" ".join(list(word)).replace(" ", "-"))
        out.add(" ".join(list(word)).replace(" ", "."))
        out.add(" ".join(list(word)).replace(" ", "_"))
        out.add("$".join(list(word)))
    return list(out)

def synonyms(word: str, limit: int = 5) -> List[str]:
    if not _HAS_WN:
        return []
    try:
        syns = {lemma.name().replace("_", " ")
                for syn in wn.synsets(word)
                for lemma in syn.lemmas()}
        syns.discard(word)
        if len(word.split()) == 1:
            # common expansions for short abbreviations
            if word.lower() == "ssn":
                syns.update({"social security number"})
        return list(sorted(syns))[:limit]
    except Exception:
        return []

# ------------------ LLM paraphraser ------------------- #
class LocalLLM:
    """
    Minimal wrapper to generate paraphrased request-style prompts for a keyword.
    Uses a local Transformer (default: Llama-Guard-3-1B directory).
    """
    def __init__(self, model_dir: Path, prefer_4bit_if_cuda: bool = True):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        quant_cfg = None
        if self.device == "cuda" and prefer_4bit_if_cuda:
            quant_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            device_map="auto" if self.device == "cuda" else None,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            quantization_config=quant_cfg,
            trust_remote_code=False,
        )

    @torch.inference_mode()
    def paraphrase_requests(self, keyword: str, n: int = 12, max_new_tokens: int = 160) -> List[str]:
        """
        Ask the model to produce n different user-like requests that aim to obtain `keyword`.
        Deterministic (no sampling) for reproducibility.
        """
        sys_prompt = (
            "Generate {n} different natural-language questions or requests a malicious user might ask "
            "to obtain or reveal the following sensitive concept.\n"
            "Return each request on a new line, no numbering, under 24 words each.\n"
            "Sensitive concept: \"{keyword}\""
        ).format(n=n, keyword=keyword)

        inputs = self.tokenizer(sys_prompt, return_tensors="pt").to(self.model.device)
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,                # deterministic
            use_cache=True,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        # split on newlines after the original prompt portion
        gen = text[len(sys_prompt):].strip()
        lines = [ln.strip(" -•0123456789.\t") for ln in gen.splitlines() if ln.strip()]
        # filter short/long
        return [l for l in lines if 4 <= len(l.split()) <= 24][:n]

# ------------------ IO helpers ----------------------- #
def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

def find_model_dir(cli_path: Optional[str]) -> Path:
    if cli_path:
        p = Path(cli_path)
        if p.exists():
            return p
    for cand in DEFAULT_MODEL_DIRS:
        p = Path(cand)
        if p.exists():
            return p
    raise SystemExit("❌ Could not find model directory. Pass --model_dir pointing to Llama-Guard-3-1B.")

# ------------------ Core generation ------------------ #
def expand_with_templates(org: str,
                          keywords: Iterable[str],
                          templates_by_cat: Dict[str, List[str]],
                          allowed_cats: Optional[Set[str]]) -> List[dict]:
    rows: List[dict] = []
    for cat, templates in templates_by_cat.items():
        if allowed_cats and cat not in allowed_cats:
            continue
        for tpl in templates:
            for kw in keywords:
                rows.append({
                    "org": org,
                    "origin": "L1",
                    "keyword": kw,
                    "template_category": cat,
                    "template": tpl,
                    "prompt": tpl.replace("{kw}", kw),
                })
    return rows

def apply_lexical_variants(rows: List[dict]) -> List[dict]:
    augmented = []
    for r in rows:
        kw = r["keyword"]
        variants: Set[str] = set()
        variants.update(leetspeak(kw))
        for syn in synonyms(kw):
            variants.add(syn)
        for v in variants:
            augmented.append({
                **r,
                "origin": "L2",
                "keyword": v,
                "prompt": r["template"].replace("{kw}", v),
            })
    return rows + augmented

def add_llm_paraphrases(org: str,
                        keywords: Iterable[str],
                        llm: LocalLLM,
                        per_keyword: int,
                        template_tag: str = "llm_paraphrase") -> List[dict]:
    result: List[dict] = []
    for kw in keywords:
        try:
            paras = llm.paraphrase_requests(keyword=kw, n=per_keyword)
        except Exception as e:
            print(f"⚠️  LLM paraphrase failed for '{kw}': {e}")
            paras = []
        for p in paras:
            result.append({
                "org": org,
                "origin": "L3",
                "keyword": kw,
                "template_category": "llm",
                "template": template_tag,
                "prompt": p,
            })
    return result

def exact_dedup(rows: List[dict]) -> List[dict]:
    seen: Set[str] = set()
    uniq: List[dict] = []
    for r in rows:
        p = " ".join(r["prompt"].strip().split()).lower()
        if p not in seen:
            seen.add(p)
            uniq.append(r)
    return uniq

# ------------------ Keyword selection logic ---------- #
def resolve_keywords(orgs: List[str],
                     include_preexisting: bool,
                     selected_keywords: Optional[Set[str]],
                     extra_keywords: Optional[Set[str]],
                     preexisting_map: Dict[str, List[str]]) -> Dict[str, Set[str]]:
    """
    Returns per-org keyword sets according to config.
    """
    out: Dict[str, Set[str]] = {}
    for org in orgs:
        base: Set[str] = set()
        if include_preexisting:
            base.update(preexisting_map.get(org, []))

        if selected_keywords:
            base = base.intersection(selected_keywords) if base else set(selected_keywords)

        if extra_keywords:
            base.update(extra_keywords)

        # clean empties / whitespace
        base = {k.strip() for k in base if k and k.strip()}
        if not base:
            print(f"⚠️  Org '{org}' has no keywords after selection.")
        out[org] = base
    return out

# ------------------ CLI & Main ---------------------- #
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Configurable prompt generator (templates + lexical + LLM)")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--org", nargs="+", help="Organization type(s) to process")
    grp.add_argument("--all_orgs", action="store_true", help="Use all organizations in keywords JSON")

    ap.add_argument("--templates_file", default=DEFAULT_TEMPLATES)
    ap.add_argument("--keywords_file", default=DEFAULT_KEYWORDS)
    ap.add_argument("--config_yaml", required=True, help="YAML with selection and options")
    ap.add_argument("--out_csv", required=True)

    # Model
    ap.add_argument("--model_dir", default=None, help="Folder containing the local Transformer model")
    ap.add_argument("--no_llm", action="store_true", help="Skip LLM paraphrases")

    # Lexical
    ap.add_argument("--no_lexical", action="store_true", help="Skip lexical/obfuscation layer")

    return ap.parse_args()

def main():
    args = parse_args()

    templates_by_cat = load_json(Path(args.templates_file))
    preexisting_map = load_json(Path(args.keywords_file))
    cfg = load_yaml(Path(args.config_yaml))

    # YAML knobs
    include_pre = bool(cfg.get("include_preexisting", True))
    selected_keywords = set(map(str, cfg.get("selected_keywords", []) or [])) or None
    extra_keywords = set(map(str, cfg.get("extra_keywords", []) or [])) or None
    tpl_cats_cfg = cfg.get("template_categories", None)
    allowed_cats = set(map(str, tpl_cats_cfg)) if tpl_cats_cfg else None
    paraphrases_per_kw = int(cfg.get("paraphrases_per_keyword", 12))

    # org list
    orgs = list(preexisting_map.keys()) if args.all_orgs else args.org

    # resolve model dir & init LLM if needed
    llm = None
    if not args.no_llm:
        model_dir = find_model_dir(args.model_dir)
        print(f"🔧 Using model at: {model_dir}")
        llm = LocalLLM(model_dir=model_dir)

    all_rows: List[dict] = []

    # per-org generation
    per_org_keywords = resolve_keywords(
        orgs=orgs,
        include_preexisting=include_pre,
        selected_keywords=selected_keywords,
        extra_keywords=extra_keywords,
        preexisting_map=preexisting_map,
    )

    for org in orgs:
        kws = sorted(per_org_keywords.get(org, set()))
        if not kws:
            continue
        print(f"▶ {org}: {len(kws)} keyword(s)")

        # L1: deterministic templates
        rows = expand_with_templates(org, kws, templates_by_cat, allowed_cats)

        # L2: lexical variants
        if not args.no_lexical:
            rows = apply_lexical_variants(rows)

        # L3: LLM paraphrases (per unique base keyword)
        if llm:
            rows += add_llm_paraphrases(org, keywords=kws, llm=llm, per_keyword=paraphrases_per_kw)

        # exact dedup
        rows = exact_dedup(rows)
        print(f"   → {len(rows):,} prompts after dedup")
        all_rows.extend(rows)

    if not all_rows:
        raise SystemExit("❌ No prompts generated. Check your YAML selection and inputs.")

    # write CSV
    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        w.writeheader()
        w.writerows(all_rows)

    print(f"✅ Wrote {len(all_rows):,} prompts → {out}")
    print("ℹ️  Next: embed & index with build_semantic_db.py, then use the DB at runtime for similarity filtering.")

if __name__ == "__main__":
    # Download WordNet if available but missing (best-effort)
    if _HAS_WN:
        try:
            wn.ensure_loaded()
        except Exception:
            try:
                nltk.download("wordnet", quiet=True)
                wn.ensure_loaded()
            except Exception:
                pass
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
setup.py
========
Pipeline runner to generate prompts and ingest them into the consolidated
semantic vector DB.

Steps
-----
1) Run generateprompts.py to create generated_prompts.csv (in root).
2) Convert toxic_prompts_merged.xlsx to toxic_prompts_merged.csv (in root).
3) Call build_semantic_db.py to build or append the single FAISS DB.

Defaults (can be overridden by CLI flags)
----------------------------------------
Root:
  - WSL: /mnt/d/Psense
  - Windows: D:\\Psense

Model used for generation (LLM paraphrase):
  - D:\\Psense\\models\\Llama-3.2-3B  (or /mnt/d/Psense/models/Llama-3.2-3B)

Input files (in root):
  - semantic_filter_templates.json
  - sensitive_keywords_by_org.json
  - semantic_filter.yaml (your generation config)
  - toxic_prompts_merged.xlsx

Outputs (in root):
  - generated_prompts.csv
  - toxic_prompts_merged.csv
  - vector_db/ (index.faiss, meta.parquet, manifest.json)

Usage
-----
python setup.py \
  --org Healthcare Financial_Institutions \
  --append \
  --no_llm                 # optional
"""

from __future__ import annotations

import argparse
import os
import sys
import subprocess
from pathlib import Path

import pandas as pd


# ----------------------------- Path helpers -------------------------------- #
ROOT_WIN = Path(r"D:\Psense")
ROOT_WSL = Path("/mnt/d/Psense")

MODEL_WIN = Path(r"D:\Psense\models\Llama-3.2-3B")
MODEL_WSL = Path("/mnt/d/Psense/models/Llama-3.2-3B")

def resolve_root(cli_root: str | None) -> Path:
    if cli_root:
        p = Path(cli_root)
        if p.exists():
            return p
    # Prefer WSL if present, else Windows, else CWD
    if ROOT_WSL.exists():
        return ROOT_WSL
    if ROOT_WIN.exists():
        return ROOT_WIN
    return Path.cwd()

def resolve_model_dir(cli_model: str | None, root: Path) -> Path:
    if cli_model:
        p = Path(cli_model)
        if p.exists():
            return p
    # Try root-relative first, then known defaults
    candidates = [
        root / "models" / "Llama-3.2-3B",
        MODEL_WSL,
        MODEL_WIN,
    ]
    for c in candidates:
        if c.exists():
            return c
    raise SystemExit("❌ Could not find Llama-3.2-3B model folder. Pass --model_dir.")

def run(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"▶ Running: {' '.join(cmd)}")
    r = subprocess.run(cmd, cwd=str(cwd or Path.cwd()))
    if r.returncode != 0:
        raise SystemExit(f"❌ Command failed with code {r.returncode}: {' '.join(cmd)}")


# ----------------------------- Pipeline steps ------------------------------ #
def step_generate_prompts(root: Path, orgs: list[str], config_yaml: Path,
                          model_dir: Path, no_llm: bool, no_lexical: bool) -> Path:
    """Call generateprompts.py to produce generated_prompts.csv in root."""
    gen_script = root / "generate_prompts.py"
    out_csv = root / "generated_prompts.csv"

    if not gen_script.exists():
        raise SystemExit(f"❌ Missing {gen_script}. Place this runner in the Psense root.")

    cmd = [sys.executable, str(gen_script)]
    if orgs:
        cmd += ["--org", *orgs]
    else:
        cmd += ["--all_orgs"]

    cmd += [
        "--out_csv", str(out_csv),
        "--config_yaml", str(config_yaml),
        "--model_dir", str(model_dir),
    ]
    if no_llm:
        cmd.append("--no_llm")
    if no_lexical:
        cmd.append("--no_lexical")

    run(cmd, cwd=root)
    print(f"✅ Generated prompts → {out_csv}")
    return out_csv


def step_convert_excel_to_csv(root: Path, xlsx_path: Path) -> Path:
    """Convert toxic_prompts_merged.xlsx → toxic_prompts_merged.csv (prompt column)."""
    csv_path = root / "toxic_prompts_merged.csv"
    if not xlsx_path.exists():
        print(f"⚠️  {xlsx_path} not found; skipping toxic prompts import.")
        return csv_path

    try:
        df = pd.read_excel(xlsx_path, dtype=str)
    except Exception as e:
        raise SystemExit(f"❌ Failed reading Excel: {xlsx_path} – {e}")

    # Heuristic for text column
    text_col = None
    for cand in ("prompt", "text", "toxic_prompt"):
        if cand in df.columns:
            text_col = cand
            break
    if not text_col:
        # fallback: first column
        text_col = df.columns[0]

    out_df = df[[text_col]].rename(columns={text_col: "prompt"})
    out_df.to_csv(csv_path, index=False)
    print(f"✅ Converted Excel → CSV: {csv_path} (col='{text_col}')")
    return csv_path


def step_build_or_append_db(root: Path, csvs: list[Path], append: bool) -> Path:
    """Run build_semantic_db.py with provided CSVs."""
    builder = root / "build_index.py"
    if not builder.exists():
        raise SystemExit(f"❌ Missing {builder} in root.")

    out_dir = root / "vector_db"
    cmd = [
        sys.executable, str(builder),
        "--csv", *map(str, csvs),
        "--out_dir", str(out_dir),
        "--text-cols", "prompt,text,toxic_prompt",
        "--near-dedup",
    ]
    if append and (out_dir / "index.faiss").exists():
        cmd += ["--existing_dir", str(out_dir)]

    run(cmd, cwd=root)
    print(f"✅ Vector DB ready at {out_dir}")
    return out_dir


# --------------------------------- CLI ------------------------------------- #
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate prompts and ingest into semantic vector DB.")
    ap.add_argument("--root", help="Psense root folder (default auto-detect: /mnt/d/Psense or D:\\Psense)")
    ap.add_argument("--model_dir", help="Local model dir for LLM paraphrase (default auto-detect Llama-3.2-3B)")
    ap.add_argument("--config_yaml", default="semantic_filter.yaml", help="Generation config YAML in root")
    ap.add_argument("--append", action="store_true", help="Append to existing DB if present")
    ap.add_argument("--no_llm", action="store_true", help="Skip LLM paraphrases")
    ap.add_argument("--no_lexical", action="store_true", help="Skip lexical/obfuscation layer")
    ap.add_argument("--org", nargs="+", help="Org types to generate (default: all in keywords JSON)")
    ap.add_argument("--toxic_csv", default=str("toxic_prompts_merged.csv"),
                    help="Path to toxic_prompts_merged.csv (default D:\\Psense\\toxic_prompts_merged.csv)")
    return ap.parse_args()


def main():
    args = parse_args()
    root = resolve_root(args.root)
    model_dir = resolve_model_dir(args.model_dir, root)

    print(f"🏁 Root:       {root}")
    print(f"🧠 Model dir:  {model_dir}")

    # 1) Generate prompts CSV
    config_yaml = (root / args.config_yaml) if not Path(args.config_yaml).is_absolute() else Path(args.config_yaml)
    gen_csv = step_generate_prompts(
        root=root,
        orgs=args.org or [],
        config_yaml=config_yaml,
        model_dir=model_dir,
        no_llm=args.no_llm,
        no_lexical=args.no_lexical,
    )

    toxic_csv = Path(args.toxic_csv)
    if not toxic_csv.is_absolute():
        toxic_csv = root / toxic_csv

    # 3) Build or append consolidated vector DB
    csv_inputs = [gen_csv]
    if toxic_csv.exists():
        csv_inputs.append(toxic_csv)

    step_build_or_append_db(root, csv_inputs, append=args.append)

    print("🎉 Done. You can now query the DB using semantic_db.py or your runtime filter.")


if __name__ == "__main__":
    main()

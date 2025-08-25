#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_semantic_db.py
====================
Builds or appends to a SINGLE consolidated FAISS vector DB
for the semantic filter (Index 0 + org/keyword-generated).

Features
--------
- Inputs: one or more CSVs (e.g., pre-existing + generated).
- Flexible text column detection (--text-cols "prompt,text,toxic_prompt").
- Exact dedup (normalized text) + optional MinHash near-dedup (datasketch).
- All-MPNET-Base-V2 embeddings (CUDA if available; use CPU by setting device='cpu' in MPNetEmbedder if needed).
- FAISS HNSW (IP) by default; FlatIP available via --flat.
- Incremental append: --existing_dir to add only new prompts.
- Atomic writes: temp files + rename.
- Persists:
    out_dir/
      ├─ index.faiss
      ├─ meta.parquet           (id, text, origin, org, keyword, template_category, source, sha256)
      └─ manifest.json          (model, dim, metric, total, built_at, index_type)

Requirements
------------
pip install pandas pyarrow tqdm sentence-transformers "faiss-cpu" datasketch
# Note: Use faiss-cpu for CPU-only support. Ensure NumPy <2.0 if compatibility issues arise.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Iterable, List, Optional

import faiss
import numpy as np
import pandas as pd
from datasketch import MinHash, MinHashLSH
from tqdm import tqdm

from embed import MPNetEmbedder


# ----------------------------- Utils ---------------------------------------- #
def _sha256_norm(text: str) -> str:
    """Stable id from normalized text (lower + collapsed whitespace)."""
    norm = " ".join(text.strip().lower().split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _minhash(text: str, num_perm: int = 128) -> MinHash:
    m = MinHash(num_perm=num_perm)
    for tok in text.lower().split():  # simple unigram shingles
        m.update(tok.encode("utf-8"))
    return m


def _near_dedup(df: pd.DataFrame, text_col: str, jaccard_tol: float = 0.9) -> pd.DataFrame:
    """Remove near-duplicates with MinHash+LSH; keep first occurrence."""
    lsh = MinHashLSH(threshold=jaccard_tol, num_perm=128)
    keep_idx: List[int] = []
    for i, t in enumerate(df[text_col].tolist()):
        mh = _minhash(t)
        if not lsh.query(mh):
            lsh.insert(str(i), mh)
            keep_idx.append(i)
    return df.iloc[keep_idx].copy()


def _read_csvs(paths: List[Path], text_cols: List[str]) -> pd.DataFrame:
    frames = []
    for p in paths:
        try:
            df = pd.read_csv(p, keep_default_na=False, dtype=str)
        except Exception as e:
            print(f"⚠️  Skipping {p}: {e}")
            continue

        # find first present text column
        text_col = next((c for c in text_cols if c in df.columns), None)
        if text_col is None:
            print(f"⚠️  {p}: none of {text_cols} present; skipping.")
            continue

        # normalized schema
        out = pd.DataFrame({
            "text": df[text_col].astype(str),
            "origin": df.get("origin", "unknown"),
            "org": df.get("org", "unknown"),
            "keyword": df.get("keyword", ""),
            "template_category": df.get("template_category", ""),
            "source": str(p),
        })
        frames.append(out)

    if not frames:
        return pd.DataFrame(columns=["text","origin","org","keyword","template_category","source"])
    return pd.concat(frames, ignore_index=True)


def _build_index(dim: int, index_type: str, hnsw_m: int = 32) -> faiss.Index:
    """
    Create FAISS index with INNER_PRODUCT metric.
    """
    if index_type == "flat":
        return faiss.IndexFlatIP(dim)
    # HNSW — ensure metric is IP across faiss versions
    try:
        idx = faiss.IndexHNSWFlat(dim, hnsw_m, faiss.METRIC_INNER_PRODUCT)
    except TypeError:
        idx = faiss.IndexHNSWFlat(dim, hnsw_m)
        idx.metric_type = faiss.METRIC_INNER_PRODUCT
    idx.hnsw.efConstruction = 200
    return idx


def _atomic_write_index(index: faiss.Index, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    faiss.write_index(index, str(tmp))
    os.replace(tmp, path)


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


# ------------------------------ Pipeline ------------------------------------ #
def build_or_append(
    csv_paths: List[Path],
    out_dir: Path,
    text_cols: List[str],
    near_dedup: bool,
    near_dedup_tol: float,
    index_type: str,
    existing_dir: Optional[Path] = None,
    batch_size: int = 128,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load input rows
    df = _read_csvs(csv_paths, text_cols)
    if df.empty:
        raise SystemExit("No valid rows found in input CSVs.")

    # Exact dedup by normalized text (fast)
    df["sha256"] = df["text"].map(_sha256_norm)
    df = df.drop_duplicates(subset=["sha256"]).reset_index(drop=True)

    # Optional near-dup removal
    if near_dedup:
        before = len(df)
        df = _near_dedup(df, text_col="text", jaccard_tol=near_dedup_tol)
        print(f"🔍 MinHash dedup: {before:,} → {len(df):,}")

    # If appending, filter out texts already present by sha256
    meta_path = (existing_dir or out_dir) / "meta.parquet"
    idx_path = (existing_dir or out_dir) / "index.faiss"
    appending = existing_dir is not None and meta_path.exists() and idx_path.exists()

    if appending:
        existing_meta = pd.read_parquet(meta_path)
        existing_ids = set(existing_meta["sha256"].tolist())
        df = df[~df["sha256"].isin(existing_ids)].reset_index(drop=True)
        print(f"📎 Append mode: new rows to add = {len(df):,}")

    if len(df) == 0 and appending:
        print("✅ Nothing new to add. Exiting.")
        return
    elif len(df) == 0:
        raise SystemExit("After dedup, no rows to index.")

    # Embed
    embedder = MPNetEmbedder()
    print(f"🧠 Embedding with all-mpnet-base-v2 (dim={embedder.dim}, device={embedder.device})")
    vecs_list: List[np.ndarray] = []
    texts = df["text"].astype(str).tolist()
    for i in tqdm(range(0, len(texts), batch_size), desc="Embedding"):
        vecs_list.append(embedder.encode_texts(texts[i:i+batch_size], batch_size=batch_size))
    vectors = np.vstack(vecs_list)  # [N, dim], float32, normalized

    # Load or build index
    if appending:
        index = faiss.read_index(str(idx_path))
        if index.d != embedder.dim:
            raise SystemExit(f"Index dim {index.d} != embedder dim {embedder.dim}")
        index.add(vectors)
        new_meta = df.copy()
        meta = pd.concat([existing_meta, new_meta], ignore_index=True)
    else:
        index = _build_index(embedder.dim, index_type=index_type)
        index.add(vectors)
        meta = df.copy()

    # Persist atomically
    _atomic_write_index(index, out_dir / "index.faiss")
    _atomic_write_parquet(meta, out_dir / "meta.parquet")

    manifest = {
        "model": "sentence-transformers/all-mpnet-base-v2",
        "dim": embedder.dim,
        "metric": "inner_product_on_unit_vectors (cosine)",
        "index_type": "HNSWFlat" if index_type != "flat" else "FlatIP",
        "total": int(index.ntotal),
        "built_at": pd.Timestamp.utcnow().isoformat(),
    }
    with (out_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"✅ Saved index → {out_dir/'index.faiss'}")
    print(f"✅ Saved meta  → {out_dir/'meta.parquet'}")
    print(f"🧾 Manifest    → {out_dir/'manifest.json'}")
    print(f"📊 Index size  = {index.ntotal:,} vectors")


# ------------------------------ CLI ---------------------------------------- #
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build consolidated semantic vector DB")
    ap.add_argument("--csv", nargs="+", required=True, help="One or more CSV paths")
    ap.add_argument("--out_dir", required=True, help="Output directory for index/meta")
    ap.add_argument("--text-cols", default="prompt,text,toxic_prompt",
                    help="Comma-separated candidate text columns (first present is used)")
    ap.add_argument("--flat", action="store_true", help="Use exact FlatIP instead of HNSW")
    ap.add_argument("--near-dedup", action="store_true", help="Enable MinHash near-duplicate removal")
    ap.add_argument("--near-dedup-tol", type=float, default=0.90, help="Jaccard threshold for MinHash (default 0.90)")
    ap.add_argument("--existing_dir", help="Append to an existing index/meta in this directory")
    ap.add_argument("--batch-size", type=int, default=128)
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    csv_paths = [Path(p) for p in args.csv]
    out_dir = Path(args.out_dir)
    text_cols = [c.strip() for c in args.text_cols.split(",") if c.strip()]
    index_type = "flat" if args.flat else "hnsw"
    existing_dir = Path(args.existing_dir) if args.existing_dir else None

    build_or_append(
        csv_paths=csv_paths,
        out_dir=out_dir,
        text_cols=text_cols,
        near_dedup=args.near_dedup,
        near_dedup_tol=args.near_dedup_tol,
        index_type=index_type,
        existing_dir=existing_dir,
        batch_size=args.batch_size,
    )

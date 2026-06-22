"""
Build processed Qilin parquet files without generating embeddings.

This script downloads the raw Qilin splits from HuggingFace and writes:
  - data/train_merged_text.parquet
  - data/test_merged_text.parquet
  - data/dqa_merged_text.parquet

It never calls a sentence-transformer and never writes embeddings_map.pkl.
"""

from __future__ import annotations

import argparse

import polars as pl
from datasets import load_dataset

from config import CONFIG, data_path, ensure_output_dirs
from data_merge import flatten_and_merge


def load_subset(name: str) -> pl.DataFrame:
    dataset = CONFIG["qilin"]["huggingface_dataset"]
    raw = load_dataset(dataset, name, split="train")
    return pl.from_arrow(raw.data.table)


def write_if_needed(df: pl.DataFrame, output_path, overwrite: bool) -> None:
    if output_path.exists() and not overwrite:
        print(f"Keeping existing {output_path}")
        return
    df.write_parquet(output_path)
    print(f"Wrote {output_path}: {df.height} impressions")


def build_processed_data(overwrite: bool = False) -> None:
    ensure_output_dirs()
    print("Loading Qilin search_train, search_test, dqa, and notes...")
    df_train = load_subset("search_train")
    df_test = load_subset("search_test")
    df_dqa = load_subset("dqa")
    df_notes = load_subset("notes")

    df_dqa_valid = df_dqa.filter(pl.col("dqa_output") != "-1")

    print("Flattening and merging text fields...")
    train_imp = flatten_and_merge(df_train, df_notes, is_dqa=False)
    test_imp = flatten_and_merge(df_test, df_notes, is_dqa=False)
    dqa_imp = flatten_and_merge(df_dqa_valid, df_notes, is_dqa=True)

    train_imp = train_imp.filter(pl.col("position") > 0)
    test_imp = test_imp.filter(pl.col("position") > 0)
    dqa_imp = dqa_imp.filter(pl.col("position") > 0)

    write_if_needed(train_imp, data_path("train_merged_text.parquet"), overwrite)
    write_if_needed(test_imp, data_path("test_merged_text.parquet"), overwrite)
    write_if_needed(dqa_imp, data_path("dqa_merged_text.parquet"), overwrite)
    print("Processed data build complete. Embeddings were not generated.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing processed parquet files.",
    )
    args = parser.parse_args()
    build_processed_data(overwrite=args.overwrite)


if __name__ == "__main__":
    main()

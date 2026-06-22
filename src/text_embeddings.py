import argparse
import os
import pickle

from config import CONFIG, data_path, embedding_map_path


ALLOW_ENV_VAR = CONFIG["embedding_generation"]["allow_env_var"]


def assert_embedding_generation_allowed(allow_regeneration: bool) -> None:
    if allow_regeneration or os.environ.get(ALLOW_ENV_VAR) == "1":
        return

    raise SystemExit(
        "Embedding generation is disabled for examiner reproduction. "
        f"Use the supplied precomputed artifact at {embedding_map_path()} instead. "
        f"To intentionally regenerate embeddings outside the reproduction path, set "
        f"{ALLOW_ENV_VAR}=1 or pass --allow-regeneration."
    )


def generate_embeddings(allow_regeneration: bool = False):
    assert_embedding_generation_allowed(allow_regeneration)

    import polars as pl
    import torch
    from sentence_transformers import SentenceTransformer

    # 1. Setup Device (Optimized for Apple M4)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")

    # 2. Load the data
    df_train = pl.read_parquet(data_path("train_merged_text.parquet"))
    df_dqa = pl.read_parquet(data_path("dqa_merged_text.parquet"))

    # 3. Prepare Unique Text Sets (Efficiency Hack)
    # Combine title and content for the Item Embedding
    print("Preparing unique text sets...")
    
    # Extract unique Queries
    unique_queries = pl.concat([
        df_train.select("query"),
        df_dqa.select("query")
    ]).unique().to_series().to_list()

    # Extract unique DQA Outputs
    unique_dqa = df_dqa.select("dqa_output").unique().to_series().to_list()

    # Extract unique Note Content (Concatenating title and content)
    unique_notes = pl.concat([
        df_train.select(["note_idx", "note_title", "note_content"]),
        df_dqa.select(["note_idx", "note_title", "note_content"])
    ]).unique(subset=["note_idx"])
    
    # Create the combined string for the Item Tower
    note_texts = (unique_notes["note_title"] + " " + unique_notes["note_content"]).to_list()
    note_indices = unique_notes["note_idx"].to_list()

    # 4. Load the Sentence-Transformer
    model = SentenceTransformer(CONFIG["embedding_generation"]["model_name"], device=device)

    # 5. Generate Embeddings
    print(f"Vectorizing {len(unique_queries)} unique queries...")
    query_embeddings = model.encode(unique_queries, batch_size=128, show_progress_bar=True, convert_to_numpy=True)
    query_map = dict(zip(unique_queries, query_embeddings))

    print(f"Vectorizing {len(unique_dqa)} unique DQA responses...")
    dqa_embeddings = model.encode(unique_dqa, batch_size=128, show_progress_bar=True, convert_to_numpy=True)
    dqa_map = dict(zip(unique_dqa, dqa_embeddings))

    print(f"Vectorizing {len(note_texts)} unique items...")
    item_embeddings = model.encode(note_texts, batch_size=128, show_progress_bar=True, convert_to_numpy=True)
    item_map = dict(zip(note_indices, item_embeddings))

    # 6. Save to Disk
    print("Saving embedding maps to disk...")
    with open(embedding_map_path(), "wb") as f:
        pickle.dump({
            "query": query_map,
            "dqa": dqa_map,
            "item": item_map
        }, f)

    print(f"Phase 2 Complete. Embeddings stored in {embedding_map_path()}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--allow-regeneration",
        action="store_true",
        help="Explicitly permit expensive embedding regeneration.",
    )
    args = parser.parse_args()
    generate_embeddings(allow_regeneration=args.allow_regeneration)

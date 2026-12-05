import os
import sys

# macOS wheels bundle conflicting OpenMP runtimes. Configure before native imports.
if sys.platform == "darwin":
    os.environ["OMP_NUM_THREADS"] = "1"

# PyTorch must load its OpenMP runtime before FAISS.
import torch

import joblib
import pandas as pd
import numpy as np
import faiss
from pathlib import Path
from sentence_transformers import SentenceTransformer

if sys.platform == "darwin":
    torch.set_num_threads(1)
    faiss.omp_set_num_threads(1)


def _resolve_device(device: str) -> str:
    if device and device.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return device


def _apply_prompt_prefix(corpus: list[str], model_name: str, prompt_prefix: str | None) -> list[str]:
    if prompt_prefix is None and "nomic" in model_name.lower():
        prompt_prefix = "search_document: "

    if not prompt_prefix:
        return corpus

    return [
        text if text.startswith(prompt_prefix) else f"{prompt_prefix}{text}"
        for text in corpus
    ]


def create_embedding(
    corpus,
    model_name: str,
    batch_size: int,
    device: str,
    max_seq_length: int = 256,
    prompt_prefix: str | None = None,
):
    resolved_device = _resolve_device(device)
    prepared_corpus = _apply_prompt_prefix(list(corpus), model_name, prompt_prefix)

    model_kwargs = {}
    if resolved_device.startswith("cuda"):
        model_kwargs["torch_dtype"] = (
            torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        )

    embedder = SentenceTransformer(
        model_name,
        device=resolved_device,
        trust_remote_code=True,
        model_kwargs=model_kwargs or None,
    )
    embedder.max_seq_length = max_seq_length
    with torch.inference_mode():
        corpus_embeddings = embedder.encode(
            prepared_corpus,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
            convert_to_numpy=True,
            convert_to_tensor=False,
        )

    corpus_embeddings = np.ascontiguousarray(
        corpus_embeddings,
        dtype=np.float32
    )
    faiss.normalize_L2(corpus_embeddings)

    del embedder
    if resolved_device.startswith("cuda"):
        torch.cuda.empty_cache()

    return corpus_embeddings


def create_index(df: pd.DataFrame, corpus_embeddings: np.ndarray, index_path = None, csv_path = None):

    if len(df) != corpus_embeddings.shape[0]:
        raise ValueError("Number of rows in df and corpus_embeddings must match.")

    if corpus_embeddings.ndim != 2:
        raise ValueError("corpus_embeddings must be a 2D numpy array.")

    index = faiss.IndexFlatIP(corpus_embeddings.shape[1])
    index.add(corpus_embeddings)

    if index.ntotal != len(df):
        raise ValueError("Number of rows in df and index must match.")

    df["embedding_id"] = np.arange(len(df))
    if index_path is not None:
        faiss.write_index(index,
                      str(index_path))
    if csv_path is not None:
        df.to_csv(str(csv_path),
                    index=False)

    return index, df

def search_index(index, model_name, batch_size, query: str, k=100, device: str = "cuda"):
    k = min(k, index.ntotal)
    query_prefix = "search_query: " if "nomic" in model_name.lower() else ""
    query_embedding = create_embedding(
        [query],
        model_name=model_name,
        batch_size=batch_size,
        device=device,
        prompt_prefix=query_prefix,
    )
    scores, indices = index.search(query_embedding, k)
    return scores[0], indices[0]

def load_index(path_to_faiss_index: Path):
    index = faiss.read_index(str(path_to_faiss_index))
    return index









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


def create_embedding(corpus, model_name: str, batch_size: int, device: str, max_seq_length: int = 256):

    embedder = SentenceTransformer(model_name, device=device)
    embedder.max_seq_length = max_seq_length
    corpus_embeddings = embedder.encode_document(corpus,
                                                 batch_size=batch_size,
                                                 normalize_embeddings=True,
                                                 show_progress_bar=True,
                                                 convert_to_numpy=True,
                                                 convert_to_tensor=False)

    corpus_embeddings = np.ascontiguousarray(
        corpus_embeddings,
        dtype=np.float32
    )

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

def search_index(index, model_name, batch_size,  query: str, k=100):
    k = min(k, index.ntotal)
    query = f"search_query: {query}"
    query_embedding = create_embedding([query], model_name=model_name, batch_size=batch_size, device="cuda")
    scores, indices = index.search(query_embedding, k)
    return scores[0], indices[0]

def load_index(path_to_faiss_index: Path):
    index = faiss.read_index(str(path_to_faiss_index))
    return index









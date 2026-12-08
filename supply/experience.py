"""Training-only hybrid example retrieval; evaluation cases never enter the initial index."""

import hashlib
import json
import os
import re
import sqlite3
from functools import lru_cache
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from . import demo_guard

ROOT = Path(__file__).resolve().parents[1]


def experience_path():
    configured = os.getenv("SUPPLY_EXPERIENCE_DB")
    if configured:
        return Path(configured)
    directory = demo_guard.runtime_dir() if demo_guard.public_mode() else ROOT / "data"
    return directory / "experience.sqlite"


def tokens(text):
    return re.findall(r"[a-zA-Z]+\d*|\d+|[\u4e00-\u9fff]", text.lower())


@lru_cache(maxsize=1)
def encoder():
    from sentence_transformers import SentenceTransformer

    path = os.environ.get("EMBED_MODEL")
    if not path:
        raise RuntimeError("Hybrid example retrieval requires EMBED_MODEL")
    return SentenceTransformer(path, device="cpu")


def _use_dense() -> bool:
    if os.environ.get("EMBED_MODEL"):
        return True
    if os.getenv("PUBLIC_DEMO_MODE") == "1":
        return False
    raise RuntimeError("Hybrid example retrieval requires EMBED_MODEL")


@lru_cache(maxsize=1)
def training_index():
    rows = [
        json.loads(x)
        for x in (ROOT / "data/train9000.jsonl").read_text(encoding="utf8").splitlines()
    ]
    records = [
        {
            "id": r["id"],
            "question": r["question"],
            "ir": r["reference_ir"],
            "origin": "training",
        }
        for r in rows
    ]
    return records, index(records, "train")


def index(records, label):
    texts = [r["question"] for r in records]
    bm = BM25Okapi([tokens(q) for q in texts])
    if not _use_dense():
        return bm, None
    digest = hashlib.sha256(
        (os.environ.get("EMBED_MODEL", "") + json.dumps(texts)).encode()
    ).hexdigest()
    path = ROOT / "data" / ("retrieval_" + label + "_" + digest[:12] + ".npy")
    if path.exists():
        matrix = np.load(path, allow_pickle=False)
    else:
        matrix = encoder().encode(
            texts, normalize_embeddings=True, batch_size=64, show_progress_bar=False
        )
        try:
            np.save(path, matrix)
        except OSError:
            pass
    return bm, matrix


@lru_cache(maxsize=8)
def merged_index(approved):
    original, _ = training_index()
    extra = [
        {
            "id": str(i),
            "question": q,
            "ir": json.loads(ir),
            "origin": "approved_simulator_or_user",
        }
        for i, q, ir in approved
    ]
    records = original + extra
    return records, index(records, "memory")


def retrieve(question, approved_only=False, k=2):
    records, idx = training_index()
    if approved_only:
        path = experience_path()
        if path.exists():
            with sqlite3.connect(path) as db:
                approved = db.execute(
                    "SELECT id,question,ir FROM experiences WHERE approved=1 ORDER BY id"
                ).fetchall()
            if approved:
                records, idx = merged_index(tuple(approved))
    bm, matrix = idx
    scores = np.zeros(len(records))
    bm_scores = np.asarray(bm.get_scores(tokens(question)))
    if matrix is None:
        for rank, i in enumerate(np.argsort(-bm_scores)):
            scores[i] += 1.0 / (61 + rank)
    else:
        query = encoder().encode([question], normalize_embeddings=True)[0]
        for values in (bm_scores, matrix @ query):
            for rank, i in enumerate(np.argsort(-np.asarray(values))):
                scores[i] += 0.5 / (61 + rank)
    return [dict(records[i], rrf=float(scores[i])) for i in np.argsort(-scores)[:k]]

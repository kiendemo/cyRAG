"""Text embedder for GraphRAG vector seeding.

Backends (auto-selected, all optional — retrieval still works without any of them
via motif/entity seeding + KG traversal):
  - "vertex": Vertex AI embeddings via google-genai + ADC (same auth path as the LLM),
  - "local" : sentence-transformers (offline),
  - None    : no vector seeding.

The KB is small (hundreds–low thousands of nodes), so similarity is brute-force
cosine over an in-memory matrix (numpy) — no FAISS dependency needed.
"""

import os

import numpy as np

from pidsmaker.utils.utils import log

VERTEX_EMBED_MODEL = os.environ.get("CYRAG_EMBED_MODEL", "text-embedding-005")
LOCAL_EMBED_MODEL = os.environ.get("CYRAG_LOCAL_EMBED_MODEL", "all-MiniLM-L6-v2")
_VERTEX_BATCH = 64


def _l2_normalize(mat):
    mat = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


class Embedder:
    """Lazy, defensive text embedder. `.embed(texts)` -> (n, d) L2-normalized array,
    or None if no backend is available."""

    def __init__(self, backend="auto", project=None, location=None):
        self.backend = None
        self._client = None
        self._st_model = None
        self._project = project or os.environ.get("GOOGLE_CLOUD_PROJECT")
        self._location = location or os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")
        self._init_backend(backend)

    def _init_backend(self, backend):
        order = (
            ["vertex", "local"] if backend == "auto" else [backend]
        )
        for b in order:
            if b == "vertex" and self._try_vertex():
                self.backend = "vertex"
                return
            if b == "local" and self._try_local():
                self.backend = "local"
                return
        log("[defense.embedder] no embedding backend available -> vector seeding disabled "
            "(GraphRAG falls back to motif/entity seeding + KG traversal)")

    def _try_vertex(self):
        if not self._project:
            return False
        try:
            from google import genai  # noqa: F401

            self._client = genai.Client(
                vertexai=True, project=self._project, location=self._location
            )
            log(f"[defense.embedder] backend=vertex model={VERTEX_EMBED_MODEL} "
                f"project={self._project} location={self._location}")
            return True
        except Exception as e:  # SDK missing / ADC missing / network — degrade
            log(f"[defense.embedder] vertex backend unavailable ({e})")
            return False

    def _try_local(self):
        try:
            from sentence_transformers import SentenceTransformer

            self._st_model = SentenceTransformer(LOCAL_EMBED_MODEL)
            log(f"[defense.embedder] backend=local model={LOCAL_EMBED_MODEL}")
            return True
        except Exception as e:
            log(f"[defense.embedder] local backend unavailable ({e})")
            return False

    def available(self):
        return self.backend is not None

    def embed(self, texts):
        if not texts or not self.available():
            return None
        if self.backend == "vertex":
            return self._embed_vertex(texts)
        return self._embed_local(texts)

    def _embed_vertex(self, texts):
        vecs = []
        for i in range(0, len(texts), _VERTEX_BATCH):
            batch = texts[i : i + _VERTEX_BATCH]
            resp = self._client.models.embed_content(model=VERTEX_EMBED_MODEL, contents=batch)
            vecs.extend(e.values for e in resp.embeddings)
        return _l2_normalize(vecs)

    def _embed_local(self, texts):
        vecs = self._st_model.encode(list(texts), show_progress_bar=False)
        return _l2_normalize(vecs)


def cosine_topk(query_vec, matrix, k):
    """Return (indices, scores) of the top-k rows of `matrix` by cosine to query_vec.

    Both are assumed L2-normalized, so cosine == dot product.
    """
    if matrix is None or len(matrix) == 0:
        return [], []
    sims = matrix @ np.asarray(query_vec, dtype=np.float32).ravel()
    k = min(k, len(sims))
    idx = np.argpartition(-sims, k - 1)[:k]
    idx = idx[np.argsort(-sims[idx])]
    return idx.tolist(), sims[idx].tolist()

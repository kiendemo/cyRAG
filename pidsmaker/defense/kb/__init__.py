"""Knowledge base for the cyRAG defense.

The KB is a typed knowledge graph (networkx) assembled from:
  - `mitre.py`     : a static, generic MITRE ATT&CK subset + behaviour/indicator
                     catalogues (in `data/`); contains NO dataset/test-specific info.
  - `benign_profile.py` : per-process normal-behaviour profiles mined from the
                     BENIGN train/val provenance graphs only (environment grounding).
  - `build_kg.py`  : assembles the graph (+ optional embeddings) and asserts no leakage.
  - `retriever.py` : GraphRAG retrieval (motif/entity seeding -> KG traversal).
"""

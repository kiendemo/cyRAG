"""cyRAG defense — provenance-native GraphRAG + LLM re-scorer.

A standalone, detector-agnostic post-detection stage that recovers the malicious
nodes a base detector missed after a mimicry attack (operationalises hypothesis B1:
mimicry fakes the anomaly score but not the multi-hop causal role / semantics).

Run as:  python -m pidsmaker.defense.run <model> <dataset> --construction.mimicry_edge_num=-30

Pipeline: candidate selection (candidates) -> provenance subgraph + motifs (context)
-> GraphRAG retrieval over a leakage-safe knowledge graph (kb) -> LLM adjudication
via Gemini/Vertex+ADC (llm) -> fusion with the detector score (fusion) -> metrics
clean vs mimicry vs mimicry+defense (evaluate).

Config lives in CLI/yaml only (NOT in TASK_ARGS), so artifact hashes are untouched.
"""

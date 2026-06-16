# cyRAG Defense — Architecture & Data Contracts

A standalone, **detector-agnostic** post-detection re-scorer that recovers the
malicious nodes a base detector (kairos / orthrus / magic / threatrace) misses after
a **mimicry attack** (`construction.mimicry_edge_num < 0`). It operationalises
hypothesis **B1**: mimicry fakes the anomaly *score* but cannot fake the multi-hop
*causal role* + semantics. Implemented as a provenance-native **GraphRAG + LLM**
pipeline. Config lives in env/CLI only (never in `TASK_ARGS`) so artifact hashes are
untouched.

```
                                  results.pth (clean, mimicry)   transformation graphs (mimicry)
                                          │                               │
   attack_windows_ns(cfg) ───────────────┼───────────────────────────────┤
                                          ▼                               ▼
                              ┌─────────────────────┐        ┌──────────────────────────┐
                              │  candidates.py      │◀───────│  context.WindowGraph     │
                              │  select_candidates  │        │  (load + time-DAG +      │
                              └─────────┬───────────┘        │   motifs + summary)      │
                                        │ list[NodeContext]   └──────────────────────────┘
                                        ▼
                       ┌────────────────────────────┐   evidence_text   ┌──────────────┐
                       │ kb/retriever.GraphRAG       │──────────────────▶│  llm.py      │
                       │ (seed: motif+entity+vector  │                   │  Gemini/ADC  │
                       │  → traverse KG)             │                   │  → verdict   │
                       └────────────────────────────┘                   └──────┬───────┘
                                        ▲ kb.json + embeddings.npy               │ verdict|None
                                        │ (kb/build_kg + benign_profile + mitre) ▼
                                                                        ┌──────────────┐
                                                                        │  fusion.py   │
                                                                        │  fuse(...)   │
                                                                        └──────┬───────┘
                                                                               │ decisions
                                                                               ▼
                                                                  ┌─────────────────────────┐
                                                                  │ evaluate.build_summary  │
                                                                  │ clean|mimicry|+defense  │
                                                                  └──────────┬──────────────┘
                                                                             ▼  defense_summary_<mode>.json
```

Orchestrated by `run.py`:
`python -m pidsmaker.defense.run <model> <dataset> --construction.mimicry_edge_num=-30`

---

## Data contracts between blocks

### A. `results.pth`  (produced by `detection/evaluation_methods/node_evaluation.py`)
- **Type**: `dict[int node_id -> dict]`. Keys are INT node ids (== graph node id cast to int).
- **Fields per node**: `score: float`, `tw_with_max_loss: int`, `y_true: int{0,1}`,
  `is_seen: int{0,1}`, `y_hat: int{0,1}`.
- **Consumers**: `candidates` (`y_hat`, `score`), `run`/`evaluate` (`y_true`, `y_hat`).
- Loaded for clean (`mimicry_edge_num=0`) and attacked runs via
  `attacks.evaluate.build_cfg_for_mimicry` + `load_results`.

### B. Window graph  (`nx.MultiDiGraph`, via `attacks.evaluate.load_window_graph`)
- **Node id**: `str` (the index_id). **Node attrs**: `node_type ∈ {subject,file,netflow}`
  (authoritative), `label: str` (free text: process path[+cmd] / file path / "ip port";
  NO type prefix under path-only label configs).
- **Edge attrs**: `event_uuid: str`, `time: int` (ns), `label: str` (`EVENT_*` op), `y: int`.
- Source dir: `cfg.transformation._graphs_dir/graph_<date>/<tw_file>`.

### C. `NodeContext`  (`context.py`; the unit passed candidate → retriever/llm/fusion)
```
NodeContext(
  node_id: str, node_type: str, label: str, window: (date_str, t0_ns, t1_ns),
  detector_score: float|None, y_hat: int|None,
  y_true: int|None,            # evaluation ONLY — never shown to the LLM
  feats: dict,                 # causal features (see D)
  motifs: list[{"behavior": str, "evidence": str}],
  summary: str,                # retrieval key + LLM evidence (node + events + ancestry + causal + motifs)
)
```

### D. Causal features dict  (`feats`, mirrors `attacks.evaluate.compute_window_features`)
`{node_type, in_degree, out_degree, n_descendants, n_ancestors,
  reaches_netflow{0,1}, from_netflow{0,1}, on_net_path{0,1}}`.

### E. Motif `behavior` keys  (`context.detect_motifs`, MUST match `kb/data/behaviors.json`)
`write_then_exec`, `exec_from_world_writable`, `bridges_inbound_outbound_netflow`,
`net_facing_proc_writes_files`, `outbound_to_public_ip`, `file_fanout`.

### F. Knowledge graph  (`kb/build_kg.py` → `<artifacts>/defense/kb/<dataset>/`)
- `kb.json`:
  - `nodes: {nid -> {kind, text, ...attrs}}`, `kind ∈ {technique,behavior,indicator,benign_profile}`,
    nid prefixes `T:`/`B:`/`I:`/`P:`. (Structural `kind` is authoritative — set after `**attrs`.)
  - `edges: [[src, rel, dst]]`, `rel ∈ {EXHIBITS, INDICATED_BY, SUBTECHNIQUE_OF}`.
  - `behavior_index: {behavior_key -> nid}`, `process_index: {process_key -> nid}`,
    `indicator_index: {iid -> {node, kind, patterns:[str]}}`.
  - `embed_ids: [nid]` (aligned with embeddings.npy rows), `version`, `benign_dates`, `embed_backend?`.
- `embeddings.npy`: `float32 (len(embed_ids), d)`, L2-normalized; absent if no embedding backend.
- **Leakage rule**: built only from benign dates (train+val − attack dates, asserted); never
  from `Ground_Truth/*` or attack-window nodes.

### G. Retrieval result  (`kb/retriever.GraphRAGRetriever.retrieve(ctx)`)
`{techniques:[node], behaviors:[node], indicators:[node], benign_profile:node|None,
  vector_nodes:[nid], evidence_text: str}`. `evidence_text` is what the LLM sees.

### H. LLM verdict  (`llm.LLMClient.adjudicate(ctx, evidence_text)`)
`{label: "malicious"|"benign", confidence: float∈[0,1], mapped_technique: str,
  contradicted_benign_profile: bool, key_evidence: [str], rationale: str}`  — or
`None` on unavailable/parse-fail (safe degrade → fusion uses the causal/motif fallback).
Disk-cached by `sha256(model + kb_version + prompt)`.

### I. Fusion decision  (`fusion.fuse(ctx, verdict, conf_threshold)`)
`{defended_malicious: bool, defended_score: float∈[0,1],
  source: "detector"|"llm_recovered"|"causal_recovered"|"none", verdict: dict|None}`.
Detector positives are always preserved; defense only ADDS recall.

### J. Summary  (`evaluate.build_summary` → `defense_summary_<mode>.json`)
`{model, mode, mimicry_value, dataset, detector, n_attack_A, n_candidates,
  recovered_true_positives, recovered_false_positives,
  settings: {clean|mimicry|mimicry_defense: {confusion:{tp,fp,fn,tn,precision,recall,f1,mcc},
            recall_on_A:{recall,detected,total_present}}}}`.
Headline: recall_on_A across the three settings (does defense restore what mimicry destroyed).

---

## Modes / ablations (env-driven, `config.DefenseConfig`)
- `graphrag_llm` (default): full GraphRAG + Gemini.
- `llm_no_rag` (`CYRAG_USE_RAG=0`): LLM with empty evidence — isolates RAG's contribution.
- `causal_only` (`CYRAG_USE_LLM=0`): motif/causal fallback only — the non-LLM baseline.

## Tested (host, real code; only psycopg2+yacs stubbed)
`tests` exercise: WindowGraph causal feats + 5 motifs on a synthetic attack graph;
candidate selection (evaded attack node selected, benign reader excluded); GraphRAG
retrieval (motifs → MITRE techniques + staging_dir indicator); fusion recovery (LLM &
causal); 3-setting recall recovery (1.0 → 0.0 → 1.0); leakage-guard date filtering;
label parsers. Runtime over real DB/graphs + Gemini happens in the container.
```

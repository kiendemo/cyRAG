"""cyRAG defense orchestrator.

Runs the full GraphRAG + LLM re-scoring over a mimicry-attacked detector run and
reports recall recovery on the fixed attack set A (clean vs mimicry vs mimicry+defense).

Usage (inside the container, from /home/pids):
    python -m pidsmaker.defense.run <model> <dataset> --construction.mimicry_edge_num=-30

Ablations via env vars (see pidsmaker/defense/config.py):
    CYRAG_USE_LLM=0   -> causal/motif-only baseline
    CYRAG_USE_RAG=0   -> LLM without retrieval
"""

import json
import os
import re

from pidsmaker.attacks.evaluate import (
    attack_windows_ns,
    build_cfg_for_mimicry,
    load_results,
)
from pidsmaker.config import get_runtime_required_args, get_yml_cfg
from pidsmaker.defense import evaluate as dfeval
from pidsmaker.defense.candidates import select_candidates
from pidsmaker.defense.config import DefenseConfig
from pidsmaker.defense.context import load_attack_window_graphs
from pidsmaker.defense.fusion import fuse
from pidsmaker.defense.kb.embedder import Embedder
from pidsmaker.defense.kb.retriever import GraphRAGRetriever
from pidsmaker.defense.llm import LLMClient
from pidsmaker.utils.utils import log


def _safe(name):
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


def main():
    args = get_runtime_required_args()
    base_cfg = get_yml_cfg(args)
    dcfg = DefenseConfig.from_env()

    mim_value = base_cfg.construction.mimicry_edge_num or dcfg.default_mimicry_value
    if mim_value >= 0:
        log(f"[defense.run] mimicry_edge_num={mim_value} is not an evasion (negative) "
            f"setting; using default {dcfg.default_mimicry_value} for the attacked run")
        mim_value = dcfg.default_mimicry_value

    log(f"[defense.run] model={base_cfg._model} dataset={base_cfg.dataset.name} "
        f"mode={dcfg.mode_label()} mimicry={mim_value}")

    # Clean baseline + attacked run artifacts (must already exist from main.py).
    cfg_clean = build_cfg_for_mimicry(args, 0)
    cfg_mim = build_cfg_for_mimicry(args, mim_value)
    res_clean = load_results(cfg_clean, "clean")
    res_mim = load_results(cfg_mim, "mimicry")

    A = {int(nid) for nid, v in res_clean.items() if v.get("y_true") == 1}
    if not A:
        raise RuntimeError("No attack nodes (y_true==1) in the clean results.")
    log(f"[defense.run] fixed attack set A = {len(A)} nodes")

    # GraphRAG retriever built from the CLEAN benign baseline (mimicry-independent KB).
    retriever = None
    kb_version = ""
    if dcfg.use_rag:
        embedder = Embedder(backend=dcfg.embed_backend)
        retriever = GraphRAGRetriever(cfg_clean, embedder=embedder, force_build=dcfg.kb_force)
        kb_version = retriever.kb.get("version", "")

    # LLM client (Gemini/Vertex/ADC); None in causal-only mode.
    llm = None
    if dcfg.use_llm:
        cache_dir = os.path.join(cfg_mim._artifact_dir, "defense", "llm_cache",
                                 _safe(dcfg.llm_model))
        llm = LLMClient(dcfg.llm_model, cache_dir=cache_dir, kb_version=kb_version,
                        max_retries=dcfg.llm_max_retries)

    # Re-score candidates window by window over the ATTACKED graphs.
    windows = attack_windows_ns(base_cfg)
    decisions = {}
    n_llm_ok = 0
    for window, wg in load_attack_window_graphs(cfg_mim, windows):
        candidates = select_candidates(wg, res_mim, max_candidates=dcfg.max_candidates)
        for ctx in candidates:
            evidence_text = ""
            if retriever is not None:
                evidence_text = retriever.retrieve(ctx)["evidence_text"]
            verdict = None
            if llm is not None:
                verdict = llm.adjudicate(ctx, evidence_text)
                if verdict is not None:
                    n_llm_ok += 1
            dec = fuse(ctx, verdict, dcfg.conf_threshold)
            dec["y_true"] = ctx.y_true
            dec["node_type"] = ctx.node_type
            # merge across windows: keep a malicious decision if any window flags it
            prev = decisions.get(ctx.node_id)
            if prev is None or (dec["defended_malicious"] and not prev["defended_malicious"]):
                decisions[ctx.node_id] = dec

    defense_flagged = {int(nid) for nid, d in decisions.items() if d["defended_malicious"]}
    log(f"[defense.run] candidates={len(decisions)} defense_flagged={len(defense_flagged)} "
        f"llm_verdicts={n_llm_ok}")

    summary = dfeval.build_summary(A, res_clean, res_mim, defense_flagged, decisions,
                                   mim_value, dcfg)
    summary["dataset"] = base_cfg.dataset.name
    summary["detector"] = base_cfg._model

    out_dir = os.path.join(base_cfg._artifact_dir, "defense", "results",
                           base_cfg._model, base_cfg.dataset.name)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"defense_summary_{dcfg.mode_label()}.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    dfeval.print_summary(summary)
    log(f"[defense.run] saved -> {out_path}")


if __name__ == "__main__":
    main()

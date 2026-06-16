"""Defense runtime config (env-driven, kept OUT of the framework's TASK_ARGS so it
never affects artifact hashes). Ablation modes are toggled here too.

Env vars (all optional):
  CYRAG_LLM_MODEL        (default gemini-2.5-pro)
  CYRAG_EMBED_BACKEND    auto|vertex|local|none (default auto)
  CYRAG_MAX_CANDIDATES   (default 200)  per-window candidate cap
  CYRAG_CONF_THRESHOLD   (default 0.5)  LLM confidence to flag malicious
  CYRAG_USE_LLM          1|0 (default 1)  0 => causal/motif-only ablation
  CYRAG_USE_RAG          1|0 (default 1)  0 => LLM-without-retrieval ablation
  CYRAG_KB_FORCE         1|0 (default 0)  rebuild the knowledge graph
  CYRAG_DEFAULT_MIMICRY  (default -30)  used if --construction.mimicry_edge_num not given
  CYRAG_LLM_MAX_RETRIES  (default 3)
"""

import os
from dataclasses import dataclass


def _flag(name, default):
    return os.environ.get(name, str(int(default))).strip().lower() in ("1", "true", "yes")


@dataclass
class DefenseConfig:
    llm_model: str = "gemini-2.5-pro"
    embed_backend: str = "auto"
    max_candidates: int = 200
    conf_threshold: float = 0.5
    use_llm: bool = True
    use_rag: bool = True
    kb_force: bool = False
    default_mimicry_value: int = -30
    llm_max_retries: int = 3

    @staticmethod
    def from_env():
        e = os.environ.get
        return DefenseConfig(
            llm_model=e("CYRAG_LLM_MODEL", "gemini-2.5-pro"),
            embed_backend=e("CYRAG_EMBED_BACKEND", "auto"),
            max_candidates=int(e("CYRAG_MAX_CANDIDATES", "200")),
            conf_threshold=float(e("CYRAG_CONF_THRESHOLD", "0.5")),
            use_llm=_flag("CYRAG_USE_LLM", True),
            use_rag=_flag("CYRAG_USE_RAG", True),
            kb_force=_flag("CYRAG_KB_FORCE", False),
            default_mimicry_value=int(e("CYRAG_DEFAULT_MIMICRY", "-30")),
            llm_max_retries=int(e("CYRAG_LLM_MAX_RETRIES", "3")),
        )

    def mode_label(self):
        if not self.use_llm:
            return "causal_only"
        return "graphrag_llm" if self.use_rag else "llm_no_rag"

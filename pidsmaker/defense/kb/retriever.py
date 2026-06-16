"""GraphRAG retrieval over the cyRAG knowledge graph.

Given a candidate's provenance NodeContext, seed the KG with:
  - the matched motifs -> Behaviour nodes (deterministic, the core graph signal),
  - entity links -> Indicator nodes (label/summary substring match) + the process's
    own BenignProfile node (for behavioural contrast),
  - optional vector-similar nodes (if an embedding backend matching the KB build is
    available),
then traverse the KG forward (Behaviour -> Technique / Indicator, sub-technique links)
to assemble a compact, grounded evidence pack for the LLM.

Works fully without embeddings (motif + entity seeding + traversal); vectors only add
recall.
"""

from collections import defaultdict

from pidsmaker.defense.kb.benign_profile import process_key
from pidsmaker.defense.kb.build_kg import load_kb
from pidsmaker.defense.kb.embedder import Embedder, cosine_topk
from pidsmaker.utils.utils import log

VECTOR_TOPK = 6
MAX_HOPS = 2
MAX_TECHNIQUES = 8


class GraphRAGRetriever:
    def __init__(self, cfg, embedder=None, force_build=False):
        self.kb, self.embeddings = load_kb(cfg, embedder=embedder, force=force_build)
        self.nodes = self.kb["nodes"]
        self.behavior_index = self.kb["behavior_index"]
        self.process_index = self.kb["process_index"]
        self.indicator_index = self.kb["indicator_index"]
        self.embed_ids = self.kb.get("embed_ids", [])
        # forward adjacency for traversal
        self.adj = defaultdict(list)
        for src, rel, dst in self.kb["edges"]:
            self.adj[src].append((rel, dst))
        # query embedder must match the KB's build backend; else skip vector seeding
        self._embedder = None
        if self.embeddings is not None and len(self.embed_ids):
            backend = self.kb.get("embed_backend", "auto")
            emb = embedder or Embedder(backend=backend)
            if emb.available() and emb.backend == self.kb.get("embed_backend"):
                self._embedder = emb
            else:
                log(f"[defense.retriever] query embedder unavailable/mismatched "
                    f"(kb={self.kb.get('embed_backend')}) -> vector seeding off")

    def _vector_seeds(self, text):
        if self._embedder is None:
            return []
        q = self._embedder.embed([text])
        if q is None:
            return []
        idx, _scores = cosine_topk(q[0], self.embeddings, VECTOR_TOPK)
        return [self.embed_ids[i] for i in idx]

    def _traverse(self, seeds):
        collected, frontier = set(seeds), set(seeds)
        for _ in range(MAX_HOPS):
            nxt = set()
            for s in frontier:
                for _rel, dst in self.adj.get(s, []):
                    if dst not in collected:
                        nxt.add(dst)
            collected |= nxt
            frontier = nxt
            if not frontier:
                break
        return collected

    def retrieve(self, ctx):
        text = ctx.summary or ""
        # --- seeds ---
        motif_behaviors = []
        seeds = set()
        for m in ctx.motifs:
            bid = self.behavior_index.get(m["behavior"])
            if bid:
                seeds.add(bid)
                motif_behaviors.append(bid)

        matched_indicators = []
        for iid, info in self.indicator_index.items():
            if any(pat in text for pat in info["patterns"]):
                seeds.add(info["node"])
                matched_indicators.append(info["node"])

        pk = process_key(ctx.label)
        profile_node = self.process_index.get(pk)
        if profile_node:
            seeds.add(profile_node)

        vector_nodes = self._vector_seeds(text)
        seeds.update(vector_nodes)

        # --- traverse ---
        collected = self._traverse(seeds)

        # techniques reachable directly from matched motifs are most relevant
        motif_techs = {
            dst for b in motif_behaviors for rel, dst in self.adj.get(b, [])
            if rel == "EXHIBITS"
        }

        def tech_rank(nid):
            return (0 if nid in motif_techs else 1, nid)

        tech_ids = sorted(
            [n for n in collected if self.nodes[n]["kind"] == "technique"], key=tech_rank
        )[:MAX_TECHNIQUES]
        techniques = [self.nodes[n] for n in tech_ids]
        behaviors = [self.nodes[n] for n in collected if self.nodes[n]["kind"] == "behavior"]
        indicators = [self.nodes[n] for n in collected if self.nodes[n]["kind"] == "indicator"]
        benign_profile = self.nodes[profile_node] if profile_node else None

        return {
            "techniques": techniques,
            "behaviors": behaviors,
            "indicators": indicators,
            "benign_profile": benign_profile,
            "vector_nodes": vector_nodes,
            "evidence_text": self._render(techniques, behaviors, indicators, benign_profile),
        }

    @staticmethod
    def _render(techniques, behaviors, indicators, benign_profile):
        lines = ["=== RETRIEVED KNOWLEDGE (GraphRAG) ==="]
        if benign_profile:
            lines.append("[Benign profile of this process] " + benign_profile.get("text", ""))
        else:
            lines.append("[Benign profile of this process] NONE FOUND in benign data "
                         "(process never/rarely seen during benign training — itself suspicious).")
        if behaviors:
            lines.append("[Matched attack behaviours]")
            for b in behaviors:
                lines.append(f"  - {b['key']}: {b['description']}")
        if techniques:
            lines.append("[Candidate MITRE ATT&CK techniques]")
            for t in techniques:
                lines.append(f"  - {t['id']} {t['name']}: {t['description']} "
                             f"(Detection: {t.get('detection_hint', '')})")
        if indicators:
            lines.append("[Matched indicators]")
            for i in indicators:
                lines.append(f"  - {i['id']}: {i['description']}")
        return "\n".join(lines)

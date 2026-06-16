"""Provenance context + motif extraction for the cyRAG defense.

For a candidate node, we build the *time-respecting causal subgraph* around it and
extract:
  - causal features (mirrors attacks.evaluate.compute_window_features, but on a
    dag we build once per window so we can reuse it for motif detection too),
  - canonical attack *behaviours* (motifs) — the multi-hop structure mimicry
    cannot fake (write-then-exec, network-facing process touching files, a node
    bridging inbound and outbound netflow, file fan-out, exec from world-writable
    dirs, outbound to a non-private IP),
  - a compact textual *summary* used both as the GraphRAG retrieval key and as the
    evidence shown to the LLM.

Node identity: graph node ids are STR; detector results.pth is keyed by INT(id).
Node semantics come from the node attribute `node_type` (authoritative; the `label`
text has no type prefix under some configs, e.g. kairos uses path-only labels).

Reuses `pidsmaker.attacks.evaluate.load_window_graph` and `build_time_dag` so the
window-graph loading and DAG versioning stay identical to the evasion evaluator.
"""

import ipaddress
import re
from dataclasses import dataclass, field

import networkx as nx

from pidsmaker.attacks.evaluate import build_time_dag, load_window_graph
from pidsmaker.utils.utils import log

# World-writable / staging dirs whose executables are suspicious.
SUSPICIOUS_EXEC_DIRS = ("/tmp/", "/dev/shm/", "/var/tmp/", "/run/shm/")
FANOUT_FILE_THRESHOLD = 8  # out-edges to >= this many distinct files = fan-out
# Edge operations (DARPA-TC naming); kept here so motifs are explicit.
OP_EXECUTE = "EVENT_EXECUTE"
OP_WRITE = "EVENT_WRITE"
OPS_OUTBOUND = ("EVENT_CONNECT", "EVENT_SENDTO", "EVENT_SENDMSG")

_IP_RE = re.compile(r"(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})")


@dataclass
class NodeContext:
    node_id: str
    node_type: str
    label: str
    window: tuple  # (date_str, t0_ns, t1_ns)
    detector_score: float = None
    y_hat: int = None
    y_true: int = None  # carried for evaluation ONLY; never shown to the LLM
    feats: dict = field(default_factory=dict)
    motifs: list = field(default_factory=list)  # [{"behavior":..., "evidence":...}]
    summary: str = ""


def _is_public_ip(text):
    """True if `text` contains a routable (non-private/loopback) IPv4 address."""
    for m in _IP_RE.findall(text or ""):
        try:
            ip = ipaddress.ip_address(m)
        except ValueError:
            continue
        if not (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast):
            return True
    return False


class WindowGraph:
    """A loaded attack-window graph with cached causal structure.

    Build once per attack window, then query per candidate node.
    """

    def __init__(self, cfg, window):
        self.window = window  # (date_str, t0_ns, t1_ns)
        date_str, t0, t1 = window
        self.G = load_window_graph(cfg, date_str, t0, t1)
        self.dag, self.node_version = build_time_dag(self.G)
        self.ntype = {n: self.G.nodes[n].get("node_type") for n in self.G.nodes()}
        self.label = {n: self.G.nodes[n].get("label", "") for n in self.G.nodes()}
        self._anc_cache = {}
        self._desc_cache = {}
        self._events_cache = {}
        self._executed_files = None  # computed once: file nodes that are EXECUTE targets

    # --- structure -------------------------------------------------------- #
    def nodes(self):
        return self.G.nodes()

    def has(self, nid):
        return nid in self.G

    def descendants(self, nid):
        if nid not in self._desc_cache:
            v0 = f"{nid}-0"
            d = (
                {x.split("-")[0] for x in nx.descendants(self.dag, v0)}
                if v0 in self.dag
                else set()
            )
            self._desc_cache[nid] = d
        return self._desc_cache[nid]

    def ancestors(self, nid):
        if nid not in self._anc_cache:
            vmax = f"{nid}-{self.node_version.get(nid, 0)}"
            a = (
                {x.split("-")[0] for x in nx.ancestors(self.dag, vmax)}
                if vmax in self.dag
                else set()
            )
            self._anc_cache[nid] = a
        return self._anc_cache[nid]

    def incident_events(self, nid):
        """Return [(direction, op, time, other_nid)] for edges touching `nid` (cached)."""
        if nid in self._events_cache:
            return self._events_cache[nid]
        events = []
        for _, dst, d in self.G.out_edges(nid, data=True):
            events.append(("out", d.get("label"), d.get("time"), dst))
        for src, _, d in self.G.in_edges(nid, data=True):
            events.append(("in", d.get("label"), d.get("time"), src))
        events.sort(key=lambda e: (e[2] if e[2] is not None else 0))
        self._events_cache[nid] = events
        return events

    def executed_files(self):
        """Set of file nodes that are an EXECUTE target anywhere in the window (cached)."""
        if self._executed_files is None:
            self._executed_files = {
                dst for _s, dst, d in self.G.edges(data=True)
                if d.get("label") == OP_EXECUTE and self.ntype.get(dst) == "file"
            }
        return self._executed_files

    # --- causal features (mirrors attacks.evaluate.compute_window_features) #
    def causal_feats(self, nid):
        desc = self.descendants(nid)
        anc = self.ancestors(nid)
        reaches_nf = int(any(self.ntype.get(x) == "netflow" for x in desc))
        from_nf = int(any(self.ntype.get(x) == "netflow" for x in anc))
        return {
            "node_type": self.ntype.get(nid),
            "in_degree": self.G.in_degree(nid),
            "out_degree": self.G.out_degree(nid),
            "n_descendants": len(desc),
            "n_ancestors": len(anc),
            "reaches_netflow": reaches_nf,
            "from_netflow": from_nf,
            "on_net_path": int(reaches_nf and from_nf),
        }

    # --- motifs (the mimicry-robust causal backbone) ---------------------- #
    def detect_motifs(self, nid, feats=None):
        feats = feats or self.causal_feats(nid)
        motifs = []
        events = self.incident_events(nid)

        # files this node writes (node -> file via WRITE)
        written_files = {
            other for direction, op, _t, other in events
            if direction == "out" and op == OP_WRITE and self.ntype.get(other) == "file"
        }
        # any file in the window that is an EXECUTE target (computed once per window)
        wte = written_files & self.executed_files()
        if wte:
            motifs.append({
                "behavior": "write_then_exec",
                "evidence": f"writes then (something) executes file(s): "
                            f"{[self.label.get(f, f) for f in list(wte)[:3]]}",
            })

        # exec from a world-writable / staging dir
        exec_tmp = [
            self.label.get(other, other)
            for direction, op, _t, other in events
            if op == OP_EXECUTE
            and any(s in (self.label.get(other, "") or "") for s in SUSPICIOUS_EXEC_DIRS)
        ]
        if exec_tmp:
            motifs.append({"behavior": "exec_from_world_writable",
                           "evidence": f"executes from staging dir: {exec_tmp[:3]}"})

        # node bridges inbound and outbound netflow (full causal path)
        if feats["on_net_path"]:
            motifs.append({"behavior": "bridges_inbound_outbound_netflow",
                           "evidence": "node is reachable from a netflow AND reaches a netflow"})

        # network-facing process that also touches the filesystem
        if feats["from_netflow"] and self.ntype.get(nid) == "subject" and written_files:
            motifs.append({"behavior": "net_facing_proc_writes_files",
                           "evidence": f"reached from netflow and writes "
                                       f"{len(written_files)} file(s)"})

        # outbound connection to a public (non-private) IP
        outbound_pub = [
            self.label.get(other, other)
            for direction, op, _t, other in events
            if op in OPS_OUTBOUND and self.ntype.get(other) == "netflow"
            and _is_public_ip(self.label.get(other, ""))
        ]
        if outbound_pub:
            motifs.append({"behavior": "outbound_to_public_ip",
                           "evidence": f"outbound to public endpoint(s): {outbound_pub[:3]}"})

        # file fan-out (touches many distinct files)
        file_neighbors = {
            other for direction, op, _t, other in events if self.ntype.get(other) == "file"
        }
        if len(file_neighbors) >= FANOUT_FILE_THRESHOLD:
            motifs.append({"behavior": "file_fanout",
                           "evidence": f"touches {len(file_neighbors)} distinct files"})

        return motifs

    # --- textual summary (retrieval key + LLM evidence) ------------------- #
    def summary(self, nid, feats, motifs, max_events=12, max_ctx=6):
        ntype = self.ntype.get(nid)
        lbl = self.label.get(nid, "")
        lines = [f"NODE [{ntype}] {lbl}".rstrip()]

        # incident events (time-ordered, capped)
        ev = self.incident_events(nid)
        if ev:
            lines.append("EVENTS (time-ordered):")
            for direction, op, _t, other in ev[:max_events]:
                arrow = "->" if direction == "out" else "<-"
                lines.append(f"  {op} {arrow} [{self.ntype.get(other)}] "
                             f"{self.label.get(other, other)}")
            if len(ev) > max_events:
                lines.append(f"  ... (+{len(ev) - max_events} more events)")

        # a few notable ancestors (where it came from) and descendants (what it caused)
        anc = [a for a in self.ancestors(nid) if self.ntype.get(a) in ("subject", "netflow")]
        desc = [d for d in self.descendants(nid) if self.ntype.get(d) in ("file", "netflow")]
        if anc:
            lines.append("CAME FROM: " + "; ".join(
                f"[{self.ntype.get(a)}] {self.label.get(a, a)}" for a in anc[:max_ctx]))
        if desc:
            lines.append("LED TO: " + "; ".join(
                f"[{self.ntype.get(d)}] {self.label.get(d, d)}" for d in desc[:max_ctx]))

        lines.append(
            "CAUSAL: " + ", ".join(f"{k}={feats[k]}" for k in
                                   ("in_degree", "out_degree", "n_ancestors",
                                    "n_descendants", "from_netflow", "reaches_netflow",
                                    "on_net_path")))
        if motifs:
            lines.append("MOTIFS: " + "; ".join(m["behavior"] for m in motifs))
        return "\n".join(lines)

    def build_node_context(self, nid, detector_score=None, y_hat=None, y_true=None):
        feats = self.causal_feats(nid)
        motifs = self.detect_motifs(nid, feats)
        summary = self.summary(nid, feats, motifs)
        return NodeContext(
            node_id=str(nid),
            node_type=self.ntype.get(nid),
            label=self.label.get(nid, ""),
            window=self.window,
            detector_score=detector_score,
            y_hat=y_hat,
            y_true=y_true,
            feats=feats,
            motifs=motifs,
            summary=summary,
        )


def load_attack_window_graphs(cfg, windows):
    """Yield (window, WindowGraph) for each attack window, skipping empty ones."""
    for window in windows:
        wg = WindowGraph(cfg, window)
        if wg.G.number_of_nodes() == 0:
            log(f"[defense.context] window {window[0]} empty, skipped")
            continue
        yield window, wg

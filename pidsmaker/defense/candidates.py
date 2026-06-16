"""Candidate selection for the cyRAG defense (recall-oriented).

A mimicry attack pushes the malicious nodes' detector score below threshold, so we
cannot rely on the detector's own alerts (``y_hat==1``) to find them. We therefore
union two sources:

  1. detector alerts (``y_hat==1``) present in an attack window, and
  2. nodes surfaced by a cheap structural pre-filter that does NOT use labels:
     subjects that touch netflow / execute / write files, files that are execute
     targets or live in world-writable dirs, netflows to public IPs.

Survivors get the full causal context (dag traversal + motifs) computed; we then keep
those with a real causal signal (any motif, ``on_net_path``, ``reaches_netflow``) or a
detector alert, rank them, and cap to ``max_candidates`` to bound LLM cost. The cap is
logged (no silent truncation).

Selection NEVER uses ``y_true`` (that would be cheating); y_true is only attached to
the returned contexts for downstream evaluation.
"""

from pidsmaker.defense.context import (
    OP_EXECUTE,
    OP_WRITE,
    SUSPICIOUS_EXEC_DIRS,
    _is_public_ip,
)
from pidsmaker.utils.utils import log

# Bound how many nodes get the (more expensive) full-context computation per window.
PREFILTER_CAP = 400


def _result_for(results, nid):
    r = results.get(int(nid)) if str(nid).lstrip("-").isdigit() else None
    if r is None:
        return None, None, None
    return r.get("score"), r.get("y_hat"), r.get("y_true")


def _cheap_signals(wg, nid):
    """Cheap 1-hop suspicion signals (no dag traversal). Returns (is_candidate, priority)."""
    ntype = wg.ntype.get(nid)
    events = wg.incident_events(nid)
    if not events:
        return False, 0
    ops = {op for _d, op, _t, _o in events}
    neigh_types = {wg.ntype.get(o) for _d, _op, _t, o in events}
    deg = len(events)

    if ntype == "subject":
        has_net = "netflow" in neigh_types
        has_exec = OP_EXECUTE in ops
        has_write = OP_WRITE in ops
        is_cand = has_net or has_exec or has_write or deg >= 16
        priority = 3 * int(has_net) + 2 * int(has_exec) + int(has_write) + min(deg // 16, 3)
        return is_cand, priority
    if ntype == "file":
        is_exec_target = any(op == OP_EXECUTE for op in ops)
        in_tmp = any(s in (wg.label.get(nid, "") or "") for s in SUSPICIOUS_EXEC_DIRS)
        return (is_exec_target or in_tmp), 2 * int(is_exec_target) + int(in_tmp)
    if ntype == "netflow":
        pub = _is_public_ip(wg.label.get(nid, ""))
        return pub, int(pub)
    return False, 0


def select_candidates(wg, results, max_candidates=200):
    """Return a list of NodeContext for the candidates in this window graph `wg`."""
    # 1) detector alerts present in this window
    alert_nids = set()
    prefilter = []  # (priority, nid)
    for nid in wg.nodes():
        score, y_hat, _ = _result_for(results, nid)
        if y_hat == 1:
            alert_nids.add(nid)
        is_cand, prio = _cheap_signals(wg, nid)
        if is_cand:
            prefilter.append((prio, nid))

    # 2) cap the prefilter set (highest cheap-priority first) to bound cost
    prefilter.sort(key=lambda x: x[0], reverse=True)
    capped = {nid for _p, nid in prefilter[:PREFILTER_CAP]}
    dropped = len(prefilter) - len(capped)
    if dropped > 0:
        log(f"[defense.candidates] window {wg.window[0]}: prefilter {len(prefilter)} "
            f"-> capped {len(capped)} (dropped {dropped} low-priority)")

    # 3) build full context for (alerts ∪ capped prefilter), then keep real signals
    to_build = alert_nids | capped
    candidates = []
    for nid in to_build:
        score, y_hat, y_true = _result_for(results, nid)
        ctx = wg.build_node_context(nid, detector_score=score, y_hat=y_hat, y_true=y_true)
        keep = (
            y_hat == 1
            or bool(ctx.motifs)
            or ctx.feats.get("on_net_path")
            or ctx.feats.get("reaches_netflow")
        )
        if keep:
            candidates.append(ctx)

    # 4) rank: motif-rich + on-net-path + many descendants + detector score, cap
    def rank_key(c):
        return (
            len(c.motifs),
            int(bool(c.feats.get("on_net_path"))),
            c.feats.get("n_descendants", 0),
            c.detector_score if c.detector_score is not None else 0.0,
        )

    candidates.sort(key=rank_key, reverse=True)
    if len(candidates) > max_candidates:
        log(f"[defense.candidates] window {wg.window[0]}: {len(candidates)} candidates "
            f"-> capped to {max_candidates} (dropped {len(candidates) - max_candidates})")
        candidates = candidates[:max_candidates]

    n_alerts = sum(1 for c in candidates if c.y_hat == 1)
    log(f"[defense.candidates] window {wg.window[0]}: {len(candidates)} candidates "
        f"({n_alerts} detector-alerts, {len(candidates) - n_alerts} causal-prefilter)")
    return candidates

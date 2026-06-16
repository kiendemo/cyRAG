"""Fuse the base-detector decision with the LLM verdict (or the causal/motif fallback)
into a final defended decision for a candidate node.

Contract:
  - The detector's own positives are always preserved (defense only ADDS recall,
    never removes a detector alert).
  - With an LLM verdict: flag malicious if the LLM says malicious with confidence
    >= conf_threshold.
  - Without an LLM verdict (LLM disabled or unavailable -> safe degrade, and the
    `causal_only` ablation): flag malicious from the mimicry-robust causal motifs.
"""

# Motifs that, on their own, are strong evidence of attack-stage behaviour.
HIGH_SEVERITY_MOTIFS = {
    "write_then_exec",
    "exec_from_world_writable",
    "bridges_inbound_outbound_netflow",
    "net_facing_proc_writes_files",
    "outbound_to_public_ip",
}


def motif_severity(ctx):
    return sum(1 for m in ctx.motifs if m["behavior"] in HIGH_SEVERITY_MOTIFS)


def fuse(ctx, verdict, conf_threshold):
    """Return a decision dict for one candidate.

    Keys: defended_malicious(bool), defended_score(float in [0,1]), source(str),
    verdict(dict|None).
    """
    detector_pos = ctx.y_hat == 1

    if verdict is not None:
        llm_malicious = verdict["label"] == "malicious" and verdict["confidence"] >= conf_threshold
        # score: confidence toward "malicious"
        score = (verdict["confidence"] if verdict["label"] == "malicious"
                 else 1.0 - verdict["confidence"])
        defended = bool(detector_pos or llm_malicious)
        if llm_malicious and not detector_pos:
            source = "llm_recovered"
        elif detector_pos:
            source = "detector"
        else:
            source = "none"
        return {"defended_malicious": defended, "defended_score": float(score),
                "source": source, "verdict": verdict}

    # --- causal/motif fallback (no LLM): degrade path == causal_only ablation ---
    sev = motif_severity(ctx)
    causal_pos = sev >= 1 or bool(ctx.feats.get("on_net_path"))
    defended = bool(detector_pos or causal_pos)
    if causal_pos and not detector_pos:
        source = "causal_recovered"
        score = min(1.0, 0.5 + 0.1 * sev + 0.2 * int(bool(ctx.feats.get("on_net_path"))))
    elif detector_pos:
        source = "detector"
        score = ctx.detector_score if ctx.detector_score is not None else 1.0
    else:
        source = "none"
        score = ctx.detector_score if ctx.detector_score is not None else 0.0
    return {"defended_malicious": defended, "defended_score": float(score),
            "source": source, "verdict": None}

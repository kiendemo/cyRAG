"""Defense evaluation: node-level detection metrics for three settings on the FIXED
original attack set A — `clean`, `mimicry` (base detector under attack), and
`mimicry+defense` — plus a recovery breakdown. The headline number is recall on A:
does the defense restore the recall that mimicry destroyed?

Node ids are INT here (results.pth keys); A is the int attack-node set.
"""

import math

from pidsmaker.utils.utils import log


def _metrics(tp, fp, fn, tn):
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denom if denom else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": prec, "recall": rec, "f1": f1, "mcc": mcc}


def confusion(positives, res):
    """Node-level confusion of `positives` (int ids) against y_true over `res`."""
    tp = fp = fn = tn = 0
    for nid, v in res.items():
        yt = 1 if v.get("y_true") == 1 else 0
        pred = 1 if nid in positives else 0
        if pred and yt:
            tp += 1
        elif pred and not yt:
            fp += 1
        elif (not pred) and yt:
            fn += 1
        else:
            tn += 1
    return _metrics(tp, fp, fn, tn)


def recall_on_A(positives, res, A_int):
    """Recall restricted to the fixed attack set A (nodes present in `res`)."""
    present = [a for a in A_int if a in res]
    if not present:
        return None
    detected = sum(1 for a in present if a in positives)
    return {"recall": detected / len(present), "detected": detected, "total_present": len(present)}


def build_summary(A_int, res_clean, res_mim, defense_flagged, decisions, mim_value, dcfg):
    pos_clean = {nid for nid, v in res_clean.items() if v.get("y_hat") == 1}
    pos_mim = {nid for nid, v in res_mim.items() if v.get("y_hat") == 1}
    pos_def = pos_mim | set(defense_flagged)

    # recovery breakdown: candidates the defense turned positive that the detector missed
    recovered_tp = recovered_fp = 0
    for nid, d in decisions.items():
        if d["defended_malicious"] and int(nid) not in pos_mim:
            if d.get("y_true") == 1:
                recovered_tp += 1
            else:
                recovered_fp += 1

    summary = {
        "model": dcfg.llm_model,
        "mode": dcfg.mode_label(),
        "mimicry_value": mim_value,
        "n_attack_A": len(A_int),
        "n_candidates": len(decisions),
        "recovered_true_positives": recovered_tp,
        "recovered_false_positives": recovered_fp,
        "settings": {
            "clean": {
                "confusion": confusion(pos_clean, res_clean),
                "recall_on_A": recall_on_A(pos_clean, res_clean, A_int),
            },
            "mimicry": {
                "confusion": confusion(pos_mim, res_mim),
                "recall_on_A": recall_on_A(pos_mim, res_mim, A_int),
            },
            "mimicry_defense": {
                "confusion": confusion(pos_def, res_mim),
                "recall_on_A": recall_on_A(pos_def, res_mim, A_int),
            },
        },
    }
    return summary


def _ra(setting):
    ra = setting.get("recall_on_A")
    return f"{ra['recall']*100:5.1f}% ({ra['detected']}/{ra['total_present']})" if ra else " n/a"


def print_summary(summary):
    s = summary["settings"]
    log("=" * 84)
    log(f"cyRAG DEFENSE — mode={summary['mode']} mimicry={summary['mimicry_value']} "
        f"| A={summary['n_attack_A']} candidates={summary['n_candidates']}")
    log(f"  {'setting':<18}{'recall@A':>22}{'precision':>12}{'recall':>10}{'f1':>9}{'mcc':>9}")
    for name in ("clean", "mimicry", "mimicry_defense"):
        c = s[name]["confusion"]
        log(f"  {name:<18}{_ra(s[name]):>22}{c['precision']:>12.3f}"
            f"{c['recall']:>10.3f}{c['f1']:>9.3f}{c['mcc']:>9.3f}")
    log(f"  recovered: TP={summary['recovered_true_positives']} "
        f"FP={summary['recovered_false_positives']}")
    ra_clean = s["clean"]["recall_on_A"]
    ra_mim = s["mimicry"]["recall_on_A"]
    ra_def = s["mimicry_defense"]["recall_on_A"]
    if ra_clean and ra_mim and ra_def:
        drop = ra_clean["recall"] - ra_mim["recall"]
        recover = ra_def["recall"] - ra_mim["recall"]
        log(f"  => mimicry dropped recall@A by {drop*100:.1f} pts; "
            f"defense recovered {recover*100:.1f} pts "
            f"({'NET WIN' if recover > 0 else 'no recovery'}).")
    log("=" * 84)

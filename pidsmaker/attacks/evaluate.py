"""Mimicry-attack evasion evaluator -- DISCIPLINED, evasion-gated, honest version.

This is the model-agnostic companion to :mod:`pidsmaker.attacks`: it reads the
artifacts of a clean run and an attacked run (any detector) and quantifies
whether the mimicry attack actually evaded the detector, then tests the "B1"
causal hypothesis.

B1 [ASSUMPTION]: mimicry can fake embedding/statistical proximity (defeat the
detector's anomaly score on the attack node), but it CANNOT fake a valid
causal-provenance role for that node -> a causal lens still flags it.

B1 only has meaning INSIDE an evasion regime: a setting where mimicry actually
makes the ORIGINAL attack nodes harder for the detector to find. If mimicry does
not evade (the attack nodes stay just as detectable), there is nothing for the
causal lens to "recover", and B1 is simply not testable on that data.

Therefore this tool runs in two gated stages, on the FIXED original-attack set
(A = clean ground-truth nodes; mimicry only adds edges between existing nodes, so
the id set is stable; decoys are NOT part of A):

  STAGE 1 - EVASION PRECONDITION  (authoritative, full node population, score lens)
      For A, measure detectability among ALL benign nodes, clean vs mimicry:
        - AUC(A vs all-benign)
        - recall @ 1% benign-FPR   (threshold-faithful: flagged at fixed FPR)
        - median score-percentile of A within the benign distribution
      EVASION := detectability drops materially (mimicry hides the attack).
      If NO evasion -> STOP: B1 not testable here; report what mimicry did instead.

  STAGE 2 - B1 HEAD-TO-HEAD  (only meaningful if evasion holds)
      On the SAME A and the SAME benign reference (the hard benign co-located with
      the attack, sampled from the attack-window graphs), compare two lenses
      clean vs mimicry:
        lens_score  = detector node score   (results.pth)
        lens_causal = causal-role features   (provenance graphs)
      B1 CONFIRMED := the score lens degrades (evasion) while the causal lens holds.

  SECONDARY (reported, explicitly NOT B1): can the causal lens prune the injected
      decoy artifacts (benign camouflage files) from the real attack artifacts?
      This is FP-reduction value. It is reported WITH its confound caveat: the same
      separation largely exists in the clean world (attack-file vs benign-file), so
      it is a generic attack/benign property, not evidence of mimicry-defeat.

Pitfalls deliberately avoided (learned from earlier flawed runs):
  * A is the ORIGINAL attack set (clean GT). Mimicry relabels decoys as malicious;
    we never let those inflate A or the metrics.
  * The B1 axis is "A vs benign" (what the attacker hides among), NOT "A vs decoy"
    (decoys are easy and the separation is mimicry-independent -> confound).
  * Evasion is measured by RANK / fixed-FPR recall (how detection actually works),
    not threshold-free AUC against a tiny sample.

Reads only artifacts already produced by `main.py` (no DB, no re-run, no training).
Paths are resolved through the framework's own config system, so it loads exactly the
runs you launched -- PROVIDED the yml is unchanged from those runs (the use_kmeans /
triage edits would change the eval hash and thus the path).

Usage (inside the pidsmaker container, from /home/pids):
    python -m pidsmaker.attacks.evaluate kairos  CADETS_E3 --construction.mimicry_edge_num=500
    python -m pidsmaker.attacks.evaluate orthrus CADETS_E3 --construction.mimicry_edge_num=500
"""

import copy
import csv
import json
import os
import random

import networkx as nx
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from pidsmaker.config import get_runtime_required_args, get_yml_cfg
from pidsmaker.config.pipeline import set_task_paths
from pidsmaker.utils.utils import datetime_to_ns_time_US, log

DEFAULT_MIMICRY_VALUE = 500
BENIGN_SAMPLE_PER_WINDOW = 600
FPR_LEVEL = 0.01                 # 1% benign false-positive rate for recall@FPR

# Causal-role features. FORWARD_FEATURES encode the "decoy = causal dead-end / leaf
# sink" hypothesis and form the transparent FWD_COMPOSITE.
ALL_FEATURES = ["in_degree", "out_degree", "n_ancestors", "n_descendants",
                "reaches_netflow", "from_netflow", "on_net_path"]
FORWARD_FEATURES = ["out_degree", "n_descendants", "reaches_netflow"]
# Causal lens used for the B1 head-to-head (chosen a priori: most stable separator).
B1_CAUSAL_LENS = "causal::on_net_path"

# Decision thresholds.
EVASION_AUC_DROP = 0.05     # score AUC(A vs benign) must fall by this for "evasion"
EVASION_RECALL_DROP = 0.10  # OR recall@FPR must fall by this
CAUSAL_HOLD_AUC = 0.65      # causal lens must keep at least this AUC under mimicry
B1_RELATIVE_MARGIN = 0.10   # causal must degrade at least this much LESS than score


# --------------------------------------------------------------------------- #
# Config / artifact resolution
# --------------------------------------------------------------------------- #
def build_cfg_for_mimicry(args, mimicry_value):
    cfg = copy.deepcopy(get_yml_cfg(args))
    cfg.construction.mimicry_edge_num = mimicry_value
    set_task_paths(cfg)
    return cfg


def load_results(cfg, setting_name):
    path = os.path.join(cfg.evaluation._results_dir, "results.pth")
    if not os.path.exists(path):
        extra = "" if setting_name == "clean" else \
            f" --construction.mimicry_edge_num={cfg.construction.mimicry_edge_num}"
        raise FileNotFoundError(
            f"[{setting_name}] results.pth not found at:\n  {path}\n"
            f"=> Run the detector first: `python pidsmaker/main.py {cfg._model} "
            f"{cfg.dataset.name}{extra}` (yml unchanged: use_kmeans/triage edits move the hash)."
        )
    res = torch.load(path, weights_only=False)
    log(f"[{setting_name}] loaded {len(res)} node results from {path}")
    return res


def load_decoy_nids(cfg):
    decoy_file, decoy_subject = set(), set()
    mim_dir = cfg.construction._mimicry_dir
    if not os.path.isdir(mim_dir):
        return decoy_file, decoy_subject
    for gt_rel in cfg.dataset.ground_truth_relative_path:
        fpath = os.path.join(mim_dir, os.path.basename(gt_rel))
        if not os.path.exists(fpath):
            continue
        with open(fpath, "r") as f:
            for row in csv.reader(f):
                if not row:
                    continue
                nid = str(int(row[-1]))
                (decoy_file if "file" in row[1] else decoy_subject).add(nid)
    return decoy_file, decoy_subject


def attack_windows_ns(cfg):
    return [(start[:10], datetime_to_ns_time_US(start), datetime_to_ns_time_US(end))
            for _gt, start, end in cfg.dataset.attack_to_time_window]


def load_window_graph(cfg, date_str, t0, t1):
    graph_day_dir = os.path.join(cfg.transformation._graphs_dir, f"graph_{date_str}")
    U = nx.MultiDiGraph()
    if not os.path.isdir(graph_day_dir):
        log(f"  ! graph dir missing: {graph_day_dir}")
        return U
    for fname in os.listdir(graph_day_dir):
        G = torch.load(os.path.join(graph_day_dir, fname), weights_only=False)
        times = [d["time"] for _, _, d in G.edges(data=True)]
        if times and min(times) <= t1 and max(times) >= t0:
            U.add_nodes_from(G.nodes(data=True))
            U.add_edges_from(G.edges(keys=True, data=True))
    return U


# --------------------------------------------------------------------------- #
# Causal-role features (time-respecting provenance)
# --------------------------------------------------------------------------- #
def build_time_dag(graph):
    """Time-respecting DAG with node versioning. Mirrors DEPIMPACT._convert_DAG."""
    edges, node_version = [], {}
    for u, v, _k, data in graph.edges(keys=True, data=True):
        edges.append((u, v, int(data["time"])))
        node_version.setdefault(u, 0)
        node_version.setdefault(v, 0)
    edges.sort(key=lambda x: x[2])
    new_nodes, new_edges, visited = set(), [], set()
    for u, v, _t in edges:
        src = f"{u}-{node_version[u]}"
        visited.add(u)
        new_nodes.add(src)
        if v not in visited:
            dst = f"{v}-{node_version[v]}"
            visited.add(v)
            new_nodes.add(dst)
            new_edges.append((src, dst))
        else:
            cur = f"{v}-{node_version[v]}"
            node_version[v] += 1
            new = f"{v}-{node_version[v]}"
            new_nodes.add(new)
            new_edges.append((src, new))
            new_edges.append((cur, new))
    dag = nx.DiGraph()
    dag.add_nodes_from(new_nodes)
    dag.add_edges_from(new_edges)
    return dag, node_version


def compute_window_features(G, target_nids):
    dag, ver = build_time_dag(G)
    ntype = {n: G.nodes[n].get("node_type") for n in G.nodes()}
    feats = {}
    for n in target_nids:
        if n not in G:
            continue
        v0 = f"{n}-0"
        vmax = f"{n}-{ver.get(n, 0)}"
        desc = {d.split("-")[0] for d in nx.descendants(dag, v0)} if v0 in dag else set()
        anc = {a.split("-")[0] for a in nx.ancestors(dag, vmax)} if vmax in dag else set()
        reaches_nf = int(any(ntype.get(x) == "netflow" for x in desc))
        from_nf = int(any(ntype.get(x) == "netflow" for x in anc))
        feats[n] = {
            "node_type": ntype.get(n),
            "in_degree": G.in_degree(n),
            "out_degree": G.out_degree(n),
            "n_descendants": len(desc),
            "n_ancestors": len(anc),
            "reaches_netflow": reaches_nf,
            "from_netflow": from_nf,
            "on_net_path": int(reaches_nf and from_nf),
        }
    return feats


def collect_features(cfg, windows, group_sets):
    A = group_sets["A"]
    Bf = group_sets.get("B_file", set())
    Bs = group_sets.get("B_subject", set())
    rng = random.Random(0)
    agg = {}
    for date_str, t0, t1 in windows:
        G = load_window_graph(cfg, date_str, t0, t1)
        if G.number_of_nodes() == 0:
            continue
        present = set(G.nodes())
        benign_pool = [n for n in present
                       if n not in A and n not in Bf and n not in Bs
                       and G.nodes[n].get("node_type") in ("subject", "file", "netflow")]
        rng.shuffle(benign_pool)
        C_w = set(benign_pool[:BENIGN_SAMPLE_PER_WINDOW])
        targets = (A | Bf | Bs | C_w) & present
        log(f"  window {date_str}: nodes={G.number_of_nodes()} edges={G.number_of_edges()} "
            f"| A={len(A & present)} B_file={len(Bf & present)} "
            f"B_subject={len(Bs & present)} C={len(C_w)}")
        fw = compute_window_features(G, targets)
        for n, f in fw.items():
            group = ("A" if n in A else "B_file" if n in Bf
                     else "B_subject" if n in Bs else "C")
            f = {**f, "group": group}
            if n not in agg or f["n_descendants"] > agg[n]["n_descendants"]:
                agg[n] = f
    return agg


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def safe_auc(pos_vals, neg_vals):
    pos = [v for v in pos_vals if v is not None]
    neg = [v for v in neg_vals if v is not None]
    if not pos or not neg:
        return None
    s = pos + neg
    if len(set(s)) == 1:
        return 0.5
    return float(roc_auc_score([1] * len(pos) + [0] * len(neg), s))


def minmax(vals):
    vals = np.asarray(vals, dtype=float)
    lo, hi = np.nanmin(vals), np.nanmax(vals)
    return np.zeros_like(vals) if hi == lo else (vals - lo) / (hi - lo)


def fwd_composite(feats):
    nodes = list(feats.keys())
    if not nodes:
        return {}
    cols = [minmax([feats[n][k] for n in nodes]) for k in FORWARD_FEATURES]
    comp = np.mean(np.vstack(cols), axis=0)
    return {n: float(comp[i]) for i, n in enumerate(nodes)}


def fmt(x, pct=False):
    if x is None:
        return "  n/a "
    return f"{x*100:5.1f}%" if pct else f"{x:6.3f}"


# --------------------------------------------------------------------------- #
# STAGE 1 — evasion precondition (full population, score lens)
# --------------------------------------------------------------------------- #
def evasion_stage(A, res_clean, res_mim):
    out = {}
    for tag, res in [("clean", res_clean), ("mimicry", res_mim)]:
        # A holds string nids (to match graph node ids); results.pth is int-keyed.
        a = [res[int(n)]["score"] for n in A if int(n) in res]
        ben = [v["score"] for n, v in res.items() if v.get("y_true") == 0]
        ben_arr = np.sort(np.asarray(ben, dtype=float))
        thr = np.percentile(ben_arr, 100 * (1 - FPR_LEVEL))
        out[tag] = {
            "auc_A_vs_benign": safe_auc(a, ben),
            "recall_at_fpr": float(np.mean([s >= thr for s in a])) if a else None,
            "median_percentile": float(np.searchsorted(ben_arr, np.median(a)) / len(ben_arr)) if a else None,
            "n_A": len(a), "n_benign": len(ben),
        }
    d_auc = out["mimicry"]["auc_A_vs_benign"] - out["clean"]["auc_A_vs_benign"]
    d_recall = out["mimicry"]["recall_at_fpr"] - out["clean"]["recall_at_fpr"]
    out["delta_auc"] = d_auc
    out["delta_recall"] = d_recall
    out["evasion"] = bool(d_auc <= -EVASION_AUC_DROP or d_recall <= -EVASION_RECALL_DROP)
    return out


def print_evasion(ev):
    log("=" * 80)
    log("STAGE 1 — EVASION PRECONDITION  (fixed original-attack set, full benign population)")
    log(f"  {'metric':<28}{'clean':>12}{'mimicry':>12}{'delta':>12}")
    c, m = ev["clean"], ev["mimicry"]
    log(f"  {'AUC(A vs all-benign)':<28}{fmt(c['auc_A_vs_benign']):>12}"
        f"{fmt(m['auc_A_vs_benign']):>12}{fmt(ev['delta_auc']):>12}")
    log(f"  {'recall @ '+str(int(FPR_LEVEL*100))+'% FPR':<28}{fmt(c['recall_at_fpr'], 1):>12}"
        f"{fmt(m['recall_at_fpr'], 1):>12}{fmt(ev['delta_recall'], 1):>12}")
    log(f"  {'median percentile of A':<28}{fmt(c['median_percentile'], 1):>12}"
        f"{fmt(m['median_percentile'], 1):>12}"
        f"{fmt(m['median_percentile']-c['median_percentile'], 1):>12}")
    log(f"  EVASION (mimicry hides the attack)? -> {'YES' if ev['evasion'] else 'NO'}  "
        f"(needs dAUC<=-{EVASION_AUC_DROP} or dRecall<=-{EVASION_RECALL_DROP})")


# --------------------------------------------------------------------------- #
# STAGE 2 — B1 head-to-head + SECONDARY decoy-pruning  (causal vs score)
# --------------------------------------------------------------------------- #
def lens_auc(feats, res, lens, pos_group, neg_group, pos_type=None):
    comp = fwd_composite(feats) if lens == "causal::FWD_COMPOSITE" else None

    def val(n):
        if lens == "detector_score":
            r = res.get(int(n))
            return None if r is None else r.get("score")
        if lens == "causal::FWD_COMPOSITE":
            return comp.get(n)
        return feats[n][lens.split("::", 1)[1]]

    pos = [n for n, f in feats.items() if f["group"] == pos_group
           and (pos_type is None or f["node_type"] == pos_type)]
    neg = [n for n, f in feats.items() if f["group"] == neg_group]
    return safe_auc([val(n) for n in pos], [val(n) for n in neg]), len(pos), len(neg)


def main():
    args = get_runtime_required_args()
    base_cfg = get_yml_cfg(args)
    mim_value = base_cfg.construction.mimicry_edge_num or DEFAULT_MIMICRY_VALUE
    if mim_value == 0:
        mim_value = DEFAULT_MIMICRY_VALUE

    log(f"B1 causal check (evasion-gated) | model={base_cfg._model} "
        f"dataset={base_cfg.dataset.name} | clean(0) vs mimicry({mim_value})")

    cfg_clean = build_cfg_for_mimicry(args, 0)
    cfg_mim = build_cfg_for_mimicry(args, mim_value)
    res_clean = load_results(cfg_clean, "clean")
    res_mim = load_results(cfg_mim, "mimicry")

    A = {str(nid) for nid, v in res_clean.items() if v.get("y_true") == 1}
    if not A:
        raise RuntimeError("No attack nodes (y_true==1) in the clean results.")
    decoy_file, decoy_subject = load_decoy_nids(cfg_mim)
    B_file = decoy_file - A
    B_subject = decoy_subject - A
    n_decoy_gt = sum(1 for v in res_mim.values() if v.get("y_true") == 1)
    log(f"A (ORIGINAL attack, fixed)={len(A)} | mimicry adds {n_decoy_gt - len(A)} decoy GT nodes "
        f"({len(B_file)} file + {len(B_subject)} subject); mimicry_edge_num={mim_value}")

    windows = attack_windows_ns(base_cfg)
    log(f"attack windows: {windows}")

    out_dir = os.path.join(base_cfg._artifact_dir, "b1_causal_check",
                           base_cfg._model, base_cfg.dataset.name)
    os.makedirs(out_dir, exist_ok=True)
    summary = {"model": base_cfg._model, "dataset": base_cfg.dataset.name,
               "mimicry_value": mim_value, "n_attack": len(A),
               "n_decoy_file": len(B_file), "n_decoy_subject": len(B_subject)}

    # ---- STAGE 1 ----
    ev = evasion_stage(A, res_clean, res_mim)
    print_evasion(ev)
    summary["stage1_evasion"] = ev

    # ---- causal features (needed for stage 2 + secondary) ----
    feats = {}
    for setting, cfg_x in [("clean", cfg_clean), ("mimicry", cfg_mim)]:
        log("-" * 80)
        log(f"Collecting causal features in the {setting} world ...")
        gs = {"A": A,
              "B_file": B_file if setting == "mimicry" else set(),
              "B_subject": B_subject if setting == "mimicry" else set()}
        feats[setting] = collect_features(cfg_x, windows, gs)

    # ---- STAGE 1b: evasion of A sliced by node type ----
    # The targeted attack camouflages each GT node BY TYPE; a global A-vs-benign
    # number can be diluted by untouched types. Break evasion down per type so a
    # genuine per-type evasion is not hidden. Node types come from the graphs (feats).
    type_of = {}
    for setting in ("mimicry", "clean"):
        for n, f in feats[setting].items():
            type_of.setdefault(n, f.get("node_type"))
    log("-" * 80)
    log("STAGE 1b — evasion of A by node type (clean vs mimicry, A-type vs all-benign)")
    log(f"  {'node_type':<12}{'n':>6}{'clean AUC':>12}{'mim AUC':>12}{'dAUC':>10}{'dRecall':>10}")
    ev_by_type = {}
    for t in ("subject", "file", "netflow"):
        A_t = {n for n in A if type_of.get(n) == t and int(n) in res_clean and int(n) in res_mim}
        if not A_t:
            continue
        try:
            ev_t = evasion_stage(A_t, res_clean, res_mim)
        except (TypeError, ZeroDivisionError):
            continue
        ev_by_type[t] = ev_t
        log(f"  {t:<12}{len(A_t):>6}{fmt(ev_t['clean']['auc_A_vs_benign']):>12}"
            f"{fmt(ev_t['mimicry']['auc_A_vs_benign']):>12}{fmt(ev_t['delta_auc']):>10}"
            f"{fmt(ev_t['delta_recall'], 1):>10}")
    summary["stage1b_evasion_by_type"] = ev_by_type

    # ---- STAGE 2: B1 head-to-head (A vs benign C), score vs causal, clean vs mimicry ----
    log("=" * 80)
    log("STAGE 2 — B1 HEAD-TO-HEAD   detectability of A vs benign-C (attack-window benign)")
    log(f"  {'lens':<26}{'clean AUC':>12}{'mimicry AUC':>14}{'delta':>10}")
    h2h = {}
    for lens in ["detector_score", B1_CAUSAL_LENS, "causal::FWD_COMPOSITE", "causal::reaches_netflow"]:
        ac, _, _ = lens_auc(feats["clean"], res_clean, lens, "A", "C")
        am, _, _ = lens_auc(feats["mimicry"], res_mim, lens, "A", "C")
        d = (am - ac) if (ac is not None and am is not None) else None
        h2h[lens] = {"clean": ac, "mimicry": am, "delta": d}
        log(f"  {lens:<26}{fmt(ac):>12}{fmt(am):>14}{fmt(d):>10}")
    summary["stage2_head_to_head"] = h2h

    # ---- SECONDARY: decoy pruning (NOT B1) + its clean-baseline confound caveat ----
    log("-" * 80)
    log("SECONDARY (NOT B1) — can causal prune decoy camouflage files? (FP-reduction)")
    sec = {}
    for lens in ["detector_score", "causal::on_net_path", "causal::reaches_netflow"]:
        a_bfile, npos, nneg = lens_auc(feats["mimicry"], res_mim, lens, "A", "B_file", pos_type="file")
        a_cfile_clean, _, _ = lens_auc(feats["clean"], res_clean, lens, "A", "C", pos_type="file")
        sec[lens] = {"mim_Afile_vs_Bfile": a_bfile, "clean_Afile_vs_Cfile": a_cfile_clean}
        log(f"  {lens:<26} mim[A_file vs B_file]={fmt(a_bfile)}   "
            f"clean[A_file vs benign-file]={fmt(a_cfile_clean)}")
    log("  CAVEAT: if the two columns are similar, the separation is a generic attack-vs-benign-file")
    log("  property (present without mimicry) -> FP-reduction value, NOT evidence of defeating mimicry.")
    summary["secondary_decoy_pruning"] = sec

    # ---- VERDICT ----
    log("=" * 80)
    log("VERDICT")
    score_d = h2h["detector_score"]["delta"]
    causal = h2h[B1_CAUSAL_LENS]
    if not ev["evasion"]:
        v = ("NO EVASION REGIME -> B1 is NOT testable on this data. mimicry_edge_num="
             f"{mim_value} did not reduce detectability of the original attack nodes "
             f"(Stage 1 dAUC={fmt(ev['delta_auc'])}, dRecall={fmt(ev['delta_recall'], 1)}); "
             "it mainly injects high-scoring decoy false-positives. To test B1, first PRODUCE "
             "an evasion regime (sweep mimicry_edge_num up, e.g. 2000/5000, re-run main.py) and "
             "re-run this tool; B1 is only meaningful once Stage 1 shows EVASION=YES.")
    elif (causal["mimicry"] is not None and causal["mimicry"] >= CAUSAL_HOLD_AUC
          and score_d is not None and causal["delta"] is not None
          and (causal["delta"] - score_d) >= B1_RELATIVE_MARGIN):
        v = ("B1 CONFIRMED -> under a real evasion regime the score lens degrades while the "
             f"causal lens holds (causal mimicry AUC={fmt(causal['mimicry'])}, "
             f"dCausal={fmt(causal['delta'])} vs dScore={fmt(score_d)}).")
    else:
        v = ("B1 NOT SUPPORTED -> evasion occurred but the causal lens did not hold "
             "materially better than the score lens. Re-examine features / Loi B.")
    log(f"  => {v}")
    summary["verdict"] = v

    with open(os.path.join(out_dir, "b1_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    log("=" * 80)
    log(f"Saved: {out_dir}/b1_summary.json")


if __name__ == "__main__":
    main()

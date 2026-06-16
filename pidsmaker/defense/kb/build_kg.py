"""Assemble the cyRAG knowledge graph (offline, once per dataset).

Nodes (id prefixes): T:<id> technique, B:<key> behaviour, I:<id> indicator,
P:<process_key> benign profile. Edges: B-EXHIBITS->T, B-INDICATED_BY->I,
T-SUBTECHNIQUE_OF->T. Benign profiles are retrieved by process key (process_index).

Outputs under `<artifacts>/defense/kb/<dataset>/`: kb.json (graph + indices) and
embeddings.npy (aligned with kb["embed_ids"]; absent if no embedding backend).

LEAKAGE GUARD: profiles are mined ONLY from benign dates (train+val minus any attack
date); we assert this. Ground-truth files / attack-window nodes are never read here.
"""

import hashlib
import json
import os

import numpy as np

from pidsmaker.defense.kb import mitre
from pidsmaker.defense.kb.benign_profile import mine_benign_profiles
from pidsmaker.defense.kb.embedder import Embedder
from pidsmaker.utils.utils import log

EMBED_KINDS = ("technique", "behavior", "benign_profile")  # which node kinds get vectors


def kb_dir(cfg):
    return os.path.join(cfg._artifact_dir, "defense", "kb", cfg.dataset.name)


def _benign_dates(cfg):
    attack_dates = {tw[1][:10] for tw in cfg.dataset.attack_to_time_window}
    pool = list(cfg.dataset.train_dates) + list(cfg.dataset.val_dates)
    benign = [d for d in pool if d not in attack_dates]
    # Leakage guards (hard asserts).
    assert set(benign).isdisjoint(attack_dates), (
        f"LEAKAGE: benign dates {benign} intersect attack dates {attack_dates}")
    assert set(benign).issubset(set(pool)), "benign dates must come from train/val only"
    return benign


def _node_text(kind, attrs):
    if kind == "technique":
        return (f"{attrs['id']} {attrs['name']} [{', '.join(attrs.get('tactics', []))}]: "
                f"{attrs['description']} Detection: {attrs.get('detection_hint', '')}")
    if kind == "behavior":
        return f"Behaviour '{attrs['key']}': {attrs['description']}"
    if kind == "indicator":
        return (f"Indicator '{attrs['id']}' ({attrs['kind']}): {attrs['description']} "
                f"Patterns: {', '.join(attrs.get('patterns', []))}")
    if kind == "benign_profile":
        return attrs.get("summary", "")
    return ""


def _assemble_static(profiles):
    techniques = mitre.load_techniques()
    behaviors = mitre.load_behaviors()
    indicators = mitre.load_indicators()
    problems = mitre.validate_catalogue()
    assert not problems, f"KB catalogue inconsistent: {problems}"

    nodes = {}
    behavior_index = {}
    process_index = {}
    indicator_index = {}  # iid -> {patterns, kind}

    # NOTE: spread `**attrs` FIRST then set the structural "kind"/"text" so an intrinsic
    # field (e.g. an indicator's own "kind": "path") cannot clobber the node's kind.
    for tid, t in techniques.items():
        nid = f"T:{tid}"
        nodes[nid] = {**t, "kind": "technique", "text": _node_text("technique", t)}
    for bkey, b in behaviors.items():
        nid = f"B:{bkey}"
        attrs = {"key": bkey, **b}
        nodes[nid] = {**attrs, "kind": "behavior", "text": _node_text("behavior", attrs)}
        behavior_index[bkey] = nid
    for iid, ind in indicators.items():
        nid = f"I:{iid}"
        attrs = {"id": iid, **ind}
        nodes[nid] = {**attrs, "kind": "indicator", "text": _node_text("indicator", attrs)}
        indicator_index[iid] = {"node": nid, "kind": ind["kind"], "patterns": ind["patterns"]}
    for pk, prof in profiles.items():
        nid = f"P:{pk}"
        nodes[nid] = {**prof, "kind": "benign_profile", "text": _node_text("benign_profile", prof)}
        process_index[pk] = nid

    edges = []
    for bkey, b in behaviors.items():
        bid = f"B:{bkey}"
        for tid in b.get("techniques", []):
            if f"T:{tid}" in nodes:
                edges.append([bid, "EXHIBITS", f"T:{tid}"])
        for iid in b.get("indicators", []):
            if f"I:{iid}" in nodes:
                edges.append([bid, "INDICATED_BY", f"I:{iid}"])
    for tid in techniques:
        if "." in tid:
            parent = tid.split(".")[0]
            if f"T:{parent}" in nodes:
                edges.append([f"T:{tid}", "SUBTECHNIQUE_OF", f"T:{parent}"])

    kb = {
        "nodes": nodes,
        "edges": edges,
        "behavior_index": behavior_index,
        "process_index": process_index,
        "indicator_index": indicator_index,
        "embed_ids": [],
    }
    return kb


def _version(kb, benign_dates):
    h = hashlib.sha256()
    h.update(",".join(sorted(kb["nodes"].keys())).encode())
    h.update(",".join(sorted(benign_dates)).encode())
    return h.hexdigest()[:16]


def build_kg(cfg, embedder=None, force=False):
    """Build (and persist) the KB. Returns (kb_dict, embeddings_or_None)."""
    out_dir = kb_dir(cfg)
    kb_path = os.path.join(out_dir, "kb.json")
    emb_path = os.path.join(out_dir, "embeddings.npy")

    benign_dates = _benign_dates(cfg)
    profiles = mine_benign_profiles(cfg, benign_dates)
    kb = _assemble_static(profiles)
    kb["version"] = _version(kb, benign_dates)
    kb["benign_dates"] = benign_dates

    embeddings = None
    if embedder is None:
        embedder = Embedder(backend="auto")
    if embedder.available():
        embed_ids = [nid for nid, n in kb["nodes"].items() if n["kind"] in EMBED_KINDS]
        texts = [kb["nodes"][nid]["text"] for nid in embed_ids]
        embeddings = embedder.embed(texts)
        if embeddings is not None:
            kb["embed_ids"] = embed_ids
            kb["embed_backend"] = embedder.backend
            log(f"[defense.build_kg] embedded {len(embed_ids)} KB nodes ({embedder.backend})")

    os.makedirs(out_dir, exist_ok=True)
    with open(kb_path, "w") as f:
        json.dump(kb, f)
    if embeddings is not None:
        np.save(emb_path, embeddings)
    elif os.path.exists(emb_path):
        os.remove(emb_path)  # stale

    log(f"[defense.build_kg] KB saved -> {kb_path} "
        f"(nodes={len(kb['nodes'])}, edges={len(kb['edges'])}, "
        f"profiles={len(profiles)}, version={kb['version']})")
    return kb, embeddings


def load_kb(cfg, embedder=None, force=False):
    """Load the KB from disk, building it if missing or `force`. Returns (kb, embeddings)."""
    out_dir = kb_dir(cfg)
    kb_path = os.path.join(out_dir, "kb.json")
    emb_path = os.path.join(out_dir, "embeddings.npy")
    if force or not os.path.exists(kb_path):
        return build_kg(cfg, embedder=embedder, force=True)
    with open(kb_path, "r") as f:
        kb = json.load(f)
    embeddings = np.load(emb_path) if (kb.get("embed_ids") and os.path.exists(emb_path)) else None
    log(f"[defense.build_kg] KB loaded <- {kb_path} (nodes={len(kb['nodes'])}, "
        f"version={kb.get('version')}, embedded={'yes' if embeddings is not None else 'no'})")
    return kb, embeddings

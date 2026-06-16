"""Mine per-process *benign* behaviour profiles from the BENIGN train/val graphs.

These profiles are the environment-specific grounding the LLM lacks: "what does
process X normally do here". At adjudication time the candidate's observed behaviour
is contrasted against its benign profile (e.g. "nginx normally never executes /tmp
files nor connects outbound" -> the observed exec/outbound is anomalous).

Strict leakage rule: only graphs from benign dates are read here (the caller passes
benign dates and asserts they exclude attack/test-attack days). Ground-truth files
and attack-window nodes are never touched.
"""

import ipaddress
import os
import re
from collections import Counter, defaultdict

import torch

from pidsmaker.utils.utils import get_all_graphs_for_dates, log

MIN_INSTANCES = 2          # drop one-off processes (noise)
MAX_PROFILES = 3000        # cap KB size (most frequent kept)
TOP_ITEMS = 8              # top dirs/ports/children kept per profile

_IP_RE = re.compile(r"(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})")
_PORT_RE = re.compile(r"\b(\d{1,5})\b")


def _path_token(label):
    toks = (label or "").split()
    for tok in toks:
        if tok.startswith("/"):
            return tok
    return toks[0] if toks else ""


def process_key(label):
    """Stable identity for a process node (basename of its executable path)."""
    p = _path_token(label)
    if "/" in p:
        return p.rsplit("/", 1)[-1] or p
    return p


def file_dir(label):
    p = _path_token(label)
    if "/" in p:
        d = p.rsplit("/", 1)[0]
        return d or "/"
    return p


def _public_ip_in(text):
    for m in _IP_RE.findall(text or ""):
        try:
            ip = ipaddress.ip_address(m)
        except ValueError:
            continue
        if not (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast):
            return True
    return False


def _port_of(label):
    # netflow label is "<ip> <port>" (or just "<ip>" under some configs)
    toks = (label or "").split()
    for tok in reversed(toks):
        if tok.isdigit() and 0 < int(tok) <= 65535:
            return tok
    return None


def mine_benign_profiles(cfg, benign_dates):
    """Return {process_key: profile_dict} mined from benign-date graphs only."""
    graph_dir = cfg.transformation._graphs_dir
    paths = get_all_graphs_for_dates(graph_dir, benign_dates)
    log(f"[defense.benign_profile] mining {len(paths)} benign graph files over dates={benign_dates}")

    agg = defaultdict(lambda: {
        "paths": Counter(),
        "n_instances": 0,
        "dirs_written": Counter(),
        "dirs_read": Counter(),
        "child_procs": Counter(),
        "remote_ports": Counter(),
        "contacts_public": 0,
        "op_counts": Counter(),
    })
    seen_subject_nodes = set()

    for gp in paths:
        G = torch.load(gp, weights_only=False)
        ntype = {n: G.nodes[n].get("node_type") for n in G.nodes()}
        label = {n: G.nodes[n].get("label", "") for n in G.nodes()}

        # count distinct subject instances (per graph) for frequency
        for n, t in ntype.items():
            if t == "subject" and n not in seen_subject_nodes:
                seen_subject_nodes.add(n)
                pk = process_key(label.get(n, ""))
                if pk:
                    agg[pk]["n_instances"] += 1
                    agg[pk]["paths"][_path_token(label.get(n, ""))] += 1

        for u, v, d in G.edges(data=True):
            op = d.get("label")
            for s, o in ((u, v), (v, u)):  # attribute to whichever endpoint is a subject
                if ntype.get(s) != "subject":
                    continue
                pk = process_key(label.get(s, ""))
                if not pk:
                    continue
                rec = agg[pk]
                rec["op_counts"][op] += 1
                ot = ntype.get(o)
                if ot == "file":
                    if op in ("EVENT_WRITE",):
                        rec["dirs_written"][file_dir(label.get(o, ""))] += 1
                    elif op in ("EVENT_READ", "EVENT_OPEN"):
                        rec["dirs_read"][file_dir(label.get(o, ""))] += 1
                elif ot == "netflow":
                    port = _port_of(label.get(o, ""))
                    if port:
                        rec["remote_ports"][port] += 1
                    if _public_ip_in(label.get(o, "")):
                        rec["contacts_public"] += 1
                elif ot == "subject":
                    cpk = process_key(label.get(o, ""))
                    if cpk and cpk != pk:
                        rec["child_procs"][cpk] += 1

    # finalize: drop rare, cap, render summary
    profiles = {}
    ranked = sorted(agg.items(), key=lambda kv: kv[1]["n_instances"], reverse=True)
    for pk, rec in ranked:
        if rec["n_instances"] < MIN_INSTANCES:
            continue
        if len(profiles) >= MAX_PROFILES:
            break
        profiles[pk] = {
            "process_key": pk,
            "n_instances": rec["n_instances"],
            "example_paths": [p for p, _ in rec["paths"].most_common(3)],
            "dirs_written": [d for d, _ in rec["dirs_written"].most_common(TOP_ITEMS)],
            "dirs_read": [d for d, _ in rec["dirs_read"].most_common(TOP_ITEMS)],
            "child_procs": [c for c, _ in rec["child_procs"].most_common(TOP_ITEMS)],
            "remote_ports": [p for p, _ in rec["remote_ports"].most_common(TOP_ITEMS)],
            "contacts_public": int(rec["contacts_public"] > 0),
            "ops": [o for o, _ in rec["op_counts"].most_common()],
        }
        profiles[pk]["summary"] = _render(profiles[pk])

    log(f"[defense.benign_profile] built {len(profiles)} benign process profiles "
        f"(>= {MIN_INSTANCES} instances, cap {MAX_PROFILES})")
    return profiles


def _render(p):
    parts = [f"Benign profile of process '{p['process_key']}' "
             f"(paths: {', '.join(p['example_paths'])}; seen {p['n_instances']}x in benign data)."]
    if p["dirs_written"]:
        parts.append("Normally writes to: " + ", ".join(p["dirs_written"]) + ".")
    if p["dirs_read"]:
        parts.append("Normally reads from: " + ", ".join(p["dirs_read"]) + ".")
    if p["child_procs"]:
        parts.append("Normally spawns: " + ", ".join(p["child_procs"]) + ".")
    parts.append("Normally contacts outbound public IPs: "
                 + ("yes" if p["contacts_public"] else "no") + ".")
    if p["remote_ports"]:
        parts.append("Typical remote ports: " + ", ".join(p["remote_ports"]) + ".")
    if p["ops"]:
        parts.append("Typical operations: " + ", ".join(p["ops"]) + ".")
    return " ".join(parts)

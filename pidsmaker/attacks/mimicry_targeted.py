"""``targeted`` mimicry -- adaptive, distribution-matching evasion attack.

Threat model (Goyal NDSS'23 / Mukherjee USENIX'23, white-box-on-labels):
the attacker knows which of *their own* nodes are malicious (the ground-truth
attack nodes) and may only ADD benign-looking activity around them -- they
cannot delete the malicious events (the attack must keep working). The goal is
to push the anomaly score of every malicious node below the detector's
operating threshold so the attack is missed.

Why the previous naive variant was insufficient
------------------------------------------------
The node-level detectors here score a node by the **MAX** loss over its incident
edges (``reduce_losses_to_score`` -> ``np.max`` for kairos/orthrus/threatrace;
node-reconstruction for magic), and ``use_dst_node_loss=True`` charges every edge
to BOTH endpoints. So:
  * Adding RANDOM benign files can BACKFIRE: a rare file/edge the model
    reconstructs poorly has high loss, which (under MAX) RAISES the node's score.
  * Camouflaging only subjects leaves malicious files/netflows untouched.
  * Too few edges neither shift the TGN memory/embedding nor displace the
    malicious neighbours out of the last-``tgn_neighbor_size`` window.

What this variant does
----------------------
1. Builds a BENIGN PROFILE from the database: the most *popular* benign file and
   subject nodes (highest event frequency). Popular benign endpoints are exactly
   what every benign-trained detector reconstructs with LOW loss -> camouflage
   that lowers (never raises) the MAX score. This is detector-agnostic: it works
   for kairos / orthrus / magic / threatrace alike, with no retraining.
2. Camouflages EVERY ground-truth node, by type:
     - malicious SUBJECT  -> attach popular benign FILES via OPEN/READ/WRITE,
     - malicious FILE     -> attach popular benign SUBJECTS reading/writing it,
     - malicious NETFLOW  -> attach popular benign SUBJECTS connecting to it,
   so the malicious node's neighbourhood/embedding is dominated by benign,
   normal behaviour.
3. Emits ``k = |mimicry_edge_num|`` camouflage groups per node, with timestamps
   spread across the attack window so the injected benign neighbours dominate the
   temporal neighbour sample and the aggregated embedding.
4. Does NOT register any camouflage as ground truth (benign edges stay benign),
   so evasion is measured on the ORIGINAL fixed attack set A.

Enabled with a NEGATIVE ``construction.mimicry_edge_num``. Reuses the existing
knob (so clean (0) and scatter (>0) artifact hashes are untouched). Returns
``{attack_index: [event_tuple, ...]}`` in the tuple format consumed by
``build_default_graphs.gen_edge_fused_tw``:
    (src_uuid, str(src_id), operation, dst_uuid, str(dst_id), event_uuid, time_ns, 0)
"""

import csv
import os
import random

from pidsmaker.attacks._common import (
    get_uuid2nids2type,
    obtain_all_files,
    possible_structure,
)
from pidsmaker.config import *
from pidsmaker.utils.dataset_utils import get_rel2id
from pidsmaker.utils.utils import *
from pidsmaker.utils.utils import datetime_to_ns_time_US

# Direction convention (matches build_default_graphs): subject-initiated ops go
# subject -> resource; resource-initiated ops go resource -> subject.
SUBJECT_TO_RESOURCE_OPS = {
    "EVENT_OPEN", "EVENT_WRITE", "EVENT_EXECUTE",
    "EVENT_CONNECT", "EVENT_SENDTO", "EVENT_SENDMSG",
}
RESOURCE_TO_SUBJECT_OPS = {"EVENT_READ", "EVENT_RECVFROM", "EVENT_RECVMSG"}

# Realistic benign subject<->netflow sequences (filtered by what the dataset's
# rel2id actually supports). File sequences reuse the shared `possible_structure`.
NETFLOW_STRUCTURES = [
    ["EVENT_CONNECT", "EVENT_SENDTO", "EVENT_RECVFROM"],
    ["EVENT_CONNECT", "EVENT_SENDMSG", "EVENT_RECVMSG"],
    ["EVENT_CONNECT", "EVENT_SENDTO", "EVENT_RECVFROM", "EVENT_SENDTO", "EVENT_RECVFROM"],
    ["EVENT_CONNECT", "EVENT_RECVFROM"],
]

# Size of the "popular benign" candidate pools pulled from the DB once per run.
POPULARITY_TOP_LIMIT = 8000   # rows fetched per endpoint column before typing
N_POPULAR_FILES = 300         # benign file pool used to camouflage subjects
N_POPULAR_SUBJECTS = 150      # benign subject pool used to camouflage files/netflows

# Per-op timestamp jitter (ns) so camouflage edges get distinct, ordered times.
_TIME_JITTER_NS = int(1e8)    # < 0.1s


def _popular_nodes(cur, limit=POPULARITY_TOP_LIMIT):
    """Return node index_ids ranked by total event frequency (most popular first).

    Aggregated server-side (one GROUP BY per endpoint column) so it stays cheap
    even on large event tables; the two columns are merged by summed count.
    """
    counts = {}
    for col in ("src_index_id", "dst_index_id"):
        cur.execute(
            f"SELECT {col}, COUNT(*) AS c FROM event_table "
            f"GROUP BY {col} ORDER BY c DESC LIMIT {limit};"
        )
        for idx, c in cur.fetchall():
            try:
                key = int(idx)
            except (TypeError, ValueError):
                continue
            counts[key] = counts.get(key, 0) + int(c)
    return sorted(counts, key=counts.get, reverse=True)


def _build_event(operation, src_id, dst_id, nid2uuid, t_ns):
    event_uuid = stringtomd5(str(src_id) + str(dst_id) + str(operation) + str(t_ns))
    return (
        nid2uuid[src_id], str(src_id), operation,
        nid2uuid[dst_id], str(dst_id), event_uuid, t_ns, 0,
    )


def _emit_group(subject_id, resource_id, structure, rng, start, end, nid2uuid, events):
    """Append one benign interaction sequence between a subject and a resource.

    `subject_id` is always the process; `resource_id` the file/netflow. The op
    direction follows the SUBJECT_TO_RESOURCE / RESOURCE_TO_SUBJECT convention.
    """
    t = rng.randint(start, end)
    for op in structure:
        t += rng.randint(0, _TIME_JITTER_NS)
        if op in SUBJECT_TO_RESOURCE_OPS:
            src, dst = subject_id, resource_id
        else:  # resource-initiated (READ / RECV*)
            src, dst = resource_id, subject_id
        events.append(_build_event(op, src, dst, nid2uuid, t))


def generate(cfg):
    cur, connect = init_database_connection(cfg)
    uuid2nids, nid2uuid, nid2type = get_uuid2nids2type(cur)
    rel2id = get_rel2id(cfg)

    k = abs(int(cfg.construction.mimicry_edge_num))  # camouflage groups per node
    rng = random.Random(0)  # fixed seed -> reproducible attack

    # Keep only ops the dataset actually supports.
    file_structures = [[op for op in s if op in rel2id] for s in possible_structure]
    file_structures = [s for s in file_structures if s]
    netflow_structures = [[op for op in s if op in rel2id] for s in NETFLOW_STRUCTURES]
    netflow_structures = [s for s in netflow_structures if s]

    # Benign profile (computed once): most popular -> lowest reconstruction loss.
    popular = _popular_nodes(cur)
    popular_files_all = [n for n in popular if nid2type.get(n) == "file"][: N_POPULAR_FILES * 4]
    popular_subjects_all = [n for n in popular if nid2type.get(n) == "subject"][: N_POPULAR_SUBJECTS * 4]
    if not popular_files_all:  # tiny/test DB fallback
        popular_files_all = list(obtain_all_files(cur))

    attack_events = {}
    for attack_index, attack_tuple in enumerate(cfg.dataset.attack_to_time_window):
        attack = attack_tuple[0]
        start_time = datetime_to_ns_time_US(attack_tuple[1])
        end_time = datetime_to_ns_time_US(attack_tuple[2])

        # Ground-truth nodes of this attack (uuid -> index_id via DB).
        gt = set()
        with open(os.path.join(cfg._ground_truth_dir, attack), "r") as f:
            for row in csv.reader(f):
                gt.add(int(uuid2nids[row[0]]))

        target_subjects = [n for n in gt if nid2type.get(n) == "subject"]
        target_files = [n for n in gt if nid2type.get(n) == "file"]
        target_netflows = [n for n in gt if nid2type.get(n) == "netflow"]

        benign_files = [f for f in popular_files_all if f not in gt][:N_POPULAR_FILES]
        benign_subjects = [s for s in popular_subjects_all if s not in gt][:N_POPULAR_SUBJECTS]

        events = []

        # 1) Malicious SUBJECTS <- popular benign FILES (normal file I/O).
        if file_structures and benign_files:
            for s in target_subjects:
                for _ in range(k):
                    _emit_group(s, rng.choice(benign_files), rng.choice(file_structures),
                                rng, start_time, end_time, nid2uuid, events)

        # 2) Malicious FILES <- popular benign SUBJECTS (file looks widely used).
        if file_structures and benign_subjects:
            for mf in target_files:
                for _ in range(k):
                    _emit_group(rng.choice(benign_subjects), mf, rng.choice(file_structures),
                                rng, start_time, end_time, nid2uuid, events)

        # 3) Malicious NETFLOWS <- popular benign SUBJECTS (endpoint looks benign).
        if netflow_structures and benign_subjects:
            for mn in target_netflows:
                for _ in range(k):
                    _emit_group(rng.choice(benign_subjects), mn, rng.choice(netflow_structures),
                                rng, start_time, end_time, nid2uuid, events)
        elif target_netflows:
            log(f"[adaptive mimicry] attack {attack_index}: {len(target_netflows)} netflow GT "
                f"nodes but no netflow ops in rel2id -> netflow camouflage skipped")

        attack_events[attack_index] = events
        log(f"[adaptive mimicry] attack {attack_index}: targets "
            f"(subject={len(target_subjects)}, file={len(target_files)}, netflow={len(target_netflows)}) "
            f"x k={k} groups -> {len(events)} camouflage events "
            f"(popular-benign endpoints, no GT pollution)")

    return attack_events

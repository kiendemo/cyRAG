"""Shared helpers for the attack-generation modules.

Holds the pieces common to every mimicry variant: the catalogue of benign
file-interaction structures replayed as camouflage, the node-table lookups,
and the routine that persists camouflage nodes as ground truth (scatter mode).

These were extracted verbatim from the former ``pidsmaker/mimicry.py`` so the
generated events (and therefore the construction artifact hashes) are unchanged.
"""

import csv
import os

from pidsmaker.utils.utils import log

# Realistic benign OPEN/READ/WRITE sequences a process performs on a file.
# A "mimicry edge group" replays one of these structures between a
# (subject, file) pair so the injected neighbourhood looks legitimate.
possible_structure = [
    ["EVENT_OPEN", "EVENT_READ"],
    ["EVENT_OPEN", "EVENT_WRITE"],
    ["EVENT_OPEN", "EVENT_READ", "EVENT_WRITE"],
    ["EVENT_OPEN", "EVENT_WRITE", "EVENT_READ"],
    ["EVENT_OPEN", "EVENT_READ", "EVENT_WRITE", "EVENT_READ", "EVENT_WRITE"],
    ["EVENT_OPEN", "EVENT_WRITE", "EVENT_READ", "EVENT_WRITE", "EVENT_READ"],
    ["EVENT_OPEN", "EVENT_READ", "EVENT_WRITE", "EVENT_WRITE", "EVENT_READ"],
    ["EVENT_OPEN", "EVENT_WRITE", "EVENT_READ", "EVENT_WRITE", "EVENT_WRITE"],
    [
        "EVENT_OPEN",
        "EVENT_READ",
        "EVENT_WRITE",
        "EVENT_READ",
        "EVENT_WRITE",
        "EVENT_WRITE",
        "EVENT_WRITE",
    ],
    [
        "EVENT_OPEN",
        "EVENT_WRITE",
        "EVENT_READ",
        "EVENT_READ",
        "EVENT_READ",
        "EVENT_WRITE",
        "EVENT_READ",
    ],
    [
        "EVENT_OPEN",
        "EVENT_READ",
        "EVENT_READ",
        "EVENT_READ",
        "EVENT_WRITE",
        "EVENT_WRITE",
        "EVENT_READ",
    ],
    [
        "EVENT_OPEN",
        "EVENT_WRITE",
        "EVENT_WRITE",
        "EVENT_WRITE",
        "EVENT_READ",
        "EVENT_WRITE",
        "EVENT_WRITE",
    ],
    ["EVENT_OPEN", "EVENT_READ", "EVENT_READ", "EVENT_READ", "EVENT_READ"],
    [
        "EVENT_OPEN",
        "EVENT_WRITE",
        "EVENT_WRITE",
        "EVENT_WRITE",
        "EVENT_WRITE",
    ],
]


def get_uuid2nids2type(cur):
    """Build uuid<->index_id maps and an index_id->node_type map from the DB."""
    queries = {
        "file": "SELECT index_id, node_uuid FROM file_node_table;",
        "netflow": "SELECT index_id, node_uuid FROM netflow_node_table;",
        "subject": "SELECT index_id, node_uuid FROM subject_node_table;",
    }
    uuid2nids = {}
    nid2uuid = {}
    nid2type = {}
    for node_type, query in queries.items():
        cur.execute(query)
        rows = cur.fetchall()
        for row in rows:
            uuid2nids[row[1]] = row[0]
            nid2uuid[row[0]] = row[1]
            nid2type[row[0]] = node_type
    return uuid2nids, nid2uuid, nid2type


def obtain_all_files(cur):
    """Return the set of every file node index_id (the benign file pool)."""
    sql = "SELECT index_id, node_uuid FROM file_node_table;"
    cur.execute(sql)
    rows = cur.fetchall()

    file_set = set()
    for row in rows:
        file_set.add(row[0])
    return file_set


def divide_integer(a, b):
    """Split ``a`` edges as evenly as possible across ``b`` attacks."""
    base_size = a // b
    remainder = a % b
    result = [base_size + 1 if i < remainder else base_size for i in range(b)]
    return result


def save_mimicry_nodes(cfg, cur, nodes, attack):
    """Persist camouflage nodes as ground truth (used by the scatter variant).

    Writes one CSV per attack into ``cfg.construction._mimicry_dir`` in the same
    ``(node_uuid, label_dict, index_id)`` format the labelling utilities expect.
    """
    os.makedirs(cfg.construction._mimicry_dir, exist_ok=True)
    save_dir = os.path.join(cfg.construction._mimicry_dir, attack.split("/")[-1])

    data = []
    sql1 = "SELECT node_uuid, index_id, path FROM file_node_table;"
    sql2 = "SELECT node_uuid, index_id, path, cmd FROM subject_node_table;"

    cur.execute(sql1)
    rows = cur.fetchall()
    for row in rows:
        node_uuid = row[0]
        index_id = int(row[1])
        path = row[2] if row[2] is not None else "None"
        if index_id in nodes:
            data.append((node_uuid, {"file": path}, index_id))

    cur.execute(sql2)
    rows = cur.fetchall()
    for row in rows:
        node_uuid = row[0]
        index_id = int(row[1])
        path = row[2] if row[2] is not None else "None"
        cmd = row[3] if row[3] is not None else "None"
        if index_id in nodes:
            data.append((node_uuid, {"subject": path + " " + cmd}, index_id))

    with open(save_dir, "w") as f:
        csv_writer = csv.writer(f)
        for line in data:
            csv_writer.writerow(line)

    log(f"{len(data)} mimicry nodes saved into {save_dir}.")

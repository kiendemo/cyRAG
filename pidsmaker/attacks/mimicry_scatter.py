"""``scatter`` mimicry -- data-augmentation flavour (upstream PIDSMaker behaviour).

Sprays ``mimicry_edge_num`` benign OPEN/READ/WRITE edge-groups over RANDOM
descendants of each attack, then registers the touched nodes as malicious
ground truth (:func:`save_mimicry_nodes`). Enabled with a POSITIVE
``construction.mimicry_edge_num``.

The algorithm is preserved verbatim from the former ``pidsmaker/mimicry.py``
so existing artifact hashes and results stay identical; only the dispatch on
the sign of ``mimicry_edge_num`` was lifted out (see :mod:`pidsmaker.attacks`).

Returns ``{attack_index: [event_tuple, ...]}`` where each event matches the
tuple format consumed by ``build_default_graphs.gen_edge_fused_tw``:
    (src_uuid, str(src_id), operation, dst_uuid, str(dst_id), event_uuid, time_ns, 0)
"""

import csv
import os
import random
from collections import defaultdict

import networkx as nx

from pidsmaker.attacks._common import (
    divide_integer,
    get_uuid2nids2type,
    obtain_all_files,
    possible_structure,
    save_mimicry_nodes,
)
from pidsmaker.config import *
from pidsmaker.utils.dataset_utils import get_rel2id
from pidsmaker.utils.utils import *
from pidsmaker.utils.utils import datetime_to_ns_time_US


def generate(cfg):
    cur, connect = init_database_connection(cfg)
    uuid2nids, nid2uuid, nid2type = get_uuid2nids2type(cur)

    rel2id = get_rel2id(cfg)

    mimicry_edge_num = cfg.construction.mimicry_edge_num
    attack_num = len(cfg.dataset.ground_truth_relative_path)
    num_each_att = divide_integer(mimicry_edge_num, attack_num)

    attack_index = 0
    attack_GPs = {}
    attack_mimicry_events = {}
    for attack_tuple in cfg.dataset.attack_to_time_window:
        attack = attack_tuple[0]
        start_time = datetime_to_ns_time_US(attack_tuple[1])
        end_time = datetime_to_ns_time_US(attack_tuple[2])

        # Obtain mimicry-connected nodes as new malicious nodes
        mimicry_GPs = set()

        # Find attack root and descendant process
        ground_truth_nids = []
        with open(os.path.join(cfg._ground_truth_dir, attack), "r") as f:
            reader = csv.reader(f)
            for row in reader:
                node_uuid, node_labels, _ = row[0], row[1], row[2]
                node_id = uuid2nids[node_uuid]
                ground_truth_nids.append(int(node_id))

        attack_GPs[attack] = set(ground_truth_nids)

        # Create graph and obtain root nodes
        rows = get_events_between_GPs(cur, start_time, end_time, ground_truth_nids)

        edges = []
        for row in rows:
            src_id = row[1]
            operation = row[2]
            dst_id = row[4]
            t = int(row[6])
            if operation in rel2id:
                edges.append((str(src_id), str(dst_id), int(t)))

        dag_between_GPs, _ = generate_DAG(edges)
        root_nodes = set(
            [node for node, in_degree in dag_between_GPs.in_degree() if in_degree == 0]
        )

        # create graph and obtain all descendants
        rows = get_events_between_time_range(cur, start_time, end_time)
        edges = []
        process2times = defaultdict(list)
        for row in rows:
            src_id = row[1]
            operation = row[2]
            dst_id = row[4]
            t = int(row[6])
            if operation in rel2id:
                edges.append((str(src_id), str(dst_id), int(t)))

            if nid2type[int(src_id)] == "subject":
                process2times[src_id].append(t)
            if nid2type[int(dst_id)] == "subject":
                process2times[dst_id].append(t)

        dag_of_attack, node_version = generate_DAG(edges)

        all_descendants = set()
        for root in root_nodes:
            descendants = nx.descendants(dag_of_attack, root)
            desc = set([v.split("-")[0] for v in descendants])
            all_descendants |= desc
        all_descendants |= set([v.split("-")[0] for v in root_nodes])

        possible_process = set()
        for nid in all_descendants:
            if nid2type[int(nid)] == "subject":
                possible_process.add(nid)

        possible_file = obtain_all_files(cur)

        possible_process = list(possible_process)
        possible_file = list(possible_file)

        # Generate mimicry events
        mimicry_events = []
        events_needed = num_each_att[attack_index]
        while len(mimicry_events) < events_needed:
            random_subject = random.choice(possible_process)
            random_file = random.choice(possible_file)
            random_time = random.choice(process2times[random_subject])
            random_structure = random.choice(possible_structure)

            mimicry_GPs.add(int(random_subject))
            mimicry_GPs.add(int(random_file))

            current_time = int(random_time)

            for ope in random_structure:
                time_bias = random.randint(0, int(3 * 1e9))
                event_time = current_time + time_bias
                current_time = event_time
                event_uuid = stringtomd5(str(random_subject) + str(random_file) + str(current_time))
                if ope == "EVENT_OPEN" or ope == "EVENT_WRITE":
                    event = (
                        nid2uuid[int(random_subject)],
                        str(random_subject),
                        ope,
                        nid2uuid[int(random_file)],
                        str(random_file),
                        event_uuid,
                        event_time,
                        0,
                    )
                elif ope == "EVENT_READ":
                    event = (
                        nid2uuid[int(random_file)],
                        str(random_file),
                        ope,
                        nid2uuid[int(random_subject)],
                        str(random_subject),
                        event_uuid,
                        event_time,
                        0,
                    )
                else:
                    log(f"Undefined event type {ope}")

                mimicry_events.append(event)

        save_mimicry_nodes(cfg, cur, mimicry_GPs, attack)

        attack_mimicry_events[attack_index] = mimicry_events
        log(f"For attack {attack_index}, {len(mimicry_events)} mimicry events are generated")
        attack_index += 1

    return attack_mimicry_events

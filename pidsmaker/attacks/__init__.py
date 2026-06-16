"""Standalone adversarial-attack module for PIDSMaker.

Currently implements the *mimicry* attack family against provenance-based
intrusion detectors. The attack is selected purely through configuration
(``construction.mimicry_edge_num``) and is therefore **detector-agnostic**: the
exact same setting works for kairos / orthrus / magic / threatrace / ... because
the camouflage is injected at graph-construction time, upstream of any detector.

Modes (driven by the sign of ``construction.mimicry_edge_num``)::

    0   -> no attack
    > 0 -> `scatter`   (data-augmentation flavour; decoys registered as GT)
    < 0 -> `targeted`  (evasion flavour; benign camouflage, NO GT pollution)

Public API
----------
``generate_attack_edges(cfg)`` -> ``{attack_index: [event_tuple, ...]}``
    The returned events are merged into the time-window graphs by
    ``build_default_graphs.gen_edge_fused_tw``. Each event is the 8-tuple::

        (src_uuid, str(src_id), operation, dst_uuid, str(dst_id), event_uuid, time_ns, 0)

To add a new attack, drop a ``<name>.py`` exposing ``generate(cfg)`` in this
package and register it in :data:`ATTACK_METHODS` / :func:`select_attack_method`.

Evaluation of how well an attack evades a detector lives in
:mod:`pidsmaker.attacks.evaluate` (run as ``python -m pidsmaker.attacks.evaluate``).
"""

from collections import defaultdict

from pidsmaker.attacks import mimicry_scatter, mimicry_targeted

# name -> generator(cfg) -> {attack_index: [event_tuple, ...]}
ATTACK_METHODS = {
    "scatter": mimicry_scatter.generate,
    "targeted": mimicry_targeted.generate,
}


def select_attack_method(cfg):
    """Return the active attack method name, or ``None`` when the attack is off.

    The sign of ``construction.mimicry_edge_num`` selects the variant so the
    legacy single-knob interface (and its artifact hashes) is preserved.
    """
    n = cfg.construction.mimicry_edge_num
    if n is None or n == 0:
        return None
    return "targeted" if n < 0 else "scatter"


def generate_attack_edges(cfg):
    """Generate camouflage events for the configured attack.

    Returns an empty mapping when the attack is disabled so callers can merge
    the result unconditionally.
    """
    method = select_attack_method(cfg)
    if method is None:
        return defaultdict(list)
    return ATTACK_METHODS[method](cfg)


# --- Backward-compatible aliases -------------------------------------------- #
# The pre-refactor API lived in ``pidsmaker/mimicry.py``; keep the old names
# importable so external scripts / notebooks do not break.
def gen_mimicry_edges(cfg):
    return generate_attack_edges(cfg)


gen_targeted_mimicry_edges = mimicry_targeted.generate

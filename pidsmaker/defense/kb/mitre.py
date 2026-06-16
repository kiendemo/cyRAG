"""Loaders for the static, generic knowledge in `data/` (MITRE subset, behaviours,
indicators). No dataset- or test-specific content lives here."""

import json
import os

_DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def _load_json(name):
    with open(os.path.join(_DATA_DIR, name), "r") as f:
        return json.load(f)


def load_techniques():
    """Return {technique_id: {id, name, tactics, description, detection_hint}}."""
    return {t["id"]: t for t in _load_json("mitre_subset.json")["techniques"]}


def load_behaviors():
    """Return {behavior_key: {description, techniques:[id], indicators:[id]}}."""
    return _load_json("behaviors.json")["behaviors"]


def load_indicators():
    """Return {indicator_id: {kind, patterns:[str], description}}."""
    return _load_json("indicators.json")["indicators"]


def validate_catalogue():
    """Cross-check that behaviours reference existing techniques/indicators.

    Returns a list of human-readable problems (empty = OK). Used at KB build time.
    """
    techniques = load_techniques()
    behaviors = load_behaviors()
    indicators = load_indicators()
    problems = []
    for bkey, b in behaviors.items():
        for tid in b.get("techniques", []):
            if tid not in techniques:
                problems.append(f"behavior '{bkey}' references unknown technique '{tid}'")
        for iid in b.get("indicators", []):
            if iid not in indicators:
                problems.append(f"behavior '{bkey}' references unknown indicator '{iid}'")
    return problems

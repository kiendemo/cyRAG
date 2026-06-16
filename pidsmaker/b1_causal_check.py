"""Backward-compatibility shim.

The mimicry-attack evasion evaluator (the "B1 causal check") now lives in
:mod:`pidsmaker.attacks.evaluate`. Prefer running it as
``python -m pidsmaker.attacks.evaluate <model> <dataset> ...``.
This shim keeps ``python -m pidsmaker.b1_causal_check`` working.
"""

from pidsmaker.attacks.evaluate import main  # noqa: F401

if __name__ == "__main__":
    main()

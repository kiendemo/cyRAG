"""LLM adjudication via Gemini on Vertex AI, authenticated with Application Default
Credentials (ADC).

Uses the unified `google-genai` SDK in Vertex mode: `genai.Client(vertexai=True, ...)`
picks up ADC automatically (no API key in code). The LLM is given ONLY the provenance
evidence + retrieved knowledge + the detector score — never the ground-truth label.

Resilience: disk-cached verdicts (keyed by model + KB version + prompt), bounded
retries on transient errors, and *safe degradation* — `adjudicate` returns None when
the LLM is unavailable so the caller can fall back to the causal/motif score and the
pipeline still completes end-to-end.
"""

import hashlib
import json
import os
import time

from pidsmaker.utils.utils import log

SYSTEM_INSTRUCTION = (
    "You are a senior threat-hunting analyst specialising in OS provenance graphs "
    "(processes, files, network flows and the system-call events between them). "
    "You are given the provenance subgraph around ONE node, the node's known BENIGN "
    "behaviour profile for this host (if any), matched attack behaviours, candidate "
    "MITRE ATT&CK techniques, and the base detector's anomaly score. An adversary may "
    "have added benign-looking activity around a malicious node to hide it (a mimicry "
    "attack); such camouflage CANNOT change the deep multi-hop causal structure, so "
    "weigh the causal motifs and the contrast with the benign profile more than raw "
    "edge counts. Decide whether the node is part of an attack. Be precise and "
    "evidence-driven; do not invent facts not present in the evidence."
)

# OpenAPI-style schema (google-genai accepts uppercase-typed dicts for response_schema).
RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "label": {"type": "STRING", "enum": ["malicious", "benign"]},
        "confidence": {"type": "NUMBER"},
        "mapped_technique": {"type": "STRING"},
        "contradicted_benign_profile": {"type": "BOOLEAN"},
        "key_evidence": {"type": "ARRAY", "items": {"type": "STRING"}},
        "rationale": {"type": "STRING"},
    },
    "required": ["label", "confidence", "rationale"],
}

_TRANSIENT = ("429", "500", "503", "deadline", "timeout", "unavailable", "resource exhausted")


def build_prompt(ctx, evidence_text):
    """Assemble the user prompt. NEVER includes ctx.y_true."""
    score = "n/a" if ctx.detector_score is None else f"{ctx.detector_score:.4f}"
    flagged = "yes" if ctx.y_hat == 1 else "no"
    return (
        "## PROVENANCE EVIDENCE (subgraph around the node under review)\n"
        f"{ctx.summary}\n\n"
        f"{evidence_text}\n\n"
        "## BASE DETECTOR\n"
        f"anomaly_score={score} (higher = more anomalous); flagged_by_detector={flagged}\n\n"
        "## TASK\n"
        "Decide whether this node is part of an attack (label=malicious) or benign. "
        "If the observed behaviour contradicts the node's benign profile or matches an "
        "attack behaviour/technique, lean malicious even if the detector score is low "
        "(the attacker may have suppressed it). Return JSON with: label, confidence "
        "(0-1), mapped_technique (best MITRE id or empty), contradicted_benign_profile "
        "(bool), key_evidence (list of short strings quoting the evidence), rationale."
    )


class LLMClient:
    def __init__(self, model, project=None, location=None, cache_dir=None,
                 kb_version="", temperature=0.0, max_retries=3, retry_base_s=2.0):
        self.model = model
        self.kb_version = kb_version
        self.temperature = temperature
        self.max_retries = max_retries
        self.retry_base_s = retry_base_s
        self.cache_dir = cache_dir
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
        self._client = None
        self._types = None
        self._project = project or os.environ.get("GOOGLE_CLOUD_PROJECT")
        self._location = location or os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")
        self._init_client()

    def _init_client(self):
        try:
            from google import genai
            from google.genai import types

            self._client = genai.Client(
                vertexai=True, project=self._project, location=self._location
            )
            self._types = types
            log(f"[defense.llm] Gemini ready (Vertex+ADC) model={self.model} "
                f"project={self._project} location={self._location}")
        except Exception as e:
            log(f"[defense.llm] Gemini unavailable ({e}) -> LLM adjudication will degrade "
                f"to the causal/motif fallback")

    def available(self):
        return self._client is not None

    # --- cache ------------------------------------------------------------ #
    def _cache_key(self, prompt):
        h = hashlib.sha256()
        h.update(self.model.encode())
        h.update(self.kb_version.encode())
        h.update(prompt.encode())
        return h.hexdigest()

    def _cache_get(self, key):
        if not self.cache_dir:
            return None
        p = os.path.join(self.cache_dir, key + ".json")
        if os.path.exists(p):
            try:
                with open(p, "r") as f:
                    return json.load(f)
            except Exception:
                return None
        return None

    def _cache_put(self, key, verdict):
        if not self.cache_dir:
            return
        try:
            with open(os.path.join(self.cache_dir, key + ".json"), "w") as f:
                json.dump(verdict, f)
        except Exception as e:
            log(f"[defense.llm] cache write failed ({e})")

    # --- generation ------------------------------------------------------- #
    def _config(self, with_schema):
        kw = dict(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=self.temperature,
            response_mime_type="application/json",
        )
        if with_schema:
            kw["response_schema"] = RESPONSE_SCHEMA
        return self._types.GenerateContentConfig(**kw)

    def _call(self, prompt):
        """One generation call; tries with schema then without. Returns raw text or raises."""
        for with_schema in (True, False):
            try:
                resp = self._client.models.generate_content(
                    model=self.model, contents=prompt, config=self._config(with_schema)
                )
                return resp.text
            except Exception as e:
                if with_schema:  # schema rejected by SDK/model -> retry schemaless
                    log(f"[defense.llm] schema mode failed ({e}); retrying schemaless")
                    continue
                raise

    def adjudicate(self, ctx, evidence_text):
        """Return a normalized verdict dict, or None if the LLM is unavailable/failed."""
        if not self.available():
            return None
        prompt = build_prompt(ctx, evidence_text)
        key = self._cache_key(prompt)
        cached = self._cache_get(key)
        if cached is not None:
            return cached

        last_err = None
        for attempt in range(self.max_retries):
            try:
                text = self._call(prompt)
                verdict = _parse_verdict(text)
                if verdict is not None:
                    self._cache_put(key, verdict)
                    return verdict
                last_err = f"unparseable response: {text[:200]!r}"
            except Exception as e:
                last_err = str(e)
                if not any(t in last_err.lower() for t in _TRANSIENT):
                    break  # non-transient -> stop retrying
            time.sleep(self.retry_base_s * (2 ** attempt))
        log(f"[defense.llm] adjudication failed for node {ctx.node_id} ({last_err}) -> degrade")
        return None

    def smoke_test(self):
        """Tiny call to verify ADC/auth works in the current environment."""
        if not self.available():
            return False, "client unavailable (check google-genai install + ADC + project/location)"
        try:
            resp = self._client.models.generate_content(
                model=self.model, contents="Reply with the single word: ok",
                config=self._types.GenerateContentConfig(temperature=0),
            )
            return True, (resp.text or "").strip()
        except Exception as e:
            return False, str(e)


def _parse_verdict(text):
    """Robustly parse the model's JSON verdict; normalize fields. None on failure."""
    if not text:
        return None
    s = text.strip()
    if s.startswith("```"):  # strip code fences
        s = s.strip("`")
        s = s[s.find("{"):]
    start, end = s.find("{"), s.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        obj = json.loads(s[start : end + 1])
    except Exception:
        return None
    label = str(obj.get("label", "")).lower()
    if label not in ("malicious", "benign"):
        return None
    try:
        conf = float(obj.get("confidence", 0.0))
    except (TypeError, ValueError):
        conf = 0.0
    conf = max(0.0, min(1.0, conf))
    return {
        "label": label,
        "confidence": conf,
        "mapped_technique": str(obj.get("mapped_technique", "")),
        "contradicted_benign_profile": bool(obj.get("contradicted_benign_profile", False)),
        "key_evidence": list(obj.get("key_evidence", []))[:10],
        "rationale": str(obj.get("rationale", "")),
    }

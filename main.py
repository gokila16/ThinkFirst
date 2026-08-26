"""
ThinkFirst – FastAPI backend.

Architecture:
- Calibration: pure Python rules (deterministic, no LLM needed)
- Scoring:     heuristic Python fallback when agent call fails
- Socratic:    single LLM call via Orchestrate chat API
- State:       local JSON files (no database)
"""

import json
import logging
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

load_dotenv()
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("thinkfirst")

# ── Credentials ─────────────────────────────────────────────────────────────
WO_INSTANCE      = os.getenv("WO_INSTANCE", "").rstrip("/")
WO_API_KEY       = os.getenv("WO_API_KEY", "")
WX_PROJECT_ID    = os.getenv("WX_PROJECT_ID", "")
OPENAI_API_KEY   = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

_base_match = re.match(r"(https?://[^/]+)", WO_INSTANCE)
_WO_BASE    = _base_match.group(1) if _base_match else WO_INSTANCE
_WO_INST_ID = (
    WO_INSTANCE.split("/instances/")[1].split("/")[0]
    if "/instances/" in WO_INSTANCE else ""
)

# ── watsonx.ai direct endpoint ───────────────────────────────────────────────
# Use WATSONX_URL from .env if set, otherwise infer from the Orchestrate URL.
_wx_url_env = os.getenv("WATSONX_URL", "").rstrip("/")
if _wx_url_env:
    WX_AI_URL = _wx_url_env
else:
    _region_match = re.search(r"api\.([a-z\-]+)\.watson-orchestrate", WO_INSTANCE)
    _WX_REGION    = _region_match.group(1) if _region_match else "us-south"
    WX_AI_URL     = f"https://{_WX_REGION}.ml.cloud.ibm.com"
WX_CHAT_ENDPOINT = f"{WX_AI_URL}/ml/v1/text/chat?version=2023-05-29"
WX_MODEL_ID      = "ibm/granite-3-8b-instruct"

# Orchestrate chat endpoint candidates (kept for debug/future use)
_ENDPOINT_CANDIDATES = [
    f"{_WO_BASE}/v1/chat",
    f"{WO_INSTANCE}/v1/chat",
    f"{_WO_BASE}/v2/chat",
    f"{WO_INSTANCE}/v2/chat",
]
_working_endpoint: str | None   = None
_working_body_field: str        = "agent"

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

# ── App ──────────────────────────────────────────────────────────────────────
app = FastAPI(title="ThinkFirst", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Pydantic models ──────────────────────────────────────────────────────────
class StartRequest(BaseModel):
    topic: str
    baseline_familiarity: str = "medium"


class RespondRequest(BaseModel):
    session_id: str
    response: str


# ── IAM token cache ──────────────────────────────────────────────────────────
_iam_cache: dict[str, Any] = {"token": None, "expires_at": 0.0}


def _get_bearer_token() -> str:
    """Exchange IBM Cloud API key for an IAM OAuth2 access token (cached)."""
    now = time.time()
    if _iam_cache["token"] and now < _iam_cache["expires_at"] - 60:
        return _iam_cache["token"]
    try:
        r = requests.post(
            "https://iam.cloud.ibm.com/identity/token",
            data={"grant_type": "urn:ibm:params:oauth:grant-type:apikey",
                  "apikey": WO_API_KEY},
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=30,
        )
        r.raise_for_status()
        data = r.json()
        _iam_cache["token"] = data["access_token"]
        _iam_cache["expires_at"] = now + float(data.get("expires_in", 3600))
        log.info("IAM token obtained (expires in %ds)", data.get("expires_in", 3600))
        return _iam_cache["token"]
    except Exception as exc:
        log.error("IAM token exchange failed: %s", exc)
        return WO_API_KEY   # fallback — will 401, but produces a clear log


# ── Session state helpers ────────────────────────────────────────────────────
def _session_path(sid: str) -> Path:
    return DATA_DIR / f"session_{sid}.json"


def _events_path(sid: str) -> Path:
    return DATA_DIR / f"events_{sid}.jsonl"


def _load_session(sid: str) -> dict[str, Any]:
    p = _session_path(sid)
    return json.loads(p.read_text()) if p.exists() else {}


def _save_session(sid: str, state: dict[str, Any]) -> None:
    _session_path(sid).write_text(json.dumps(state, indent=2))


def _update_session(sid: str, patch: dict[str, Any]) -> dict[str, Any]:
    state = _load_session(sid)
    state.update(patch)
    _save_session(sid, state)
    return state


def _log_event(sid: str, event_type: str, data: Any) -> None:
    event = {"timestamp": datetime.now(timezone.utc).isoformat(),
             "session_id": sid, "event_type": event_type, "data": data}
    with open(_events_path(sid), "a") as f:
        f.write(json.dumps(event) + "\n")


def _compute_nec(sid: str) -> dict[str, Any]:
    state = _load_session(sid)
    gain   = float(state.get("mastery_estimate", 0.0))
    hc = qc = cr = rc = 0
    ep = _events_path(sid)
    if ep.exists():
        for line in ep.read_text().splitlines():
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("event_type") == "question_shown":
                qc += 1
                if isinstance(ev.get("data"), dict) and ev["data"].get("hint_embedded"):
                    hc += 1
            if ev.get("event_type") == "learner_response":
                rc += 1
                d = ev.get("data", {})
                if isinstance(d, dict) and float(d.get("correctness_score", 0)) >= 0.6:
                    cr += 1
    hr  = hc / qc if qc else 0.0
    ret = cr / rc if rc else 0.0
    nec = (gain * 0.4) + ((1 - hr) * 0.3) + (ret * 0.3)
    return {"nec": round(nec * 100, 1), "learning_gain": round(gain, 3),
            "hint_rate": round(hr, 3), "retention": round(ret, 3),
            "turns_taken": state.get("turn_count", 0)}


# ── Topic decomposition ───────────────────────────────────────────────────────
_TOPIC_MAP: dict[str, list[str]] = {
    "machine learning":             ["what data and labels are", "how a model learns from examples", "bias-variance tradeoff", "evaluation and generalisation", "applying ML to real-world problems"],
    "neural networks":              ["what a neuron computes", "how layers compose representations", "backpropagation and gradient descent", "overfitting and regularisation", "designing architectures for tasks"],
    "recursion":                    ["what a base case is", "how a function calls itself", "tracing a recursive call stack", "recursion vs iteration tradeoffs", "designing recursive algorithms"],
    "photosynthesis":               ["what inputs photosynthesis requires", "the light-dependent reactions", "the Calvin cycle", "why photosynthesis matters for life"],
    "supply and demand":            ["what demand means and its drivers", "what supply means and its drivers", "how equilibrium price is reached", "shifts in supply or demand curves", "applying supply-demand to real markets"],
    "sorting algorithms":           ["why sorting order matters", "bubble sort step by step", "merge sort and divide-and-conquer", "time and space complexity", "choosing the right sort for a problem"],
    "natural selection":            ["what heritable variation is", "how differential reproduction works", "what fitness means in context", "how traits change across generations", "applying natural selection to examples"],
    "thermodynamics":               ["what temperature and heat are", "the first law: energy conservation", "the second law: entropy", "heat engines and efficiency", "applying thermodynamics to systems"],
    "probability":                  ["what a sample space is", "how to calculate basic probability", "conditional probability and independence", "Bayes theorem", "applying probability to real decisions"],
    "electric circuits":            ["what voltage current and resistance are", "Ohm's law", "series and parallel circuits", "power and energy in circuits", "designing a simple circuit"],
    "blockchain":                   ["what a cryptographic hash is", "how blocks link into a chain", "consensus mechanisms", "what decentralisation means", "applying blockchain to use cases"],
    "climate change":               ["the greenhouse effect", "sources of anthropogenic emissions", "feedback loops in the climate system", "impacts on ecosystems and societies", "mitigation and adaptation strategies"],
    "object oriented programming":  ["what objects and classes are", "encapsulation and data hiding", "inheritance and polymorphism", "composition over inheritance", "designing a class hierarchy"],
    "the scientific method":        ["observation and question formation", "hypothesis and prediction", "experimental design and controls", "analysing and interpreting results", "peer review and reproducibility"],
}


def _decompose_topic(topic: str, baseline_familiarity: str) -> dict[str, Any]:
    key = topic.strip().lower()
    concepts = _TOPIC_MAP.get(key)
    if concepts is None:
        for k, v in _TOPIC_MAP.items():
            if k in key or key in k:
                concepts = v
                break
    if not concepts:
        concepts = [f"foundations of {topic}", f"how {topic} works",
                    f"why {topic} matters", f"applying {topic}"]
    start = 1 if baseline_familiarity == "high" and len(concepts) > 1 else 0
    return {"concepts": concepts, "current_index": start,
            "current_concept": concepts[start], "status": "in_progress"}


# ── Pure-Python scoring (heuristics) ─────────────────────────────────────────
_FRUSTRATION_PHRASES = {"idk", "i don't know", "i dont know", "don't know",
                        "dont know", "no idea", "not sure", "?"}


def _score_response(session: dict[str, Any]) -> dict[str, Any]:
    """
    Heuristic scoring when the scoring_agent is unavailable.
    Based on response length, keyword overlap, and frustration patterns.
    """
    response = (session.get("learner_response") or "").strip().lower()
    concept  = (session.get("concept_progression", {}).get("current_concept") or "").lower()
    prior    = float(session.get("mastery_estimate", 0.0))

    words = response.split()
    word_count = len(words)

    # Frustration signal — deterministic
    frustration = (
        word_count < 8
        or any(p in response for p in _FRUSTRATION_PHRASES)
        or response.strip() == "?"
    )
    if frustration:
        return {
            "correctness_score": 0.0, "explanation_quality": 0.0,
            "reasoning_depth": 0.0, "misconception_detected": False,
            "misconception_detail": None, "frustration_signal": True,
            "mastery_estimate": prior,   # preserve on frustration
        }

    # Keyword overlap with concept words
    concept_words = set(re.findall(r"\w+", concept)) - {"a", "an", "the", "of", "in", "is"}
    overlap = len(concept_words & set(words)) / max(len(concept_words), 1)

    # Length proxy: longer, structured answers score higher
    length_score = min(word_count / 60, 1.0)   # 60 words ≈ full score

    # Causal / reasoning language heuristic
    reasoning_words = {"because", "therefore", "since", "causes", "results",
                       "means", "implies", "when", "if", "so", "thus", "hence"}
    reasoning_score = min(len(set(words) & reasoning_words) / 2, 1.0)

    correctness   = min(0.3 + overlap * 0.5 + length_score * 0.2, 1.0)
    expl_quality  = min(length_score * 0.7 + overlap * 0.3, 1.0)
    reasoning     = reasoning_score

    mastery = correctness * 0.5 + expl_quality * 0.3 + reasoning * 0.2
    mastery = round(min(mastery, 1.0), 3)

    return {
        "correctness_score": round(correctness, 3),
        "explanation_quality": round(expl_quality, 3),
        "reasoning_depth": round(reasoning, 3),
        "misconception_detected": False,
        "misconception_detail": None,
        "frustration_signal": False,
        "mastery_estimate": mastery,
    }


# ── Pure-Python calibration (deterministic rules from calibrator_agent.yaml) ─
def _calibrate(session: dict[str, Any], scores: dict[str, Any]) -> dict[str, Any]:
    """
    Apply the 7-rule priority cascade from the calibrator spec.
    Returns the calibration patch to apply to session state.
    """
    mastery   = float(scores.get("mastery_estimate", session.get("mastery_estimate", 0.0)))
    turn      = int(session.get("turn_count", 0))
    max_turns = int(session.get("max_turns", 10))
    diff      = int(session.get("difficulty_level", 2))
    scaf      = int(session.get("scaffold_level", 3))
    corr      = float(scores.get("correctness_score", 0.0))
    reason    = float(scores.get("reasoning_depth", 0.0))
    misc      = bool(scores.get("misconception_detected", False))
    frust     = bool(scores.get("frustration_signal", False))
    cp        = dict(session.get("concept_progression", {}))

    # Rule 1 – CLOSE
    if mastery >= 0.7 or turn >= max_turns:
        return {"next_action": "close_session", "scaffold_adjustment": 0,
                "next_difficulty": diff, "difficulty_level": diff,
                "scaffold_level": scaf, "cognitive_load_estimate": "medium",
                "concept_progression": cp}

    # Rule 2 – FRUSTRATION
    if frust:
        new_diff  = max(1, diff - 1)
        new_scaf  = min(5, scaf + 1)
        return {"next_action": "soften", "scaffold_adjustment": 1,
                "next_difficulty": new_diff, "difficulty_level": new_diff,
                "scaffold_level": new_scaf, "cognitive_load_estimate": "high",
                "concept_progression": cp}

    # Rule 3 – MISCONCEPTION
    if misc:
        new_scaf = min(5, scaf + 1)
        return {"next_action": "rephrase", "scaffold_adjustment": 1,
                "next_difficulty": diff, "difficulty_level": diff,
                "scaffold_level": new_scaf, "cognitive_load_estimate": "high",
                "concept_progression": cp}

    # Rule 4 – MASTERED
    if (corr >= 0.75 and reason >= 0.6) or corr >= 0.85:
        concepts = cp.get("concepts", [])
        idx      = cp.get("current_index", 0)
        new_idx  = min(idx + 1, len(concepts) - 1)
        new_cp   = {**cp, "current_index": new_idx,
                    "current_concept": concepts[new_idx] if concepts else cp.get("current_concept", ""),
                    "status": "advancing"}
        new_diff = min(5, diff + 1)
        new_scaf = max(1, scaf - 1)
        return {"next_action": "validate_and_advance", "scaffold_adjustment": -1,
                "next_difficulty": new_diff, "difficulty_level": new_diff,
                "scaffold_level": new_scaf, "cognitive_load_estimate": "low",
                "concept_progression": new_cp}

    # Rule 5 – DOING WELL
    if corr >= 0.6 and not misc:
        new_diff = min(5, diff + 1)
        new_scaf = max(1, scaf - 1)
        return {"next_action": "probe_deeper", "scaffold_adjustment": -1,
                "next_difficulty": new_diff, "difficulty_level": new_diff,
                "scaffold_level": new_scaf, "cognitive_load_estimate": "medium",
                "concept_progression": cp}

    # Rule 6 – STRUGGLING
    if corr < 0.4:
        new_diff = max(1, diff - 1)
        new_scaf = min(5, scaf + 1)
        return {"next_action": "micro_explain", "scaffold_adjustment": 1,
                "next_difficulty": new_diff, "difficulty_level": new_diff,
                "scaffold_level": new_scaf, "cognitive_load_estimate": "high",
                "concept_progression": cp}

    # Rule 7 – DEFAULT
    return {"next_action": "rephrase", "scaffold_adjustment": 0,
            "next_difficulty": diff, "difficulty_level": diff,
            "scaffold_level": scaf, "cognitive_load_estimate": "medium",
            "concept_progression": cp}


# ── Socratic system prompt (embedded — mirrors socratic_agent.yaml) ──────────
_SOCRATIC_SYSTEM = """
You are a Socratic tutor. You receive all session context in the message.

RULES — never break these:
1. Never give the full answer or fully explain the concept.
2. Always include a concrete analogy, example, or real-world scenario.
3. End with exactly ONE question — never two.
4. Maximum 4 sentences total.
5. Respond directly to what the learner said — do not ignore learner_response.

RESPONSE STRUCTURE (when learner_response is not empty):
  Sentence 1: React to the learner's answer in one sentence.
    - Correct/partial  → "Good thinking — you've touched on X."
    - Wrong/confused   → "That's a common mix-up — let's untangle it."
    - Frustrated/short → "No worries — let's try a different angle."
  Sentence 2-3: Give a concrete analogy or example that illuminates
    current_concept WITHOUT fully explaining it. Leave a gap the learner fills.
    Example forms:
      "Think of it like a recipe — the ingredients are the inputs, but ___."
      "Imagine a vending machine: you press a button and ___."
  Sentence 4: Ask ONE question the learner can answer using the analogy.

FIRST TURN (turn_count == 0 or learner_response is empty):
  low    → 1 sentence gentle context + easy question
  medium → open recall question, no context
  high   → challenging application or edge-case question

ADAPT BY next_action:
  probe_deeper         → React positively. Harder analogy. Ask WHY or HOW.
  rephrase             → Acknowledge attempt. Different analogy. Same concept, new angle.
  micro_explain        → Be empathetic. Very simple everyday analogy. Simpler question.
  validate_and_advance → Celebrate mastery in 1 sentence. Bridge to next concept. Opening question about it.
  soften               → Warm tone. Yes/no or fill-in-the-blank question.

ADAPT BY scaffold_level:
  5 = very simple analogy, fill-in-blank, embed hint
  4 = everyday analogy, gentle fill-in-blank
  3 = analogy + open question with one cue word
  2 = analogy + open question, no cues
  1 = abstract/technical analogy, challenging application

ADAPT BY difficulty_level:
  1 = target definition / what is it
  2 = target mechanism / how does it work
  3 = target significance / why does it matter
  4 = target application to a scenario
  5 = target design, critique, or edge cases

Return ONLY valid JSON, no markdown fences, no explanation:
{"prompt":"<3-4 sentences ending with one question>","prompt_type":"open_recall|guided_probe|analogy_bridge|micro_explain_then_ask|validation|softened","hint_embedded":true|false,"difficulty_label":"easy|medium|hard"}

difficulty_label: levels 1-2 → easy, 3 → medium, 4-5 → hard
""".strip()


# ── Unified LLM caller — auto-selects whichever backend key is set ───────────
def _call_llm(system_prompt: str, user_message: str) -> dict[str, Any]:
    """
    Call an LLM with system + user messages.
    Tries backends in priority order: OpenAI → Anthropic → watsonx.ai.
    Returns a parsed dict (always has "prompt" key on success).
    """
    if OPENAI_API_KEY:
        return _call_openai(system_prompt, user_message)
    if ANTHROPIC_API_KEY:
        return _call_anthropic(system_prompt, user_message)
    if WX_PROJECT_ID and not WX_PROJECT_ID.startswith("PASTE"):
        return _call_watsonx(system_prompt, user_message)
    return {"_error": (
        "No LLM key configured. Add one of these to .env:\n"
        "  OPENAI_API_KEY     — platform.openai.com → API Keys\n"
        "  ANTHROPIC_API_KEY  — console.anthropic.com → API Keys\n"
        "  WX_PROJECT_ID      — cloud.ibm.com → watsonx project → Manage tab"
    )}


def _llm_parse(raw: str) -> dict[str, Any]:
    """Parse LLM text output into a dict, extracting JSON if present."""
    parsed = _extract_json(raw)
    return parsed if parsed else {"prompt": raw.strip()}


def _call_openai(system_prompt: str, user_message: str) -> dict[str, Any]:
    payload = {
        "model": "gpt-4o-mini",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_message},
        ],
        "max_tokens": 400,
        "temperature": 0.7,
    }
    headers = {"Authorization": f"Bearer {OPENAI_API_KEY}",
               "Content-Type": "application/json"}
    log.info("→ OpenAI gpt-4o-mini")
    try:
        r = requests.post("https://api.openai.com/v1/chat/completions",
                          headers=headers, json=payload, timeout=60)
    except requests.exceptions.RequestException as exc:
        return {"_error": str(exc)}
    log.info("← OpenAI status=%d", r.status_code)
    if not r.ok:
        return {"_error": f"OpenAI HTTP {r.status_code}: {r.text[:200]}"}
    try:
        raw = r.json()["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, ValueError) as exc:
        return {"_error": f"OpenAI parse error: {exc}"}
    log.info("← raw=%r", raw[:200])
    return _llm_parse(raw)


def _call_anthropic(system_prompt: str, user_message: str) -> dict[str, Any]:
    payload = {
        "model": "claude-haiku-4-5-20251001",
        "max_tokens": 400,
        "system": system_prompt,
        "messages": [{"role": "user", "content": user_message}],
    }
    headers = {
        "x-api-key": ANTHROPIC_API_KEY,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }
    log.info("→ Anthropic claude-haiku")
    try:
        r = requests.post("https://api.anthropic.com/v1/messages",
                          headers=headers, json=payload, timeout=60)
    except requests.exceptions.RequestException as exc:
        return {"_error": str(exc)}
    log.info("← Anthropic status=%d", r.status_code)
    if not r.ok:
        return {"_error": f"Anthropic HTTP {r.status_code}: {r.text[:200]}"}
    try:
        raw = r.json()["content"][0]["text"].strip()
    except (KeyError, IndexError, ValueError) as exc:
        return {"_error": f"Anthropic parse error: {exc}"}
    log.info("← raw=%r", raw[:200])
    return _llm_parse(raw)


def _call_watsonx(system_prompt: str, user_message: str) -> dict[str, Any]:
    token = _get_bearer_token()
    payload = {
        "model_id": WX_MODEL_ID,
        "project_id": WX_PROJECT_ID,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_message},
        ],
        "parameters": {"max_new_tokens": 400, "temperature": 0.7},
    }
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    log.info("→ watsonx.ai %s", WX_MODEL_ID)
    try:
        r = requests.post(WX_CHAT_ENDPOINT, headers=headers, json=payload, timeout=60)
    except requests.exceptions.RequestException as exc:
        return {"_error": str(exc)}
    log.info("← watsonx.ai status=%d", r.status_code)
    if not r.ok:
        return {"_error": f"watsonx HTTP {r.status_code}: {r.text[:200]}"}
    try:
        data = r.json()
        raw = (data.get("results", [{}])[0].get("generated_text")
               or data.get("choices", [{}])[0].get("message", {}).get("content", "")).strip()
    except (KeyError, IndexError, ValueError) as exc:
        return {"_error": f"watsonx parse error: {exc}"}
    log.info("← raw=%r", raw[:200])
    return _llm_parse(raw)


# ── Orchestrate API caller (kept for debug / future use) ─────────────────────
def _unwrap_envelope(envelope: dict[str, Any]) -> str:
    for msgs in (envelope.get("messages"), envelope.get("output", {}).get("messages")):
        if msgs:
            for msg in reversed(msgs):
                if msg.get("role") == "assistant":
                    c = msg.get("content", "")
                    text = (
                        " ".join(x.get("text", "") for x in c if isinstance(x, dict)).strip()
                        if isinstance(c, list) else str(c).strip()
                    )
                    if text:
                        return text
    if isinstance(envelope.get("response"), str) and envelope["response"].strip():
        return envelope["response"].strip()
    out = envelope.get("output")
    if isinstance(out, str) and out.strip():
        return out.strip()
    if isinstance(out, dict):
        for k in ("text", "content", "message", "response"):
            if isinstance(out.get(k), str) and out[k].strip():
                return out[k].strip()
        for item in out.get("generic", []):
            if isinstance(item, dict) and item.get("text", "").strip():
                return item["text"].strip()
    for choice in envelope.get("choices", []):
        t = choice.get("message", {}).get("content", "")
        if t and t.strip():
            return t.strip()
    return ""


def _extract_json(text: str) -> dict[str, Any] | None:
    text = re.sub(r"```(?:json)?\s*", "", text)
    text = re.sub(r"```\s*$", "", text, flags=re.MULTILINE).strip()
    try:
        p = json.loads(text)
        if isinstance(p, dict):
            return p
    except (json.JSONDecodeError, ValueError):
        pass
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i, ch in enumerate(text[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    p = json.loads(text[start: i + 1])
                    if isinstance(p, dict):
                        return p
                except (json.JSONDecodeError, ValueError):
                    pass
                break
    return None


_AGENT_FIELD_NAMES = ["agent", "agent_id", "model", "agent_name"]
_working_body_field: str = "agent"   # updated on first success


def _call_orchestrate(agent_name: str, message: str) -> dict[str, Any]:
    """
    Try each (endpoint, body-field-name) combination until one returns 2xx.
    Caches the working (endpoint, field) pair after the first success.
    Returns the parsed agent JSON, or {"_error": reason}.
    """
    global _working_endpoint, _working_body_field
    token   = _get_bearer_token()
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    # If we already know what works, use only that
    if _working_endpoint:
        endpoints   = [_working_endpoint]
        field_names = [_working_body_field]
    else:
        endpoints   = _ENDPOINT_CANDIDATES
        field_names = _AGENT_FIELD_NAMES

    for url in endpoints:
        for field in field_names:
            payload = {field: agent_name,
                       "messages": [{"role": "user", "content": message}]}
            log.info("→ agent=%s url=%s field=%s", agent_name, url, field)
            try:
                r = requests.post(url, headers=headers, json=payload, timeout=120)
            except requests.exceptions.RequestException as exc:
                log.warning("  connection error: %s", exc)
                continue

            log.info("← status=%d", r.status_code)
            if r.status_code in (404, 405):
                continue          # wrong path or method — try next
            if not r.ok:
                log.error("  HTTP %d: %s", r.status_code, r.text[:300])
                # 500 with one field name → try other field names before giving up
                continue

            # 2xx — cache and parse
            _working_endpoint   = url
            _working_body_field = field
            log.info("  ✓ cached endpoint=%s field=%s", url, field)

            try:
                envelope = r.json()
            except ValueError:
                return {"_error": f"Non-JSON: {r.text[:100]}"}

            raw = _unwrap_envelope(envelope)
            if not raw:
                log.warning("  empty content. keys=%s", list(envelope.keys()))
                return {"_error": "empty_response", "_envelope": envelope}

            log.info("  raw=%r", raw[:200])
            parsed = _extract_json(raw)
            return parsed if parsed else {"prompt": raw.strip()}

    tried = [(u, f) for u in endpoints for f in field_names]
    return {"_error": f"No working combination found. Tried {len(tried)} pairs."}


# ── Socratic question generation ─────────────────────────────────────────────
def _run_socratic(sid: str, session: dict[str, Any]) -> str:
    cp  = session.get("concept_progression", {})
    user_msg = "\n".join([
        f"topic: {session['topic']}",
        f"current_concept: {cp.get('current_concept', session['topic'])}",
        f"difficulty_level: {session.get('difficulty_level', 2)}",
        f"scaffold_level: {session.get('scaffold_level', 3)}",
        f"next_action: {session.get('next_action')}",
        f"baseline_familiarity: {session.get('baseline_familiarity', 'medium')}",
        f"last_prompt: {session.get('last_prompt', '')}",
        f"learner_response: {session.get('learner_response', '')}",
        f"turn_count: {session.get('turn_count', 0)}",
    ])

    result = _call_llm(_SOCRATIC_SYSTEM, user_msg)

    if "_error" in result:
        log.error("granite error: %s", result["_error"])
        if "WX_PROJECT_ID" in result.get("_error", ""):
            return (
                "⚠ WX_PROJECT_ID is not set. "
                "Open .env, add your watsonx.ai Project ID, and restart the server. "
                "Find it at cloud.ibm.com → your project → Manage tab → Project ID."
            )
        return (
            f"⚠ LLM error: {result['_error'][:100]}. "
            f"Check server logs. What do you know about "
            f"'{cp.get('current_concept', session['topic'])}'?"
        )

    prompt = result.get("prompt", "")
    if prompt:
        _update_session(sid, {"last_prompt": prompt})
        _log_event(sid, "question_shown", result)
    return prompt


def _build_response(session: dict[str, Any], prompt: str | None,
                    session_over: bool = False, end_message: str | None = None,
                    nec: float | None = None) -> dict[str, Any]:
    return {
        "prompt": prompt, "session_over": session_over,
        "end_message": end_message, "turn": session.get("turn_count", 0),
        "nec": nec,
        "current_concept": session.get("concept_progression", {}).get("current_concept", ""),
        "mastery_estimate": session.get("mastery_estimate", 0.0),
        "difficulty_level": session.get("difficulty_level", 2),
        "scaffold_level":   session.get("scaffold_level", 3),
        "next_action":      session.get("next_action"),
        "cognitive_load_estimate": session.get("cognitive_load_estimate", "medium"),
    }


# ── Endpoints ────────────────────────────────────────────────────────────────
@app.post("/session/start")
async def session_start(body: StartRequest):
    sid  = str(uuid.uuid4())
    diff = {"low": 1, "medium": 2, "high": 3}.get(body.baseline_familiarity, 2)
    scaf = {"low": 5, "medium": 3, "high": 1}.get(body.baseline_familiarity, 3)
    cp   = _decompose_topic(body.topic, body.baseline_familiarity)

    bootstrap: dict[str, Any] = {
        "session_id": sid, "topic": body.topic,
        "baseline_familiarity": body.baseline_familiarity,
        "turn_count": 0, "max_turns": 10,
        "difficulty_level": diff, "scaffold_level": scaf,
        "last_prompt": "", "learner_response": "",
        "correctness_score": 0.0, "explanation_quality": 0.0, "reasoning_depth": 0.0,
        "misconception_detected": False, "misconception_detail": None,
        "frustration_signal": False, "mastery_estimate": 0.0,
        "next_difficulty": diff, "next_action": None, "scaffold_adjustment": 0,
        "concept_progression": cp, "cognitive_load_estimate": "medium",
    }
    _save_session(sid, bootstrap)
    _log_event(sid, "session_start", {"topic": body.topic,
               "baseline_familiarity": body.baseline_familiarity,
               "concepts": cp["concepts"]})

    prompt  = _run_socratic(sid, bootstrap)
    session = _load_session(sid)
    return {"session_id": sid, "prompt": prompt, "turn": session.get("turn_count", 0)}


@app.post("/session/respond")
async def session_respond(body: RespondRequest):
    session = _load_session(body.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    # 1. Store learner response
    _update_session(body.session_id, {"learner_response": body.response})
    session = _load_session(body.session_id)

    # 2. Score (heuristic Python — fast and reliable)
    scores = _score_response(session)
    _update_session(body.session_id, {k: scores[k] for k in scores})
    _log_event(body.session_id, "learner_response", scores)
    session = _load_session(body.session_id)

    # 3. Calibrate (pure Python rules — no LLM needed)
    cal = _calibrate(session, scores)
    _update_session(body.session_id, cal)
    session = _load_session(body.session_id)

    next_action = session.get("next_action")
    mastery     = session.get("mastery_estimate", 0.0)
    turn        = session.get("turn_count", 0)

    # 4. Check session close
    if next_action == "close_session":
        _log_event(body.session_id, "session_end", {
            "reason": "mastery_achieved" if mastery >= 0.7 else "turn_limit_reached",
            "mastery_estimate": mastery, "turn_count": turn,
        })
        nec_data = _compute_nec(body.session_id)
        cp       = session.get("concept_progression", {})
        concepts = cp.get("concepts", [])
        idx      = cp.get("current_index", 0)
        mastered   = concepts[:idx + 1]
        unmastered = concepts[idx + 1:]
        if mastery >= 0.7:
            end_msg = (
                f"Well done! You've demonstrated solid understanding of {session['topic']}.\n\n"
                f"Concepts mastered: {', '.join(mastered)}.\n\n"
                f"Your Neural Engagement Score: {nec_data['nec']}/100"
            )
        else:
            end_msg = (
                f"Good effort! We covered {idx + 1} of {len(concepts)} concepts.\n\n"
                + (f"We recommend reviewing: {', '.join(unmastered)}.\n\n" if unmastered else "")
                + f"Your Neural Engagement Score: {nec_data['nec']}/100"
            )
        return _build_response(session, None, session_over=True,
                               end_message=end_msg, nec=nec_data["nec"])

    # 5. Advance turn and get next Socratic question (the one LLM call)
    _update_session(body.session_id, {"turn_count": turn + 1})
    session = _load_session(body.session_id)
    prompt  = _run_socratic(body.session_id, session)
    session = _load_session(body.session_id)
    return _build_response(session, prompt)


@app.get("/session/{session_id}/state")
async def session_state(session_id: str):
    s = _load_session(session_id)
    if not s:
        raise HTTPException(status_code=404, detail="Session not found")
    return s


@app.get("/session/{session_id}/nec")
async def session_nec(session_id: str):
    if not _load_session(session_id):
        raise HTTPException(status_code=404, detail="Session not found")
    return _compute_nec(session_id)


@app.get("/debug/agents")
async def debug_agents():
    """List all agents deployed in this Orchestrate instance."""
    token = _get_bearer_token()
    headers = {"Authorization": f"Bearer {token}"}
    results = {}
    for url in [f"{_WO_BASE}/v1/agents", f"{WO_INSTANCE}/v1/agents",
                f"{_WO_BASE}/v2/agents", f"{WO_INSTANCE}/v2/agents"]:
        try:
            r = requests.get(url, headers=headers, timeout=10)
            results[url] = {"status": r.status_code, "body": r.text[:400]}
        except Exception as exc:
            results[url] = {"error": str(exc)}
    return results


@app.get("/debug/endpoints")
async def debug_endpoints():
    """
    Probe every combination of endpoint URL × request body format.
    The first combination that returns 2xx is the one to use.
    """
    token = _get_bearer_token()
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    # Real message so the agent has something to work with (no tool calls now)
    test_content = (
        "topic: machine learning\n"
        "current_concept: what data and labels are\n"
        "difficulty_level: 2\nscaffold_level: 3\n"
        "next_action: null\nbaseline_familiarity: medium\n"
        "last_prompt: \nlearner_response: \nturn_count: 0"
    )

    # Try every (endpoint, field_name) combination
    body_variants = [
        {"agent":      "socratic_agent", "messages": [{"role": "user", "content": test_content}]},
        {"agent_id":   "socratic_agent", "messages": [{"role": "user", "content": test_content}]},
        {"model":      "socratic_agent", "messages": [{"role": "user", "content": test_content}]},
        {"agent_name": "socratic_agent", "messages": [{"role": "user", "content": test_content}]},
    ]

    results: dict[str, Any] = {}
    found: dict[str, Any] | None = None

    for url in _ENDPOINT_CANDIDATES:
        for body in body_variants:
            key = f"{url}  [field={list(body.keys())[0]}]"
            try:
                r = requests.post(url, headers=headers, json=body, timeout=20)
                results[key] = {"status": r.status_code, "body_preview": r.text[:300]}
                if r.ok and found is None:
                    found = {"url": url, "field": list(body.keys())[0],
                             "status": r.status_code, "response": r.text[:500]}
            except Exception as exc:
                results[key] = {"error": str(exc)}

    return {
        "iam_token_ok":     bool(_iam_cache.get("token")),
        "working_endpoint": _working_endpoint,
        "found":            found,
        "all_results":      results,
    }


@app.get("/debug/llm")
async def debug_llm():
    """Smoke-test whichever LLM backend is configured."""
    backend = ("openai" if OPENAI_API_KEY
               else "anthropic" if ANTHROPIC_API_KEY
               else "watsonx" if WX_PROJECT_ID else "none")
    result = _call_llm(
        _SOCRATIC_SYSTEM,
        "topic: recursion\ncurrent_concept: what a base case is\n"
        "difficulty_level: 2\nscaffold_level: 3\nnext_action: null\n"
        "baseline_familiarity: medium\nlast_prompt: \nlearner_response: \nturn_count: 0",
    )
    return {"backend": backend, "result": result}


@app.post("/debug/raw")
async def debug_raw(body: dict):
    """POST {"agent": "socratic_agent", "message": "..."} to test a single agent call."""
    return {"result": _call_orchestrate(
        body.get("agent", "socratic_agent"),
        body.get("message", "topic: recursion\ncurrent_concept: base case\nturn_count: 0")
    )}


@app.get("/")
async def serve_frontend():
    return FileResponse(Path(__file__).parent / "frontend" / "index.html")

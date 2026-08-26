# ThinkFirst — Architecture

ThinkFirst is an adaptive Socratic tutoring system. It teaches by asking questions, never by giving answers. Each learner turn triggers a three-step pipeline: score the response, calibrate the session parameters, then generate the next question. Only the final step uses an LLM.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python 3.11, FastAPI, Uvicorn (port 8000) |
| Agent framework | IBM watsonx Orchestrate ADK (`ibm-watsonx-orchestrate`) |
| LLM | `ibm/granite-3-8b-instruct` via watsonx.ai (primary); OpenAI `gpt-4o-mini` and Anthropic `claude-haiku-4-5` as fallbacks |
| State | Local JSON files — no database |
| Frontend | Single HTML file, vanilla JS, no framework |

---

## Directory Layout

```
ThinkFirst/
├── main.py                    # FastAPI app — all endpoints + pipeline logic
├── deploy.sh                  # Imports tools and agents into Orchestrate CLI
├── frontend/
│   └── index.html             # Full chat UI + live sidebar
├── tools/
│   ├── session_tool.py        # get_session, update_session, log_event, compute_nec
│   └── concept_tool.py        # decompose_topic
├── agents/
│   ├── orchestrator_agent.yaml
│   ├── scoring_agent.yaml
│   ├── calibrator_agent.yaml
│   └── socratic_agent.yaml
└── data/
    ├── session_{id}.json      # Mutable session state
    └── events_{id}.jsonl      # Append-only event log
```

---

## System Architecture

```
Browser (index.html)
        │  POST /session/start
        │  POST /session/respond
        ▼
FastAPI (main.py)
        │
        ├── 1. Score     → _score_response()     [pure Python heuristics]
        ├── 2. Calibrate → _calibrate()           [deterministic rule cascade]
        └── 3. Generate  → _run_socratic()        [single LLM call]
                               │
                               └── _call_llm()
                                       ├── OpenAI (gpt-4o-mini)
                                       ├── Anthropic (claude-haiku)
                                       └── watsonx.ai (granite-3-8b-instruct)
```

The Orchestrate agent pipeline (orchestrator → scoring_agent → calibrator_agent → socratic_agent) mirrors this same logic and is the intended production path when a watsonx Orchestrate instance is configured. The pure-Python implementations in `main.py` act as a fully capable fallback so the system works with only an LLM API key.

---

## API Endpoints

### Core

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/session/start` | Create session, decompose topic, return first question |
| `POST` | `/session/respond` | Score → calibrate → generate next question |
| `GET` | `/session/{id}/state` | Full session state as JSON |
| `GET` | `/session/{id}/nec` | Compute and return NEC score |
| `GET` | `/` | Serve `frontend/index.html` |

### Debug

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/debug/llm` | Smoke-test the configured LLM backend |
| `GET` | `/debug/agents` | List agents in the Orchestrate instance |
| `GET` | `/debug/endpoints` | Probe all Orchestrate endpoint/field-name combinations |
| `POST` | `/debug/raw` | Call a single named agent directly |

---

## Session State

Each session is a single JSON file at `data/session_{id}.json`. It is the single source of truth passed to every agent and updated after each step.

Key fields:

| Field | Type | Description |
|---|---|---|
| `session_id` | string | UUID |
| `topic` | string | Subject being studied |
| `baseline_familiarity` | string | `low` / `medium` / `high` |
| `turn_count` | int | Current turn number (max 10) |
| `difficulty_level` | int 1–5 | 1 = definition, 5 = synthesis/critique |
| `scaffold_level` | int 1–5 | 5 = most scaffolded (hints, fill-in-blank), 1 = least |
| `mastery_estimate` | float 0–1 | Running composite score |
| `next_action` | string | Calibrator's decision for the next question |
| `concept_progression` | object | Ordered list of concepts + current index |
| `cognitive_load_estimate` | string | `low` / `medium` / `high` |
| `last_prompt` | string | Previous question shown to learner |
| `learner_response` | string | Most recent learner answer |

Initial values are set from `baseline_familiarity` at session start:

| Familiarity | `difficulty_level` | `scaffold_level` |
|---|---|---|
| low | 1 | 5 |
| medium | 2 | 3 |
| high | 3 | 1 |

---

## Event Log

`data/events_{id}.jsonl` is append-only — one JSON object per line, each with `timestamp`, `session_id`, `event_type`, and `data`. Used exclusively for NEC score calculation at session end.

Event types: `session_start`, `question_shown`, `learner_response`, `session_end`.

The `question_shown` event captures `hint_embedded: bool` from the LLM's JSON output, which is how hint rate is tracked without any separate signal.

---

## Pipeline Detail

### Step 1 — Scoring (`_score_response`, `main.py:223`)

Pure Python heuristics — no LLM. Computes seven fields:

**Frustration detection** (deterministic, checked first):
- Response under 8 words
- Contains `"idk"`, `"i don't know"`, `"dont know"`, or bare `"?"`
- If frustrated: all scores zero, `mastery_estimate` preserved from prior turn

**Keyword overlap** — intersection of response words with concept name words (stopwords excluded), normalized by concept word count.

**Length proxy** — `min(word_count / 60, 1.0)`. 60 words = full score.

**Reasoning language** — fraction of causal/connective words present (`because`, `therefore`, `since`, `causes`, `results`, `means`, `implies`, `when`, `if`, `so`, `thus`, `hence`), capped at 1.0.

Score composition:
```
correctness_score  = min(0.3 + overlap*0.5 + length_score*0.2, 1.0)
explanation_quality = min(length_score*0.7 + overlap*0.3, 1.0)
reasoning_depth    = reasoning_score
mastery_estimate   = correctness*0.5 + explanation*0.3 + reasoning*0.2
```

### Step 2 — Calibration (`_calibrate`, `main.py:280`)

Deterministic 7-rule priority cascade. First matching rule wins:

| Priority | Rule | Condition | `next_action` | Difficulty | Scaffold |
|---|---|---|---|---|---|
| 1 | CLOSE | mastery ≥ 0.7 or turn ≥ max_turns | `close_session` | unchanged | unchanged |
| 2 | FRUSTRATION | `frustration_signal` = true | `soften` | −1 | +1 |
| 3 | MISCONCEPTION | `misconception_detected` = true | `rephrase` | unchanged | +1 |
| 4 | MASTERED | correctness ≥ 0.85 OR (≥ 0.75 AND reasoning ≥ 0.6) | `validate_and_advance` | +1, concept advances | −1 |
| 5 | DOING WELL | correctness ≥ 0.6, no misconception | `probe_deeper` | +1 | −1 |
| 6 | STRUGGLING | correctness < 0.4 | `micro_explain` | −1 | +1 |
| 7 | DEFAULT | none of the above | `rephrase` | unchanged | unchanged |

Difficulty and scaffold are clamped to [1, 5] after adjustment. On `validate_and_advance`, `concept_progression.current_index` increments by 1 (capped at the last concept).

### Step 3 — Socratic Question Generation (`_run_socratic`, `main.py:657`)

The single LLM call per turn. The system prompt (`_SOCRATIC_SYSTEM`, embedded at `main.py:361`) enforces hard rules:

- Max 4 sentences total
- Exactly one question — never two
- Must include a concrete analogy or real-world example
- Never give the full answer or explanation
- Sentence 1 must react to the learner's prior response

The LLM receives these fields as a plain-text message:
```
topic, current_concept, difficulty_level, scaffold_level,
next_action, baseline_familiarity, last_prompt, learner_response, turn_count
```

Required JSON output:
```json
{
  "prompt": "<3-4 sentences ending with one question>",
  "prompt_type": "open_recall|guided_probe|analogy_bridge|micro_explain_then_ask|validation|softened",
  "hint_embedded": true|false,
  "difficulty_label": "easy|medium|hard"
}
```

The `next_action` from calibration controls the tone and style:

| `next_action` | LLM behavior |
|---|---|
| `probe_deeper` | React positively, harder analogy, ask WHY or HOW |
| `rephrase` | Acknowledge attempt, different analogy, same concept |
| `micro_explain` | Empathetic, simplest possible analogy, easier question |
| `validate_and_advance` | Celebrate mastery, bridge to next concept, open question about it |
| `soften` | Warm tone, yes/no or fill-in-the-blank |

Scaffold level controls analogy complexity and how much of the answer is pre-filled. Difficulty level targets what cognitive level to probe (definition → mechanism → significance → application → synthesis).

---

## LLM Backend Selection (`_call_llm`, `main.py:417`)

Tries backends in priority order based on which key is present in `.env`:

1. **OpenAI** (`OPENAI_API_KEY`) → `gpt-4o-mini`, `max_tokens=400`, `temperature=0.7`
2. **Anthropic** (`ANTHROPIC_API_KEY`) → `claude-haiku-4-5-20251001`, `max_tokens=400`
3. **watsonx.ai** (`WX_PROJECT_ID`) → `ibm/granite-3-8b-instruct`, `max_new_tokens=400`, `temperature=0.7`

watsonx authentication uses IBM Cloud IAM: the `WO_API_KEY` is exchanged for a short-lived OAuth2 bearer token at `iam.cloud.ibm.com/identity/token`, cached in memory with a 60-second expiry buffer (`_iam_cache`).

JSON extraction from LLM output (`_extract_json`) handles markdown fences, partial wrapping, and bracket-matching for robustly parsing structured output from any backend.

---

## Topic Decomposition

`_decompose_topic()` converts a topic into an ordered list of 3–5 concepts, moving from foundational to applied. It first attempts an exact match against a curated library of 15 topics, then a partial/substring match, then falls back to a generic four-concept template: `["foundations of X", "how X works", "why X matters", "applying X"]`.

Curated topics: machine learning, neural networks, recursion, photosynthesis, supply and demand, sorting algorithms, natural selection, thermodynamics, probability, electric circuits, the water cycle, blockchain, climate change, object-oriented programming, the scientific method.

High-familiarity learners start at `current_index = 1`, skipping the foundational definition concept.

---

## Neural Engagement Composite (NEC)

Computed at session end by scanning the event log:

```
nec = (learning_gain × 0.4) + ((1 − hint_rate) × 0.3) + (retention × 0.3)
nec_score = round(nec × 100, 1)   # 0–100
```

| Component | Source | Weight |
|---|---|---|
| `learning_gain` | Final `mastery_estimate` from session state | 40% |
| `hint_rate` | `hint_embedded: true` events / total `question_shown` events | 30% |
| `retention` | `correctness_score ≥ 0.6` responses / total `learner_response` events | 30% |

The hint penalty (lower score = more independent thinking) incentivizes the LLM to embed hints only when the scaffold level is high (learner is struggling), not as a default.

---

## Agent Definitions (Orchestrate ADK)

All four agents are defined as YAML (`spec_version: v1`, `kind: native`) and imported via `orchestrate agents import`. All use `watsonx/ibm/granite-3-8b-instruct`.

### `orchestrator_agent`
- `style: planner` — coordinates the other three agents each turn
- Tools: `get_session`, `update_session`, `log_event`, `compute_nec`, `decompose_topic`
- Collaborators: `scoring_agent`, `calibrator_agent`, `socratic_agent`
- Runs the same pipeline described above, calling each specialist agent in sequence

### `scoring_agent`
- No collaborators
- Tools: `get_session`, `update_session`, `log_event`
- Instructions encode the same 7-field scoring spec that `_score_response()` implements in Python

### `calibrator_agent`
- No collaborators
- Tools: `get_session`, `update_session`
- Instructions encode the same 7-rule priority cascade that `_calibrate()` implements in Python

### `socratic_agent`
- No collaborators, **no tools**
- Stateless — all context injected in the message
- Instructions are identical to the embedded `_SOCRATIC_SYSTEM` prompt

### Deployment

```bash
./deploy.sh
# Activates .venv, installs deps, logs into Orchestrate env "thinkfirst",
# imports tools (session_tool.py, concept_tool.py) and all 4 agents in dependency order
```

---

## Frontend (`frontend/index.html`)

Single-file, no build step, no framework. Served by FastAPI at `GET /`.

**Layout:** two-column flex — chat column (left, flex-grows) + fixed 260px sidebar (right, hidden on mobile).

**Chat column:**
- Start form: topic text input + familiarity select + submit button
- Message list: scrollable, agent/learner bubbles with role labels
- Animated three-dot spinner while awaiting API response
- End screen: NEC score (large gradient number) + breakdown cards (learning gain, hint rate, retention)
- Input bar: auto-growing textarea (max 120px), Enter to submit (Shift+Enter for newline)

**Sidebar panels (live, updated each turn):**
- Current concept
- Turn progress bar (turn N of 10)
- Mastery progress bar (percentage)
- Difficulty dots (5 filled circles, 1–5)
- Scaffold dots (5 filled circles, 1–5)
- Cognitive load badge (`low` / `medium` / `high`)
- Next action badge (e.g. `probe deeper`, `soften`)

Cognitive load is fetched separately via `GET /session/{id}/state` after each respond call, since it is not included in the `/session/respond` response body directly.

**Design:** deep purple/mauve palette (`#190019` background), gradient text for headings, CSS custom properties throughout, smooth transitions on bars and dots.

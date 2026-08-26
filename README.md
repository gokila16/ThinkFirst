# ThinkFirst

An adaptive Socratic tutor. It never gives you the answer — it asks the next question that gets you closer to it.

## Why

Most AI tutoring tools just explain things. You ask a question, you get an answer, you move on, and you've retained maybe half of it by the next day. ThinkFirst does the opposite: it never tells you the answer directly. It scores how you're doing, figures out how much scaffolding you need right now, and asks a question shaped to pull the next bit of understanding out of you instead of handing it over.

Each turn runs through three steps:

1. **Score** — was the answer right, how deep was the reasoning, is there a misconception, are you frustrated
2. **Calibrate** — pure Python rules decide whether to go easier, harder, or move on (no LLM call here, it's deterministic)
3. **Generate** — one LLM call produces the next Socratic question, tuned to your current difficulty/scaffold level

Only step 3 touches an LLM. Everything else is plain heuristics, on purpose — it keeps the loop fast and cheap and makes the tutoring behavior debuggable instead of a black box.

At the end of a session you get a Neural Engagement Score (NEC) — a rough measure of how much you actually learned vs. how much you leaned on hints.

## Stack

| Layer | Tech |
|---|---|
| Backend | Python 3.11, FastAPI, Uvicorn |
| Agents | IBM watsonx Orchestrate ADK |
| LLM | `ibm/granite-3-8b-instruct` on watsonx.ai, with OpenAI (`gpt-4o-mini`) and Anthropic (`claude-haiku-4-5`) as fallbacks |
| State | Local JSON files — there's no database, sessions live in `data/` |
| Frontend | One HTML file, vanilla JS |

See `ARCHITECTURE.md` for the full breakdown of the agent pipeline and directory layout.

## Running it yourself

You'll need:

- Python 3.11
- An IBM watsonx Orchestrate account + the `orchestrate` CLI installed
- A watsonx.ai project (for the API key + project ID)
- Optionally an OpenAI and/or Anthropic key if you want the fallback path to actually work

Steps:

```bash
git clone <this-repo>
cd ThinkFirst

# fill in your credentials
cp .env.example .env
# edit .env with WO_INSTANCE, WO_API_KEY, WX_PROJECT_ID, WATSONX_APIKEY, etc.

# this creates the venv, installs deps, and imports the tools/agents into Orchestrate
./deploy.sh

# once deploy.sh finishes, start the backend
uvicorn main:app --reload --port 8000
```

Then open `http://localhost:8000` — that's the whole frontend, served straight off the FastAPI app.

If `orchestrate env activate thinkfirst` fails in `deploy.sh`, it usually means the CLI isn't logged in yet or the environment name doesn't match what's in your Orchestrate instance — check that first before anything else.

## API

The frontend only talks to a handful of endpoints, in case you want to hit them directly:

- `POST /session/start` — kick off a new session with a topic
- `POST /session/respond` — submit a learner response, get the next question back
- `GET /session/{id}/state` — dump the current session state
- `GET /session/{id}/nec` — get the Neural Engagement Score for a session
- `GET /debug/agents`, `/debug/endpoints`, `/debug/llm`, `POST /debug/raw` — debug routes for poking at the Orchestrate/watsonx wiring directly, not meant for normal use

## Notes / rough edges

- No database — this is fine for a single-user demo, not fine for anything with concurrent sessions
- The debug routes are open, don't deploy this publicly as-is
- Fallback LLM logic in `main.py` is a bit tangled (candidate endpoints, region inference from the Orchestrate URL) — works, but could use a cleanup pass at some point

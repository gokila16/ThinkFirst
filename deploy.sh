#!/bin/bash
# ThinkFirst – deploy all tools and agents to watsonx Orchestrate
set -e

# ── Activate virtual env ────────────────────────────────────────────────────
if [ ! -d ".venv" ]; then
  echo "Creating virtual environment..."
  python3.11 -m venv .venv
fi
source .venv/bin/activate

# ── Load credentials ────────────────────────────────────────────────────────
if [ ! -f ".env" ]; then
  echo "ERROR: .env file not found. Copy .env and fill in your credentials."
  exit 1
fi
export $(grep -v '^#' .env | xargs)

# ── Install dependencies ────────────────────────────────────────────────────
echo "Installing dependencies..."
pip install -q -r requirements.txt

# ── Create data directory ───────────────────────────────────────────────────
mkdir -p data

# ── Login to Orchestrate (developer edition) ────────────────────────────────
echo "Logging in to watsonx Orchestrate..."

orchestrate env activate thinkfirst

# ── Import tools ────────────────────────────────────────────────────────────
echo ""
echo "Importing tools..."
orchestrate tools import -k python -f tools/session_tool.py
echo "  ✓ session_tool.py"

orchestrate tools import -k python -f tools/concept_tool.py
echo "  ✓ concept_tool.py"

# ── Import agents ────────────────────────────────────────────────────────────
echo ""
echo "Importing agents..."
orchestrate agents import -f agents/scoring_agent.yaml
echo "  ✓ scoring_agent"

orchestrate agents import -f agents/calibrator_agent.yaml
echo "  ✓ calibrator_agent"

orchestrate agents import -f agents/socratic_agent.yaml
echo "  ✓ socratic_agent"

orchestrate agents import -f agents/orchestrator_agent.yaml
echo "  ✓ orchestrator_agent"

echo ""
echo "╔══════════════════════════════════════════════════════╗"
echo "║  ThinkFirst deployed successfully!                   ║"
echo "║                                                      ║"
echo "║  To start the backend:                               ║"
echo "║    uvicorn main:app --reload --port 8000             ║"
echo "║                                                      ║"
echo "║  Then open:  http://localhost:8000                   ║"
echo "╚══════════════════════════════════════════════════════╝"

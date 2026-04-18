#!/usr/bin/env bash
# Copy this file to run-with-langsmith.sh, set LANGCHAIN_API_KEY and APP_DIR, chmod +x, then run.
# Usage: ./run-with-langsmith.sh
# Does NOT modify q1_legal_rag — only sets env vars and starts main.py.

set -euo pipefail

# --- edit these ---
export LANGCHAIN_API_KEY="${LANGCHAIN_API_KEY:-paste_your_langsmith_key_here}"
export LANGCHAIN_PROJECT="${LANGCHAIN_PROJECT:-legal-rag-local}"
APP_DIR="${APP_DIR:-/Users/lakshyagupta/Downloads/AIEngineerAssignment-Virallens/ques1/q1_legal_rag}"

export LANGCHAIN_TRACING_V2=true

if [[ "$LANGCHAIN_API_KEY" == paste_your_langsmith_key_here ]]; then
  echo "Set LANGCHAIN_API_KEY (or edit this script)." >&2
  exit 1
fi

cd "$APP_DIR"
exec python main.py

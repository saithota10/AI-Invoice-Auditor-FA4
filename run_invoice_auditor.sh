#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

usage() {
  cat <<'EOF'
Usage: ./run_invoice_auditor.sh [ui|audit|index|ask|mcp|workflow|test] [args...]

Commands:
  ui         Launch the Streamlit UI. This is the main entrypoint for upload, workflow, review, reports, and Q&A.
  audit      Run the invoice workflow from the CLI.
  index      Index invoices for RAG from the CLI.
  ask        Ask a question from the CLI. Example: ./run_invoice_auditor.sh ask "Which PO is on INV-1002?"
  mcp        Start the MCP server.
  workflow   Run audit and then index in sequence.
  test       Run the test suite.

If no command is provided, the script launches the Streamlit UI.
EOF
}

command="${1:-ui}"
if [[ $# -gt 0 ]]; then
  shift
fi

case "$command" in
  ui)
    exec uv run python main.py ui
    ;;
  audit)
    exec uv run python main.py audit
    ;;
  index)
    exec uv run python main.py index
    ;;
  ask)
    exec uv run python main.py ask "$@"
    ;;
  mcp)
    exec uv run python main.py mcp
    ;;
  workflow)
    uv run python main.py audit
    exec uv run python main.py index
    ;;
  test)
    exec uv run python main.py test
    ;;
  -h|--help|help)
    usage
    ;;
  *)
    echo "Unknown command: $command" >&2
    usage
    exit 1
    ;;
esac

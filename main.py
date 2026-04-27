"""AI Invoice Auditor – Entry point."""

import sys


def main() -> None:
    if len(sys.argv) > 1:
        command = sys.argv[1]
    else:
        command = "ui"

    if command == "ui":
        import subprocess

        subprocess.run(
            [sys.executable, "-m", "streamlit", "run", "invoice_auditor/app.py"],
            check=True,
        )

    elif command == "audit":
        from invoice_auditor.orchestrator import run_pipeline

        print("Running invoice audit pipeline...")
        result = run_pipeline()
        reports = result.get("reports", [])
        print(f"\nProcessed {len(reports)} invoice(s)")
        for r in reports:
            audit = r.get("audit", {})
            inv = audit.get("invoice_data", {})
            print(f"  {inv.get('invoice_number', 'unknown')}: {r.get('status', '?')}")
            print(f"    Report: {r.get('report_path', '')}")

    elif command == "ask":
        query = " ".join(sys.argv[2:]) if len(sys.argv) > 2 else input("Question: ")
        from invoice_auditor.rag_pipeline import ask_question

        result = ask_question(query)
        print(f"\nAnswer: {result.answer}")
        print(f"Relevance: {result.relevance_score:.2f}")
        print(f"Groundedness: {result.groundedness_score:.2f}")

    elif command == "index":
        from invoice_auditor.rag_pipeline import index_all_invoices

        print("Indexing invoices...")
        results = index_all_invoices()
        indexed = sum(1 for r in results if r.get("indexed"))
        print(f"Indexed {indexed} document(s)")

    elif command == "mcp":
        from invoice_auditor.mcp_server import mcp

        mcp.run()

    elif command == "test":
        import subprocess

        subprocess.run([sys.executable, "-m", "pytest", "-q"], check=True)

    else:
        print("Usage: python main.py [ui|audit|ask|index|mcp|test]")
        print("  ui    - Launch Streamlit web interface (default)")
        print("  audit - Run the full invoice audit pipeline")
        print("  ask   - Ask a question about indexed invoices")
        print("  index - Index all invoices for RAG")
        print("  mcp   - Start the MCP tool server")
        print("  test  - Run the project test suite")


if __name__ == "__main__":
    main()

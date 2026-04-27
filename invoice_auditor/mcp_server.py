"""FastMCP server exposing all invoice auditor tools via Model Context Protocol."""

from fastmcp import FastMCP

from invoice_auditor.mcp_client import list_tool_specs

mcp = FastMCP("Invoice Auditor Tools", instructions="Tools for AI invoice auditing and RAG-based Q&A")

for tool_spec in list_tool_specs():
    mcp.tool(name=tool_spec.name, description=tool_spec.description)(tool_spec.handler)


if __name__ == "__main__":
    mcp.run()

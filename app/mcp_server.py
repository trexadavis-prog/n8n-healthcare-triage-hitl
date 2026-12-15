"""Read-only MCP server exposing healthcare triage and compliance audit tools.

Runnable over stdio via `python -m app.mcp_server`. Also exports plain Python
functions (`list_audit_records`, `get_case_audit`, `get_compliance_summary`)
reading `AUDIT_DB_PATH` dynamically from the environment.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from app.audit import AuditStore

try:
    from mcp.server.fastmcp import FastMCP as _MCPServerClass
except ImportError:
    try:
        from mcp.server.mcpserver import MCPServer as _MCPServerClass
    except ImportError:
        _MCPServerClass = None


def _get_store() -> AuditStore:
    db_path = os.getenv("AUDIT_DB_PATH", "./data/audit.db")
    return AuditStore(Path(db_path))


def list_audit_records(limit: int = 20) -> list[dict[str, Any]]:
    """Return recent append-only audit log records (oldest first, up to limit)."""
    return _get_store().list_records(limit=limit)


def get_case_audit(case_id: str) -> list[dict[str, Any]]:
    """Return all audit records associated with a specific clinical case_id."""
    return _get_store().get_case(case_id)


def get_compliance_summary() -> dict[str, Any]:
    """Return aggregate compliance counts and SHA-256 hash-chain validity status."""
    return _get_store().compliance_summary()


mcp = _MCPServerClass("healthcare-triage-audit") if _MCPServerClass is not None else None

if mcp is not None:
    mcp.tool()(list_audit_records)
    mcp.tool()(get_case_audit)
    mcp.tool()(get_compliance_summary)


def main() -> None:
    """Run the healthcare-triage-audit MCP server over stdio."""
    if mcp is None:
        raise RuntimeError("The 'mcp' package is required to run the MCP server.")
    mcp.run()


if __name__ == "__main__":
    main()

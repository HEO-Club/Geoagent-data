"""Offline stdio fixture, never a production provider."""
import asyncio
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mcp.server.stdio import stdio_server
from tool.mcp.session import McpSession
from tool.mcp.server import create_server
from web_demo.mcp_bridge import create_presentation_server


async def main():
    fixture = runpy.run_path(str(ROOT / 'tests/test_streetview_query.py'))
    session = McpSession(workspace_dir=Path(sys.argv[2]))
    session.ctx.extras['streetview_query_provider'] = fixture['FakeStreetviewProvider']()
    server = create_server(session) if sys.argv[1] == 'generic' else create_presentation_server(session)
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == '__main__':
    asyncio.run(main())

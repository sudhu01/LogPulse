"""D1.0 smoke test: the Agent SDK can drive the Claude Code CLI.

Run with ``uv run python scripts/smoke_sdk.py``.
"""

import asyncio
import shutil

from claude_agent_sdk import ClaudeAgentOptions, ResultMessage, query
from dotenv import load_dotenv


async def main() -> None:
    load_dotenv()
    print(f"claude CLI on PATH: {shutil.which('claude')}")
    options = ClaudeAgentOptions(max_turns=1, setting_sources=[], tools=[])
    async for message in query(prompt="say ok", options=options):
        if isinstance(message, ResultMessage):
            print(message)


if __name__ == "__main__":
    asyncio.run(main())

# Supposing plugin for Claude Code

Ranks documents with an LLM judge that compares them in pairs against your rubric, and gives each document a 90% range of places.

- **MCP server** `supposing`: runs `uvx --python 3.12 'supposing[mcp]@latest' mcp` on your machine, so it always starts the newest engine (needs [uv](https://docs.astral.sh/uv/)). With no saved key it ranks locally, with `judge: "mock"` (free, made-up verdicts) or `judge: "claude_cli"` (your Claude subscription). After `supposing login` it ranks in the cloud.
- **Skill `rank-documents`**: rubric, cost estimate, run, and reading the ranges and judge checks.
- **Skill `check-judge`**: back-test a judge and rubric on decisions you already made, against a longest-first rule.

Install:

```text
/plugin marketplace add simulplatform-ai/supposing
/plugin install supposing@supposing
```

Docs: [Set up your coding agent](https://app.supposing.app/docs/agents/), [MCP tools](https://app.supposing.app/docs/mcp/).

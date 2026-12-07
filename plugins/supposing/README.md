# Supposing plugin for Claude Code

Ranks documents with an LLM judge that compares them in pairs against your rubric, and gives each document a 90% range of places.

- **MCP server** `supposing`: runs `uvx --python 3.12 'supposing[mcp]==0.8.0' mcp` on your machine: the engine version this plugin was released with, so an older engine in uv's cache is never started (needs [uv](https://docs.astral.sh/uv/)). The skills run the `supposing` command at the same version. Each plugin update moves both to the new engine. With no saved key it ranks locally, with `judge: "mock"` (free, made-up verdicts) or `judge: "claude_cli"` (your Claude subscription). After `supposing login` it ranks in the cloud, and its simulation tools (ask a population, survey, variants, reactions, experiment, market) run on Supposing's hosted API, paid from your workspace's credit.
- **Skill `rank-documents`**: rubric, cost estimate, run, and reading the ranges and judge checks.
- **Skill `check-judge`**: back-test a judge and rubric on decisions you already made, against a longest-first rule.

Install:

```text
/plugin marketplace add simulplatform-ai/supposing
/plugin install supposing@supposing
```

## What it runs, sends and stores

- **Runs:** `uvx` downloads the `supposing` package from PyPI (and Python 3.12 if you don't have it) and starts its MCP server on your machine. The skills run the `supposing` command and, for `check-judge`, the bundled `backtest.py`, which only reads the files you give it.
- **Sends:** your documents and rubric go only to the judge you pick. `mock` sends nothing. `claude_cli` runs the Claude command line on your machine. `quick`, `balanced` and `thorough` call OpenRouter with your `OPENROUTER_API_KEY`; an `anthropic` judge calls Anthropic with your `ANTHROPIC_API_KEY`. After `supposing login`, rankings run on Supposing's hosted API (api.supposing.app) instead. Simulations always run there: the simulation tools send your questions, material and populations to it, and need the key.
- **Telemetry:** the MCP server sends none. The `supposing` command line sends one anonymous usage event per command, never your texts, rubric, file names or keys; turn it off with `SUPPOSING_TELEMETRY=0`. Every field is listed in [Telemetry](https://rank.supposing.app/docs/telemetry/).
- **Stores:** the local MCP server keeps runs in memory only, and the command line writes only the files you ask for. `supposing login` saves your Supposing API key in `~/.config/supposing/config.json`. Hosted runs follow the [ranking privacy policy](https://rank.supposing.app/privacy); simulations follow the [simulation privacy policy](https://supposing.app/privacy).

Docs: [Set up your coding agent](https://rank.supposing.app/docs/agents/), [MCP tools](https://rank.supposing.app/docs/mcp/), [simulation MCP tools](https://supposing.app/docs/reference/mcp).

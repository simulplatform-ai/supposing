---
name: rank-documents
description: Rank a pile of documents, or pick the best of a few drafts, against a rubric with an LLM judge comparing them in pairs.
---

# Rank documents

Supposing ranks documents by having a model compare them two at a time against a rubric, then gives each document a 90% range of places. Use the `supposing` MCP tools; if they are missing, the same flow works with the CLI (see the end).

## 1. Gather the documents

- On the server on this machine, pass `folder`: the absolute path of a folder where each `.md`, `.txt` or `.html` file is one document.
- Otherwise pass `items` as `{title, text}`, 2 to 2000 of them.
- 2 to 8 short options (drafts, names, prompts, replies): use `compare_options` instead of `rank_documents`.

Leave out anything the judge must not see (names, scores, outcomes, labels that give the answer away).

## 2. Write the rubric

One short paragraph: what matters most, what matters less, what to ignore. Ask the user when the criteria are not clear from the request; do not guess them. Add "Ignore length and formatting" unless length is part of the job.

Keep the rubric to what to prefer. The audience and situation go in `context`; past judgements the user has made go in `examples` (`{a, b, winner, why}`).

## 3. Choose the judge

- `mock`: free, made-up verdicts, for trying the flow. Its order means nothing: never present a mock ranking as a finding.
- `claude_cli`: the user's Claude subscription, on this machine only (server started with `--local`, or with no saved key).
- `quick` (the default), `economy`, `balanced`, `thorough`: levels, one model each, paid per call: on the user's own OpenRouter key locally, or from their Supposing credit in the cloud. Locally, any OpenRouter model id works too; the cloud takes a level only.

Start with `quick`. Change the rubric before changing the model.

## 4. Show the cost before spending

Call `rank_documents` (or `compare_options`) with `estimate_only: true` first, and show the user the calls and money. Start a run that costs money only after they agree, and pass `max_cost_usd` as a cap. A full run makes about `rounds × documents ÷ 2` calls (8 rounds by default, so about 4 per document). `top_n` makes it cheaper when only the best few matter; `both_orders` doubles the calls and adds the order check.

## 5. Run and read

Start the run, call `get_run` until the status is `done`, then `get_results`.

- Lead with the result's verdict sentence, in its own words.
- "could be 2-4" means 2nd to 4th with 90% confidence. Where ranges overlap, the judge has not separated those documents: call them tied. Never name a single winner when the top ranges overlap.
- Report the judge checks line. If a check is poor: many ties, name the differences that matter in the rubric; order flips, sharpen the rubric or use a stronger judge; low split-half reliability, add rounds; length tracks rating, add "Ignore length" and compare.
- Consistent is not the same as right. Before the user relies on a ranking for real decisions, check the judge against decisions they already made (the `check-judge` skill).

## Don't

- Don't score each document alone and sort by score instead: pairs give a better order. Scoring alone is fine for a pass/fail or a fact, or as a cheap first filter before ranking the rest in pairs.
- Don't rerun with new rubrics until the order matches what you expected. That fits the rubric to your guess.
- Don't drop the ranges or the checks when you summarise.

## Without the MCP tools

```sh
uvx supposing==0.9.0 rank <folder> --rubric "<what to prefer>" --judge mock --json      # free trial
uvx supposing==0.9.0 rank <folder> --rubric rubric.md --dry-run                          # the estimate, nothing spent
```

Docs: https://rank.supposing.app/docs/guides/rank-documents-with-an-llm.md

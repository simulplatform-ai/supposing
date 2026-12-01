from __future__ import annotations

from supposing import present, rank


def test_results_payload_leads_with_the_summary_and_cuts_the_leaderboard():
    ranking = rank({"d%d" % i: "Doc %d [[q=%.1f]]" % (i, i / 10) for i in range(8)}, "Better?", judge="mock")
    res = {"run_id": "r1", "type": "ranking", "final": True, "summary": ranking.summary,
           "ranking": {"leaderboard": ranking.leaderboard, "diagnostics": ranking.diagnostics, "interval": "90%",
                       "n_draws": ranking.n_draws}}
    run = {"id": "r1", "type": "ranking", "status": "done", "planned_calls": 64, "calls": {"done": 64}}
    text, data = present.results_payload(res, run, top=3, texts={"d7": "x" * 500})
    assert text == ranking.summary
    assert len(data["ranking"]["leaderboard"]) == 3 and data["n_items"] == 8
    assert "summary" not in data and data["run"] is run
    assert all(len(r["text"]) <= 200 for r in data["ranking"]["leaderboard"])


def test_provisional_results_say_what_to_do_next():
    res = {"type": "ranking", "final": False, "summary": "So far, A ranks first.", "ranking": {"leaderboard": []}}
    run = {"id": "r2", "type": "ranking", "status": "running", "planned_calls": 40, "calls": {"done": 10}}
    text, _ = present.results_payload(res, run, top=5, waited=30)
    assert text == ("So far, A ranks first. Provisional: 10 of 40 judge calls done after 30s; call "
                    "get_results(run_id=r2) in a little while.")


def test_run_line_and_errors():
    run = {"id": "r3", "type": "ranking", "status": "running", "planned_calls": 40, "ranking": {"rounds": 8},
           "calls": {"done": 12}, "round": 2, "cost_usd": 0.01}
    assert present.run_line(run).startswith("Run r3 is running: round 2 of 8, 12 of 40 judge calls done")
    assert "code: run_not_found" in present.error_text("run_not_found", "No such run")
    assert present.error_text("invalid_request", "bad", details=[{"field": "top", "message": "too big"}]) == (
        "Invalid arguments: top: too big. (code: invalid_request) Fix those arguments and call again.")


def test_estimate_line_under_catalogue_pricing():
    line = present.estimate_line({"n_items": 20, "calls": {"max": 80, "min": 80},
                                  "cost_usd": {"max": 0.06, "expected": 0.029}, "held_usd": 0.06,
                                  "billed": True, "seconds": 30})
    assert line == "20 items, 80 judge calls, about $0.03, at most $0.06 held from credit, about 30 seconds"


def test_estimate_line_says_about_and_at_most_and_never_zero_for_a_sub_cent_run():
    """The CLI and Python printed "under $0.01 to $0.02" and MCP "about under $0.01, at most under $0.01"; one
    wording now, with sub-cent amounts to four decimals (sp-m1d.76)."""
    est = {"n_items": 4, "calls": {"max": 16}, "cost_usd": {"max": 0.0173, "expected": 0.0035, "min": 0.001},
           "billed": True}
    assert present.estimate_line(est) == "4 items, 16 judge calls, about $0.0035, at most $0.02 held from credit"
    own = {**est, "billed": False}
    assert present.estimate_line(own) == "4 items, 16 judge calls, about $0.0035, at most $0.02"
    assert present.estimate_line({**est, "cost_usd": {**est["cost_usd"], "expected": 0.00001}}).startswith(
        "4 items, 16 judge calls, about under $0.0001, at most $0.02")
    from supposing.cloud.models import Estimate

    assert Estimate.parse(est).describe() == present.estimate_line(est)  # the Python client says the same


def test_estimate_line():
    assert present.estimate_line({"n_items": 10, "calls": {"min": 60, "max": 160},
                                  "cost_usd": {"max": 0.5, "min": 0.2}, "seconds": 120}) == (
        "10 items, 60 to 160 judge calls, $0.20 to $0.50, about 2 minutes")
    assert present.estimate_line({"n_items": 3, "calls": {"max": 12}, "cost_usd": {"max": 0}}) == "3 items, 12 judge calls, free"


def test_billed_estimate_shows_about_and_at_most():
    est = {"n_items": 8, "calls": {"min": 8, "max": 32}, "cost_usd": {"max": 0.128, "min": 0.032, "expected": 0.05},
           "held_usd": 0.128, "billed": True, "seconds": 12}
    assert present.estimate_line(est) == (
        "8 items, 8 to 32 judge calls, about $0.05, at most $0.13 held from credit, about 12 seconds")


def test_long_items_line_names_the_limit_that_reads_everything_or_the_model_limit():
    est = {"n_items": 5, "calls": {"max": 16}, "cost_usd": {"max": 0.01}, "long_items": {
        "max_chars": 60000, "count": 1, "longest_chars": 72515, "fits_model": True, "full_max_chars": 72515,
        "full_cost_usd": {"max": 0.012}, "count_over_model": 0}}
    assert present.estimate_line(est).endswith(
        "1 of 5 items are longer than 60,000 characters and would be read only up to there (longest: 72,515 "
        "characters); max_chars 72515 reads them in full (at most $0.01)")
    tight = {**est, "long_items": {**est["long_items"], "fits_model": False, "model_max_chars": 30000}}
    assert "too long for this model: max_chars 30000 at most" in present.estimate_line(tight)
    assert present.long_items_line({**est, "long_items": {**est["long_items"], "count": 0}}) == ""

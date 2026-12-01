"""sp-m1d.53: bad settings are refused with the setting named, never clamped or silently changed."""
import json

import pytest

from supposing import ConfigError, RankConfig, RunError, rank
from supposing.cli import main


@pytest.mark.parametrize("bad, name", [
    ({"rounds": 0}, "rounds"), ({"rounds": -5}, "rounds"), ({"rounds": 1000}, "rounds"),
    ({"max_chars": -5}, "max_chars"), ({"max_chars": 0}, "max_chars"), ({"max_calls": -3}, "max_calls"),
    ({"max_calls": 0}, "max_calls"), ({"top_n": -2}, "top_n"), ({"top_n": 0}, "top_n"), ({"max_cost_usd": -1}, "max_cost_usd"),
    ({"max_cost_usd": 0}, "max_cost_usd"), ({"max_cost_usd": float("inf")}, "max_cost_usd"),
    ({"both_orders": "false"}, "both_orders"), ({"repeats": 1}, "repeats"), ({"rounds": "8"}, "rounds"),
    ({"rounds": True}, "rounds"),
])
def test_out_of_range_settings_are_refused(bad, name):
    with pytest.raises(ConfigError, match=name):
        RankConfig(**bad)


def test_edges_pass():
    assert RankConfig(rounds=1).rounds == 1 and RankConfig(rounds=200).rounds == 200
    assert RankConfig(max_chars=None).max_chars is None and RankConfig(max_calls=None, max_cost_usd=None)
    assert RankConfig.from_dict({"max_chars": None}).max_chars is None
    assert RankConfig(max_cost_usd=1).max_cost_usd == 1.0


@pytest.mark.parametrize("rubric", ["", "   \n"])
def test_an_empty_rubric_is_refused(rubric):
    with pytest.raises(RunError) as exc:
        rank({"a": "x", "b": "y"}, rubric, judge="mock")
    assert exc.value.code == "invalid_rubric"


@pytest.mark.parametrize("flags", [["--rounds", "0"], ["--rounds", "-5"], ["--max-chars", "-5"], ["--max-cost", "-1"],
                                   ["--max-cost", "0"], ["--top-n", "-2"], ["--max-calls", "0"],
                                   ["--concurrency", "0"], ["--rubric", ""]])
def test_cli_refuses_bad_flags_with_exit_2(flags, tmp_path, capsys):
    for i in range(2):
        (tmp_path / ("%d.md" % i)).write_text("doc %d" % i)
    args = ["rank", str(tmp_path), "--judge", "mock", "--json"] + (flags if "--rubric" in flags else
                                                                     ["--rubric", "x"] + flags)
    assert main(args) == 2
    err = json.loads(capsys.readouterr().out)["error"]
    assert err["code"] == "usage"


def test_cli_max_chars_none_reads_in_full(tmp_path, capsys):
    for i in range(2):
        (tmp_path / ("%d.md" % i)).write_text("x" * 70_000)
    assert main(["rank", str(tmp_path), "--rubric", "x", "--judge", "mock", "--max-chars", "none", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["results"]["ranking"]["truncated"] == [] and "long_items" not in out["estimate"]


# --- sp-m1d.52: one API shape ---------------------------------------------------------------------------------------

def test_top_n_alone_settles_the_top():
    docs = {"d%d" % i: "doc %d [[q=%.2f]]" % (i, i / 12) for i in range(12)}
    r = rank(docs, "x", judge="mock", top_n=3)
    assert all(row.get("p_top_n") is not None for row in r.leaderboard)
    assert len(r.comparisons) < 48  # it narrowed after the warm-up


def test_everything_after_the_rubric_is_a_keyword():
    with pytest.raises(TypeError):
        rank({"a": "x", "b": "y"}, "x", "mock")  # was a model id, read as OpenRouter's


def test_one_exception_base_with_code_and_hint():
    from supposing import ProviderError, SupposingError
    from supposing.cloud import CloudError, JudgeError
    from supposing.cloud.records import RecordsError
    for cls in (RunError, ConfigError, ProviderError, JudgeError, RecordsError, CloudError):
        assert issubclass(cls, SupposingError)
    with pytest.raises(SupposingError) as exc:
        rank({"a": "x", "b": "y"}, "x", judge="mock", roundz=2)
    assert exc.value.code == "invalid_setting"


def test_ranking_to_dict_is_the_cli_document(tmp_path, capsys):
    (tmp_path / "a.md").write_text("one [[q=0.9]]")
    (tmp_path / "b.md").write_text("two [[q=0.1]]")
    (tmp_path / "c.md").write_text("three [[q=0.5]]")
    assert main(["rank", str(tmp_path), "--rubric", "x", "--judge", "mock", "--json"]) == 0
    cli = json.loads(capsys.readouterr().out)
    r = rank({"a.md": "one [[q=0.9]]", "b.md": "two [[q=0.1]]", "c.md": "three [[q=0.5]]"}, "x", judge="mock")
    doc = json.loads(json.dumps(r.to_dict()))
    assert set(doc) == {"run", "results"} and doc["results"]["ranking"].keys() == cli["results"]["ranking"].keys()
    assert doc["run"].keys() == cli["run"].keys()
    assert doc["run"]["judge"] == {"provider": "mock", "model": "mock"} and doc["run"]["ranking"]["rubric"] == "x"
    assert [e["item_id"] for e in doc["results"]["ranking"]["leaderboard"]] == [
        e["item_id"] for e in cli["results"]["ranking"]["leaderboard"]]
    assert "comparisons" in r.to_dict(comparisons=True)

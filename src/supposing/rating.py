"""Turning pairwise verdicts into a ranking.

Ratings are a Bradley-Terry fit over the whole match log, shown on the familiar Elo
scale (mean 1500, a 400-point gap means 10:1 odds). Unlike sequential Elo the result
does not depend on the order the matches were played in, which is what you want for a
fixed corpus. Ranges come from a sample of the rankings that could have produced the same
verdicts (``posterior``).
"""
from __future__ import annotations

import numpy as np

from . import posterior

PRIOR = 0.5  # each item starts with half a win and half a loss against an average opponent


def _fit(n: int, win_idx, lose_idx, weights, start=None, max_iter: int = 2000, tol: float = 1e-7):
    """Bradley-Terry strengths by the MM algorithm, in O(matches) per iteration.

    The prior is a virtual opponent of strength 1 that every item has beaten and lost
    to PRIOR times. It keeps unbeaten items finite and pins the scale.
    """
    wins = np.bincount(win_idx, weights=weights, minlength=n) + PRIOR
    p = np.ones(n) if start is None else start.copy()
    for _ in range(max_iter):
        share = weights / (p[win_idx] + p[lose_idx])
        denom = (
            np.bincount(win_idx, weights=share, minlength=n)
            + np.bincount(lose_idx, weights=share, minlength=n)
            + 2 * PRIOR / (p + 1.0)
        )
        new = wins / denom
        converged = np.max(np.abs(np.log(new) - np.log(p))) < tol
        p = new
        if converged:
            break
    return p


def to_elo(p):
    r = 400 * np.log10(p)
    return 1500 + r - r.mean()


def ranks_of(ratings):
    """1 = best."""
    order = np.argsort(-ratings, kind="stable")
    ranks = np.empty(len(ratings), dtype=int)
    ranks[order] = np.arange(1, len(ratings) + 1)
    return ranks


def spearman(x, y) -> float | None:
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return None
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


TIE_WEIGHT = 0.5


def tie_matches(item_a, item_b) -> list:
    """How a tie enters the fit: ``(winner, loser, weight)`` rows. The standard treatment, half a win to each
    item, so a rating gap still means expected score with a tie counting half (as a pair judged both ways whose
    winner flipped already does). One function, so the treatment can be swapped."""
    return [(item_a, item_b, TIE_WEIGHT), (item_b, item_a, TIE_WEIGHT)]


class MatchLog:
    """Decided comparisons as index arrays over a fixed item list.

    ``comparisons`` are the decisive ones (with a winner); ``ties`` the ties. Both enter the fit: a tie as the
    rows ``tie_matches`` gives, in the same bootstrap group as its pair. ``base`` is each row's weight.
    """

    def __init__(self, item_ids: list, comparisons: list):
        self.item_ids = list(item_ids)
        self.index = {item_id: i for i, item_id in enumerate(self.item_ids)}
        known = [c for c in comparisons if c["item_a"] in self.index and c["item_b"] in self.index]
        self.comparisons = [c for c in known if c.get("winner_item") in self.index]
        self.ties = [c for c in known if c.get("tie") and not c.get("winner_item")]
        winners, losers, pairs, base = [], [], [], []
        for c in self.comparisons:
            loser = c["item_b"] if c["winner_item"] == c["item_a"] else c["item_a"]
            winners.append(self.index[c["winner_item"]])
            losers.append(self.index[loser])
            pairs.append(c["pair_id"])
            base.append(1.0)
        self.n_decisive = len(winners)
        for c in self.ties:
            for won, lost, weight in tie_matches(c["item_a"], c["item_b"]):
                winners.append(self.index[won])
                losers.append(self.index[lost])
                pairs.append(c["pair_id"])
                base.append(weight)
        self.win_idx = np.array(winners, dtype=int)
        self.lose_idx = np.array(losers, dtype=int)
        self.base = np.array(base, dtype=float)
        # Bootstrap unit: both orderings of a pair move together.
        _, self.group = np.unique(np.array(pairs, dtype=int), return_inverse=True) if pairs else (None, np.array([], dtype=int))
        self.n_groups = int(self.group.max()) + 1 if len(self.group) else 0

    @property
    def n(self) -> int:
        return len(self.item_ids)

    def fit(self, weights=None, start=None):
        """Strengths; ``weights`` (one per row, as from the bootstrap) multiply each row's ``base`` weight."""
        w = self.base if weights is None else weights * self.base
        return _fit(self.n, self.win_idx, self.lose_idx, w, start=start)


MIN_VERDICTS = 3  # below this, an item is flagged: its place rests on the other items more than on its own record
EPS = 0.05  # rating points: closer than this counts as equal when ranking (fits stop at about 0.001 apart)


def rank_spans(ratings, eps: float = EPS):
    """Each item's range of ranks when items within ``eps`` rating points share places: ``(lo, hi)`` arrays,
    lo = 1 + items rated more than ``eps`` above, hi = n - items rated more than ``eps`` below. Distinct ratings give lo == hi."""
    r = np.asarray(ratings, dtype=float)
    ordered = np.sort(r)
    n = len(r)
    above = n - np.searchsorted(ordered, r + eps, side="right")
    below = np.searchsorted(ordered, r - eps, side="left")
    return 1 + above, n - below


def sample_scores(log: MatchLog, strengths=None, seed: int = 0, quick: bool = False) -> dict | None:
    """A sample of the sets of scores that could have produced this log (``posterior.sample``), or None when
    there is nothing to sample (no verdicts, or one item). The rows and weights are the fit's own, so a tie is
    the same two half rows in both. ``quick`` takes a smaller sample, for planning and live views.

    A verdict that repeats the judge's earlier answer to the same pair may be a copy of it (``posterior``). A
    copy still counts for the share of all ordered pairs the run has asked.
    """
    n, m = log.n, len(log.win_idx)
    if not m or n < 2:
        return None
    if strengths is None:
        strengths = log.fit()
    rows = log.comparisons
    kinds, sure = posterior.repeat_kinds([c["item_a"] for c in rows], [c["item_b"] for c in rows],
                                         [c["winner_item"] for c in rows],
                                         when=[(c.get("round") or 0, k) for k, c in enumerate(rows)])
    repeats: tuple = (None, (0, 0), 0.0)  # kinds, sure, copy_weight
    if kinds.any() or any(sure):
        asked = {(c["item_a"], c["item_b"]) for c in rows} | {(c["item_a"], c["item_b"]) for c in log.ties}
        repeats = (np.concatenate([kinds, np.zeros(m - len(kinds), dtype=np.int64)]), sure,
                   len(asked) / float(n * (n - 1)))
    size = posterior.QUICK if quick else posterior.FINAL
    return posterior.sample(n, log.win_idx, log.lose_idx, weights=log.base, seed=seed, start=np.log(strengths),
                            kinds=repeats[0], sure=repeats[1], copy_weight=repeats[2], draws=size["draws"],
                            burn=size["burn"], thin=size["thin"])


def compute_results(items: list, comparisons: list, top_n: int | None = None, seed: int = 0,
                    quick: bool = False) -> dict:
    """Leaderboard with ranges, plus diagnostics about how far the judge can be trusted.

    items: dicts with id, and optionally title and n_words.
    comparisons: decided comparisons as dicts with id, round, pair_id, item_a, item_b, winner_item (or tie).
    quick: a smaller sample behind the ranges, for planning and live views where speed matters more than the
    last digit.

    The score and place of each item are the fit's. Its ranges, and every chance (``p_top_n``, ``p_first``,
    ``p_best_within``, ``p_split_below``), are read off a sample of the rankings that could have produced the
    same verdicts (``posterior``). Rows are sorted best first.
    """
    log = MatchLog([it["id"] for it in items], comparisons)
    n = log.n

    strengths = log.fit()
    ratings = to_elo(strengths)
    ranks = ranks_of(ratings)
    point_lo, point_hi = rank_spans(ratings)

    decisive = slice(0, log.n_decisive)
    wins = np.bincount(log.win_idx[decisive], minlength=n)
    losses = np.bincount(log.lose_idx[decisive], minlength=n)
    ties = np.zeros(n, dtype=int)
    for c in log.ties:
        ties[log.index[c["item_a"]]] += 1
        ties[log.index[c["item_b"]]] += 1

    sampled = sample_scores(log, strengths, seed=seed, quick=quick)
    found = None if sampled is None else posterior.ranges(sampled["theta"], won=wins + ties / 2.0,
                                                          lost=losses + ties / 2.0)
    n_draws = 0 if sampled is None else int(sampled["theta"].shape[0])

    leaderboard = []
    for i, item in enumerate(items):
        entry = {
            "item_id": item["id"],
            "title": item.get("title"),
            "n_words": item.get("n_words"),
            "rating": round(float(ratings[i]), 1),
            "rank": int(ranks[i]),
            "wins": int(wins[i]),
            "losses": int(losses[i]),
            "ties": int(ties[i]),
        }
        if found is not None:
            # The score and place shown, and the places an exact tie in the scores shares, sit inside the ranges.
            entry["rating_lo"] = min(round(float(found["rating_lo"][i]), 1), entry["rating"])
            entry["rating_hi"] = max(round(float(found["rating_hi"][i]), 1), entry["rating"])
            entry["rank_lo"] = min(int(found["rank_lo"][i]), entry["rank"], int(point_lo[i]))
            entry["rank_hi"] = max(int(found["rank_hi"][i]), entry["rank"], int(point_hi[i]))
            entry["p_first"] = round(float(np.mean(found["ranks"][:, i] == 1)), 3)
            if top_n:
                entry["p_top_n"] = round(float(np.mean(found["ranks"][:, i] <= top_n)), 3)
        else:
            entry.update(rating_lo=entry["rating"], rating_hi=entry["rating"], rank_lo=1, rank_hi=n, p_first=None)
            if top_n:
                entry["p_top_n"] = None
        entry["few_verdicts"] = entry["wins"] + entry["losses"] + entry["ties"] < MIN_VERDICTS
        # Nothing in the record of an unbeaten (winless) item limits how high (low) it could sit: that end of
        # its score range rests on the other items, not on a verdict.
        entry["open_end"] = ("high" if wins[i] and not losses[i] and not ties[i] else
                             "low" if losses[i] and not wins[i] and not ties[i] else None)
        leaderboard.append(entry)
    leaderboard.sort(key=lambda e: e["rank"])
    if found is not None:
        shown = np.argsort(ranks, kind="stable")
        best_within = np.minimum(1.0, np.cumsum((found["ranks"][:, shown] == 1).mean(axis=0)))
        split = posterior.split_chances(found["ranks"], shown)
        for k, e in enumerate(leaderboard):
            e["p_best_within"] = round(float(best_within[k]), 3)
            e["p_split_below"] = round(float(split[k]), 3) if k < n - 1 else None
    else:
        for e in leaderboard:
            e.update(p_best_within=None, p_split_below=None)

    diagnostics = _diagnostics(log, items, ratings, np.random.default_rng([seed, 1]))
    ordered = None if sampled is None else posterior.pairs_ordered(sampled["theta"], seed)
    diagnostics["pairs_ordered"] = None if ordered is None else round(ordered, 3)
    return {
        "leaderboard": leaderboard,
        "diagnostics": diagnostics,
        "n_draws": n_draws,
        "n_bootstrap": n_draws,  # the name this count had up to 0.4, kept for clients that read it
        "interval": "90%",
    }


def _diagnostics(log: MatchLog, items: list, ratings, rng) -> dict:
    comps = log.comparisons  # decisive only: the checks below are about which text the judge picked
    m = len(comps)
    ties = len(log.ties)
    out = {
        "decided": m,
        "ties": ties,
        "tie_rate": round(ties / (m + ties), 3) if m + ties else None,
        "nudged": sum(1 for c in comps + log.ties if c.get("nudged")),
        "n_items": len(items),
        "first_position_win_rate": None,
        "order_consistency": None,
        "pairs_both_orders": 0,
        "first_shown_won_both": None,
        "second_shown_won_both": None,
        "ranking_agreement": None,
        "split_half_reliability": None,
        "length_correlation": None,
        "upsets": [],
    }
    if not m and not ties:
        return out
    if not m:
        out["split_half_reliability"] = _split_half(log, rng)
        return out

    out["first_position_win_rate"] = round(sum(c["winner_item"] == c["item_a"] for c in comps) / m, 3)

    by_pair: dict = {}
    for c in comps:
        by_pair.setdefault(c["pair_id"], []).append(c)
    tied_pairs = {c["pair_id"] for c in log.ties}  # a pair with a tie in either order says nothing about order
    both = [cs for pair, cs in by_pair.items() if len({c["item_a"] for c in cs}) == 2 and pair not in tied_pairs]
    out["pairs_both_orders"] = len(both)
    if both:
        consistent = sum(len({c["winner_item"] for c in cs}) == 1 for cs in both)
        out["order_consistency"] = round(consistent / len(both), 3)
        # A flip is a pair whose winner changed with the order: the position, not the text, decided it.
        first_both = sum(all(c["winner_item"] == c["item_a"] for c in cs) for cs in both)
        second_both = sum(all(c["winner_item"] == c["item_b"] for c in cs) for cs in both)
        out["first_shown_won_both"] = round(first_both / len(both), 3)
        out["second_shown_won_both"] = round(second_both / len(both), 3)

    # How many verdicts the final ranking gets "right": a ceiling on how much of the
    # judge's behaviour a single quality scale can explain.
    rating_of = {item_id: float(ratings[i]) for item_id, i in log.index.items()}
    agree = 0
    upsets = []
    for c in comps:
        loser = c["item_b"] if c["winner_item"] == c["item_a"] else c["item_a"]
        gap = rating_of[c["winner_item"]] - rating_of[loser]
        if gap >= 0:
            agree += 1
        else:
            upsets.append({"comparison_id": c["id"], "pair_id": c["pair_id"], "winner_item": c["winner_item"],
                           "loser_item": loser, "rating_gap": round(-gap, 1)})
    out["ranking_agreement"] = round(agree / m, 3)
    out["upsets"] = sorted(upsets, key=lambda u: -u["rating_gap"])[:25]

    out["split_half_reliability"] = _split_half(log, rng)

    rho = spearman([it.get("n_words") or 0 for it in items], ratings)
    out["length_correlation"] = None if rho is None else round(rho, 3)
    return out


def _split_half(log: MatchLog, rng) -> float | None:
    """Split the pairs into random halves, rank from each half alone, and correlate."""
    if log.n_groups < 8 or log.n < 4:
        return None
    values = []
    for _ in range(20):
        mask = rng.permutation(log.n_groups) < log.n_groups // 2
        in_half = mask[log.group].astype(float)
        rho = spearman(log.fit(weights=in_half), log.fit(weights=1.0 - in_half))
        if rho is not None:
            values.append(rho)
    return round(float(np.mean(values)), 3) if values else None


def timeline(items: list, comparisons: list) -> list:
    """Ratings after each round, for playback."""
    item_ids = [it["id"] for it in items]
    rounds = sorted({c["round"] for c in comparisons if c.get("winner_item") or c.get("tie")})
    frames = []
    start = None
    for r in rounds:
        log = MatchLog(item_ids, [c for c in comparisons if c["round"] <= r])
        strengths = log.fit(start=start)
        start = strengths
        ratings = to_elo(strengths)
        ranks = ranks_of(ratings)
        frames.append({
            "round": r,
            "comparisons": len(log.comparisons) + len(log.ties),
            "ratings": {item_id: round(float(ratings[i]), 1) for i, item_id in enumerate(item_ids)},
            "ranks": {item_id: int(ranks[i]) for i, item_id in enumerate(item_ids)},
        })
    return frames

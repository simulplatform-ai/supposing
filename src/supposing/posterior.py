"""Ranges from a sample of the rankings that could have produced a run's verdicts.

The model is the one behind the scores: Bradley-Terry, with a prior that gives every item ``a`` wins and ``a``
losses against a par opponent. The scores shown use a fixed, weak prior (``rating.PRIOR``). For the ranges, ``a``
is learnt from the run: items that sit close together are evidence for a tight prior, a judge that separates them
decisively for a loose one. Each draw is a complete set of scores for all items; score ranges, rank ranges and
the chance of any statement ("is first", "is in the top 10") are read off the same draws.

The sampler is the Gibbs sampler of Caron and Doucet (2012) for Bradley-Terry with gamma latent variables. The
par opponent is one more opponent of fixed strength 1, and ``a`` is drawn from its conditional on a grid.

A judge asked the same pair twice often gives its first answer again whatever the texts deserve, so a repeat that
agrees with the earlier answer is not always new evidence. ``repeat_kinds`` finds such verdicts and the sampler
learns from the run how often they are copies (see ``sample``).
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

POINTS = 400 / math.log(10)  # rating points per logit

SPREAD_SCALE = 3.0  # half-normal prior on the spread of true scores, in logits: weak, it only rules out the absurd
COPY_PRIOR = (2.0, 1.0)  # Beta prior on the chance that a repeat is a copy: real judges copy more often than not
JUMP = 3  # the joint move steps ``a`` by up to this many grid points

FINAL = {"draws": 2000, "burn": 200, "thin": 2}  # the sample behind finished results
QUICK = {"draws": 600, "burn": 150, "thin": 3}  # behind planning decisions and live views
CHAINS = 4


def trigamma(x: float) -> float:
    total = 0.0
    while x < 8.0:
        total += 1.0 / (x * x)
        x += 1.0
    y = 1.0 / x
    return total + y * (1 + y * (0.5 + y * (1 / 6.0 - y * y * (1 / 30.0 - y * y / 42.0))))


A_GRID = np.exp(np.linspace(math.log(0.3), math.log(300.0), 70))
SD_GRID = np.array([math.sqrt(2 * trigamma(a)) for a in A_GRID])  # prior sd of a score, in logits
_NORM = np.array([math.lgamma(2 * a) - 2 * math.lgamma(a) for a in A_GRID])
_STEP = np.abs(np.gradient(SD_GRID))
_LOGW = np.log(_STEP * np.exp(-0.5 * (SD_GRID / SPREAD_SCALE) ** 2) / (_STEP * np.exp(-0.5 * (SD_GRID / SPREAD_SCALE) ** 2)).sum())


def _f(theta: np.ndarray) -> np.ndarray:
    """theta - 2 log(1 + exp(theta)), the part of the log prior that multiplies ``a``."""
    mag = np.abs(theta)
    return -mag - 2 * np.log1p(np.exp(-mag))


def sample(n: int, win_idx: Any, lose_idx: Any, weights: Any = None, draws: int = 2000, burn: int = 200,
           thin: int = 2, chains: int = CHAINS, seed: int = 0, start: Any = None, kinds: Any = None,
           sure: Sequence[int] = (0, 0), copy_weight: float = 0.0) -> dict[str, Any]:
    """Draws of the items' centred log-strengths: ``{"theta": draws x n, "a", "copy_same", "copy_other"}``.

    ``win_idx``/``lose_idx``: one row per verdict, as item indices; ``weights``: what each row counts for (a tie
    is two rows of one half). ``start``: log-strengths to start every chain from (the fitted scores).

    ``kinds`` (from ``repeat_kinds``): which rows repeat the judge's earlier answer to the same pair. Such a row
    is, with a chance the run itself reveals (one for each sort of repeat), a copy of that answer and no new
    evidence. ``sure`` counts the repeats that disagreed with the earlier answer: those were fresh for certain.
    ``copy_weight``: what a copy still counts for. The caller sets it to the share of all ordered pairs that the
    run has asked: when every pair has been asked, the judge's settled view of each pair is the thing being
    estimated and a repeat that confirms it counts in full; when few have, a copy says nothing about the pairs
    not asked. ``copy_same`` and ``copy_other`` are the learnt chances, averaged over the draws.
    """
    rng = np.random.default_rng(seed)
    win_idx = np.asarray(win_idx, dtype=np.int64)
    lose_idx = np.asarray(lose_idx, dtype=np.int64)
    m = len(win_idx)
    c = chains
    w = np.ones(m) if weights is None else np.asarray(weights, dtype=float)
    unit = bool(np.all(w == 1.0))
    off = (np.arange(c) * n)[:, None]
    wi = (win_idx[None, :] + off).ravel()
    li = (lose_idx[None, :] + off).ravel()
    shape_rows = np.tile(w, c)
    won = np.tile(np.bincount(win_idx, weights=w, minlength=n) if m else np.zeros(n), (c, 1))
    rep = np.flatnonzero(np.asarray(kinds) > 0) if kinds is not None else np.zeros(0, dtype=np.int64)
    rep_kind = np.asarray(kinds)[rep] if len(rep) else np.zeros(0, dtype=np.int64)
    copy = np.full((c, 3), 0.5)  # the chance that a repeat is a copy, by sort (index 1: same order, 2: other)
    big_w = np.tile(w, (c, 1))  # per chain: what each row counts for in this sweep
    rep_w = (rep[None, :] + (np.arange(c) * m)[:, None]).ravel()
    rep_wi = (win_idx[rep][None, :] + off).ravel()
    rep_li = (lose_idx[rep][None, :] + off).ravel()
    rep_base = np.tile(w[rep], c)
    copy_sum = np.zeros(3)
    theta = np.zeros((c, n)) if start is None else np.tile(np.asarray(start, dtype=float), (c, 1))
    theta = theta - theta.mean(axis=1, keepdims=True)
    lam = np.exp(theta)
    per_chain = int(math.ceil(draws / c))
    out = np.empty((per_chain, c, n))
    a_out = np.empty((per_chain, c))
    total = burn + per_chain * thin
    k = 0
    g = np.full(c, int(np.argmin(np.abs(A_GRID - 2.5))))  # grid index of a, per chain
    top = len(A_GRID) - 1

    def log_prior(th: np.ndarray, gi: np.ndarray) -> np.ndarray:
        return (A_GRID[gi][:, None] * _f(th) + _NORM[gi][:, None]).sum(axis=1) + _LOGW[gi]

    def log_lik(th: np.ndarray) -> np.ndarray:
        return -(big_w * np.logaddexp(0.0, th[:, lose_idx] - th[:, win_idx])).sum(axis=1)

    for s in range(total):
        # a given the scores (the par-opponent latents summed out)
        f = _f(theta).sum(axis=1)
        logp = _LOGW[None, :] + n * _NORM[None, :] + A_GRID[None, :] * f[:, None]
        logp -= logp.max(axis=1, keepdims=True)
        cdf = np.exp(logp).cumsum(axis=1)
        g = np.minimum((cdf < (rng.random(c) * cdf[:, -1])[:, None]).sum(axis=1), top)
        # A joint move that mixes the spread: step a along the grid and stretch every score by the ratio of the
        # prior spreads, accepted by the usual Metropolis rule (the verdicts' likelihood changes).
        to = g + rng.integers(1, JUMP + 1, size=c) * rng.choice((-1, 1), size=c)
        ok = (to >= 0) & (to <= top)
        to = np.clip(to, 0, top)
        ratio = SD_GRID[to] / SD_GRID[g]
        new = theta * ratio[:, None]
        accept = ok & (np.log(rng.random(c)) < log_prior(new, to) + log_lik(new) - log_prior(theta, g)
                       - log_lik(theta) + n * np.log(ratio))
        theta = np.where(accept[:, None], new, theta)
        lam = np.exp(theta)
        g = np.where(accept, to, g)
        a = A_GRID[g]
        a_item = np.broadcast_to(a[:, None], (c, n))
        flat = lam.ravel()
        if len(rep):
            # Each repeat that agrees with the earlier answer: fresh evidence, or a copy? Then the copy chances.
            p_same = flat[rep_wi] / (flat[rep_wi] + flat[rep_li])  # chance of this answer had it been fresh
            r = copy[:, rep_kind].ravel()
            fresh = rng.random(c * len(rep)) < (1 - r) * p_same / (r + (1 - r) * p_same)
            big_w.ravel()[rep_w] = rep_base * np.where(fresh, 1.0, copy_weight)
            fresh = fresh.reshape(c, len(rep))
            for t in (1, 2):
                sel = rep_kind == t
                n_fresh = fresh[:, sel].sum(axis=1)
                copy[:, t] = rng.beta(COPY_PRIOR[0] + sel.sum() - n_fresh, COPY_PRIOR[1] + n_fresh + sure[t - 1])
            shape_rows = big_w.ravel()
            won = np.bincount(wi, weights=shape_rows, minlength=c * n).reshape(c, n)
            # a row that counts for nothing in this sweep has no latent (a gamma of shape 0 is 0)
            z = rng.standard_gamma(shape_rows) / (flat[wi] + flat[li])
        else:
            z = (rng.standard_exponential(c * m) if unit else rng.standard_gamma(shape_rows)) / (flat[wi] + flat[li])
        z0 = rng.standard_gamma(2 * a_item) / (lam + 1.0)
        rate = (np.bincount(wi, weights=z, minlength=c * n) + np.bincount(li, weights=z, minlength=c * n)
                ).reshape(c, n) + z0
        lam = np.maximum(rng.standard_gamma(a_item + won) / rate, 1e-300)
        theta = np.log(lam)
        if s >= burn and (s - burn) % thin == thin - 1:
            out[k] = theta - theta.mean(axis=1, keepdims=True)
            a_out[k] = a
            copy_sum += copy.mean(axis=0)
            k += 1
    return {"theta": out.reshape(per_chain * c, n), "a": a_out.reshape(-1),
            "copy_same": float(copy_sum[1] / max(1, k)), "copy_other": float(copy_sum[2] / max(1, k))}


def repeat_kinds(first_shown: Sequence[Any], second_shown: Sequence[Any], winner: Sequence[Any],
                 when: Sequence[Any] | None = None) -> tuple[np.ndarray, tuple[int, int]]:
    """Which verdicts repeat an earlier answer to the same pair.

    Per verdict: 0 counts in full (the first time a pair is asked, and any repeat that disagrees with the earlier
    answer); 1 names the same winner as the judge's first answer to this pair in this order; 2 is the first time
    the pair is asked in this order and names the same winner as the first answer in the other order. Also
    returns how many repeats of each sort disagreed. ``when`` orders the verdicts in time (default: as given).
    """
    m = len(winner)
    order = range(m) if when is None else sorted(range(m), key=lambda k: when[k])
    kinds = np.zeros(m, dtype=np.int64)
    first: dict[tuple[Any, Any], Any] = {}
    sure = [0, 0]
    for k in order:
        key, other = (first_shown[k], second_shown[k]), (second_shown[k], first_shown[k])
        if key in first:
            if winner[k] == first[key]:
                kinds[k] = 1
            else:
                sure[0] += 1
            continue
        if other in first:
            if winner[k] == first[other]:
                kinds[k] = 2
            else:
                sure[1] += 1
        first[key] = winner[k]
    return kinds, (sure[0], sure[1])


LEVEL = 0.90  # every range holds at least this share of the item's draws
LEAN_TO = 0.01  # far from the middle, the share of draws left beyond the outer end of a range
LEAN_OVER = 0.5  # the pull (see ``position``) at which the lean is complete
OPEN_INNER = 0.03  # an item with no verdict against it: the share of draws left beyond its inner end


def tails(theta: np.ndarray, won: Any = None, lost: Any = None) -> tuple[np.ndarray, np.ndarray]:
    """For each item, the share of its draws left below and above its range: ``(low, high)``.

    In the middle of the pack the two are 5% each. Away from the middle the range leans outward: less is left
    beyond the outer end, down to 1%. The method pulls extreme items toward the pack, so when the range of one of
    the truly best or worst items misses, the truth is nearly always further out. The lean is a straight line in
    the item's pull (``position``): no item is treated differently from its neighbour.

    To keep the range at 90% the inner end would move out by as much. It does so only as far as the item has
    verdicts against it. ``won``/``lost`` are each item's verdicts won and lost (a tie is half of each); the
    verdicts against the side an item is on (losses above the middle, wins below) are what its record says about
    its outer side. An item with none tends to be placed too far out, so it keeps 3% beyond its inner end; with
    ``k`` against it the inner share is ``k / (k + 1)`` of the way from 3% to the share that makes 90%. Such a
    range holds a little more than 90% of the draws (94 to 96% for an unbeaten item far from the middle).
    Without ``won`` and ``lost`` every range holds 90%.
    """
    n = theta.shape[1]
    tail = (1 - LEVEL) / 2
    if n < 2:
        return np.full(n, tail), np.full(n, tail)
    where, pull = position(theta)
    outer = LEAN_TO + (tail - LEAN_TO) * np.clip(1 - pull / LEAN_OVER, 0.0, 1.0)
    inner = 2 * tail - outer
    if won is not None and lost is not None:
        against = np.where(where > 0, np.asarray(lost, dtype=float), np.asarray(won, dtype=float))
        inner = OPEN_INNER + (inner - OPEN_INNER) * against / (against + 1.0)
    return np.where(where > 0, inner, outer), np.where(where > 0, outer, inner)


def position(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where each item sits and how hard the method pulls it toward the pack: ``(where, pull)``.

    ``where`` is the item's middle draw in units of the pack's spread (0: the middle of the pack). ``pull`` is
    that distance times the item's own uncertainty, over the share of its distance the pull leaves in place.
    """
    pack = float(theta.std(axis=1).mean()) or 1e-9  # how spread out the items are, in logits
    where = np.median(theta, axis=0) / pack
    post = theta.std(axis=0) / pack
    kept = np.clip(1 - post ** 2, 0.2, 1.0)  # how much of the pull is left: 1 means none
    return where, np.abs(where) * post / kept


def ranges(theta: np.ndarray, won: Any = None, lost: Any = None) -> dict[str, np.ndarray]:
    """Score ranges, rank draws and rank ranges from draws of the centred log-strengths.

    ``rating_lo``/``rating_hi`` and ``rank_lo``/``rank_hi`` per item, and ``ranks`` (draws x n, 1 = best). The
    ends of a rank range are whole places, taken so that the range holds at least its share of the draws.
    """
    d, n = theta.shape
    ratings = 1500 + POINTS * theta
    ranks = np.empty((d, n), dtype=np.int32)
    by = np.argsort(-ratings, axis=1, kind="stable")
    np.put_along_axis(ranks, by, np.arange(1, n + 1, dtype=np.int32)[None, :], axis=1)
    low, high = tails(theta, won, lost)
    lo_k = np.floor(low * d).astype(int)
    hi_k = np.minimum(d - 1, np.ceil((1 - high) * d).astype(int) - 1)
    cols = np.arange(n)
    order = np.sort(ratings, axis=0)
    rank_sorted = np.sort(ranks, axis=0)
    # a high score is a low rank number, so the rank range takes its ends from the opposite tails
    r_lo_k = np.floor(high * d).astype(int)
    r_hi_k = np.minimum(d - 1, np.ceil((1 - low) * d).astype(int) - 1)
    return {"rating_lo": order[lo_k, cols], "rating_hi": order[hi_k, cols], "ranks": ranks,
            "rank_lo": rank_sorted[r_lo_k, cols], "rank_hi": rank_sorted[r_hi_k, cols]}


def split_chances(ranks: np.ndarray, shown: np.ndarray) -> np.ndarray:
    """For k = 1..n-1: the share of draws in which the first k shown items are exactly the best k."""
    n = ranks.shape[1]
    worst_so_far = np.maximum.accumulate(ranks[:, shown], axis=1)
    return (worst_so_far[:, :-1] == np.arange(1, n)[None, :]).mean(axis=0)


SURE = 0.95  # a pair counts as ordered when one item outranks the other in at least this share of the draws
PAIRS_SAMPLED = 10000  # above this many pairs, a random sample of them is checked


def pairs_ordered(theta: np.ndarray, seed: int = 0) -> float | None:
    """The share of pairs of items whose order the draws agree on (one outranks the other in at least 95% of
    them). Near 0: the verdicts do not separate these items. None with fewer than two items."""
    d, n = theta.shape
    total = n * (n - 1) // 2
    if total < 1:
        return None
    if total <= PAIRS_SAMPLED:
        first, second = np.triu_indices(n, 1)
    else:
        rng = np.random.default_rng([seed, 2])
        first = rng.integers(0, n, PAIRS_SAMPLED)
        second = (first + rng.integers(1, n, PAIRS_SAMPLED)) % n
    ordered = 0
    for at in range(0, len(first), 2000):
        above = (theta[:, first[at:at + 2000]] > theta[:, second[at:at + 2000]]).mean(axis=0)
        ordered += int(((above >= SURE) | (above <= 1 - SURE)).sum())
    return ordered / float(len(first))

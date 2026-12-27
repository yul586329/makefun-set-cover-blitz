#!/usr/bin/env python3
"""Exact minimum set cover.

Input (stdin, whitespace separated):
    T
    for each case:  U M
                    M lines: k e1 e2 ... ek   (elements in [0, U))
Output: one integer per case -- the size of a minimum subfamily whose
union is {0..U-1}, or -1 if impossible.

Method (exact, stdlib only):
  * bitmask representation (Python ints, U <= 40);
  * reductions: duplicate / empty sets dropped, dominated sets dropped
    (A subset of B), dominated elements dropped (every set covering b
    also covers a  =>  a is redundant);
  * upper bound: deterministic greedy + randomised greedy restarts with
    redundant-set removal;
  * branch and bound (hitting-set style): branch on the uncovered
    element with the fewest covering sets (forced moves fall out
    naturally), children ordered by gain; lower bounds from (i) a
    greedy maximal packing of uncovered elements no two of which share
    a set, (ii) ceil(|uncovered| / max gain), and (iii) at shallow
    depth a fractional-packing (LP-dual) bound; memoisation on the
    uncovered mask.
"""
import sys
import random
import time

sys.setrecursionlimit(10000)


def _popcount(x):
    return x.bit_count()


def _greedy(sets, target, rng=None, noise=0.0):
    """Greedy cover of `target`; returns list of set indices or None."""
    uncovered = target
    chosen = []
    avail = list(range(len(sets)))
    while uncovered:
        best_i = -1
        best_score = -1.0
        for i in avail:
            gain = (sets[i] & uncovered).bit_count()
            if gain == 0:
                continue
            score = gain
            if rng is not None and noise:
                score = gain * (1.0 + noise * rng.random())
            if score > best_score:
                best_score = score
                best_i = i
        if best_i < 0:
            return None
        chosen.append(best_i)
        uncovered &= ~sets[best_i]
        avail.remove(best_i)
    # Remove redundant sets (latest first tends to keep early big sets).
    for idx in range(len(chosen) - 1, -1, -1):
        rest = 0
        for j, c in enumerate(chosen):
            if j != idx:
                rest |= sets[c]
        if rest & target == target:
            chosen.pop(idx)
    return chosen


def solve_one(U, raw_sets):
    if U == 0:
        return 0
    full = (1 << U) - 1
    sets = []
    seen = set()
    union = 0
    for s in raw_sets:
        m = s & full
        union |= m
        if m and m not in seen:
            seen.add(m)
            sets.append(m)
    if union != full:
        return -1

    # --- dominated elements -------------------------------------------------
    # cov[e] = bitmask over set indices covering e.  If cov[b] <= cov[a]
    # (subset) then covering b automatically covers a: a is redundant.
    # Keep only elements whose coverer set is inclusion-minimal (one of
    # each equal class).
    cov = [0] * U
    for i, s in enumerate(sets):
        m = s
        while m:
            lsb = m & -m
            cov[lsb.bit_length() - 1] |= 1 << i
            m ^= lsb
    keep_mask = 0
    for a in range(U):
        dominated = False
        for b in range(U):
            if b == a:
                continue
            if cov[b] | cov[a] == cov[a] and (cov[b] != cov[a] or b < a):
                dominated = True
                break
        if not dominated:
            keep_mask |= 1 << a
    target = keep_mask
    sets = [s & target for s in sets]
    sets = [s for s in sets if s]
    # dedupe again after masking
    sets = list(dict.fromkeys(sets))

    # --- dominated sets ------------------------------------------------------
    # Drop A if some other set B strictly contains A.  Sort by size desc so
    # containers are seen first; equal sets already deduped.
    sets.sort(key=_popcount, reverse=True)
    kept = []
    for s in sets:
        if any(s | k == k for k in kept):
            continue
        kept.append(s)
    sets = kept
    M = len(sets)

    # coverers[e] = list of set indices covering e (only kept elements)
    elems = [e for e in range(U) if (target >> e) & 1]
    coverers = {e: [i for i, s in enumerate(sets) if (s >> e) & 1]
                for e in elems}
    # neighbour[e] = union of sets covering e (elements that share a set
    # with e); used by the packing lower bound.
    neighbour = {}
    for e in elems:
        nb = 0
        for i in coverers[e]:
            nb |= sets[i]
        neighbour[e] = nb & target

    # --- upper bound ---------------------------------------------------------
    best_sol = _greedy(sets, target)
    best = len(best_sol)

    # --- lower bound helpers --------------------------------------------------
    def packing_bound(uncovered):
        """Greedy maximal packing: elements pairwise sharing no set each
        need a distinct set.  Pick the element whose neighbourhood kills
        the fewest uncovered elements first (better packing)."""
        cnt = 0
        u = uncovered
        while u:
            # choose element minimising |neighbour & u|
            m = u
            best_e = -1
            best_kill = 1 << 30
            while m:
                lsb = m & -m
                e = lsb.bit_length() - 1
                kill = (neighbour[e] & u).bit_count()
                if kill < best_kill:
                    best_kill = kill
                    best_e = e
                    if kill == 1:
                        break
                m ^= lsb
            cnt += 1
            u &= ~neighbour[best_e]
        return cnt

    # Elements ordered by fewest coverers first: good order for the dual
    # greedy below (most constrained elements claim weight first).
    elems_by_cov = sorted(elems, key=lambda e: len(coverers[e]))

    def dual_bound(uncovered):
        """Fractional packing (LP-dual) bound: greedily assign weights
        w_e >= 0 with sum_{e in S} w_e <= 1 for every set S; then any
        cover has size >= ceil(sum w).  Generalises the 0/1 packing."""
        residual = [1.0] * M
        total = 0.0
        for e in elems_by_cov:
            if not (uncovered >> e) & 1:
                continue
            delta = 1.0
            for i in coverers[e]:
                if residual[i] < delta:
                    delta = residual[i]
            if delta > 0.0:
                total += delta
                for i in coverers[e]:
                    residual[i] -= delta
        # ceil with epsilon guard against float dust
        return int(total + 1.0 - 1e-9) if total > int(total) + 1e-9 \
            else int(total + 1e-9)

    def lower_bound(uncovered, use_dual=True):
        if not uncovered:
            return 0
        max_gain = 0
        for s in sets:
            g = (s & uncovered).bit_count()
            if g > max_gain:
                max_gain = g
        need = (uncovered).bit_count()
        lb = -(-need // max_gain) if max_gain else 1 << 30
        pb = packing_bound(uncovered)
        if pb > lb:
            lb = pb
        if use_dual:
            db = dual_bound(uncovered)
            if db > lb:
                lb = db
        return lb

    root_lb = lower_bound(target)
    if root_lb >= best:
        return best
    # Randomised greedy restarts only while a gap remains, tightly capped:
    # a better incumbent prunes the search far more than it costs here.
    rng = random.Random(0xC0FFEE + U * 131 + M)
    deadline = time.perf_counter() + 0.008
    tries = 0
    while best > root_lb and tries < 200 and time.perf_counter() < deadline:
        sol = _greedy(sets, target, rng=rng, noise=0.6)
        if sol is not None and len(sol) < best:
            best = len(sol)
            best_sol = sol
        tries += 1
    if root_lb >= best:
        return best

    # --- branch and bound ------------------------------------------------------
    memo = {}          # uncovered mask -> smallest depth already explored
    best_ref = [best]

    # Order sets once by size; children re-sorted by gain at each node.
    def dfs(uncovered, depth):
        if not uncovered:
            if depth < best_ref[0]:
                best_ref[0] = depth
            return
        if depth + 1 >= best_ref[0]:
            return  # need >= 1 more set; cannot beat the incumbent
        prev = memo.get(uncovered)
        if prev is not None and prev <= depth:
            return
        memo[uncovered] = depth
        if depth + lower_bound(uncovered, use_dual=depth <= 1) >= best_ref[0]:
            return
        # Branch on uncovered element with fewest covering sets.
        m = uncovered
        branch_e = -1
        branch_cov = None
        while m:
            lsb = m & -m
            e = lsb.bit_length() - 1
            c = coverers[e]
            if branch_cov is None or len(c) < len(branch_cov):
                branch_e = e
                branch_cov = c
                if len(c) <= 2:
                    break
            m ^= lsb
        children = sorted(branch_cov,
                            key=lambda i: -(sets[i] & uncovered).bit_count())
        seen_child = set()
        for i in children:
            child = uncovered & ~sets[i]
            if child in seen_child:
                continue
            seen_child.add(child)
            dfs(child, depth + 1)

    dfs(target, 0)
    return best_ref[0]


def solve() -> None:
    data = list(map(int, sys.stdin.buffer.read().split()))
    if not data:
        return
    it = iter(data)
    t = next(it)
    out = []
    pos = 1
    n = len(data)
    for _ in range(t):
        if pos >= n:
            break
        U = data[pos]; M = data[pos + 1]; pos += 2
        raw = []
        for _ in range(M):
            if pos >= n:
                raw.append(0)
                continue
            k = data[pos]; pos += 1
            mask = 0
            for _ in range(k):
                if pos < n:
                    e = data[pos]; pos += 1
                    if 0 <= e < U:
                        mask |= 1 << e
            raw.append(mask)
        out.append(str(solve_one(U, raw)))
    sys.stdout.write("\n".join(out) + ("\n" if out else ""))


if __name__ == "__main__":
    solve()

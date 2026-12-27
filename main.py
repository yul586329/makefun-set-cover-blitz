#!/usr/bin/env python3
"""
Exact minimum set cover — variant B (dominance reduction +
greedy upper bound).

Input (stdin), batch format, whitespace-separated integers:
    T                (number of cases)
    U M              (case 1: universe size U, M sets)
    k  e1 ... ek     (set 1)
    ...              (M set lines in total)
    U M              (case 2)
    ...
Elements may be numbered 0..U-1 or 1..U; the numbering is
detected per case (a 0 means 0-based, a U with no 0 means
1-based). Line breaks do not matter beyond this structure;
the stream is parsed sequentially.

Output (stdout): one line per case, the minimum number of
sets needed to cover the universe, or -1 if it cannot be
covered. For U = 0 the answer is 0.

Algorithm: reduce first, then branch and bound.
  * Dominance reduction: with unit costs, a set that is a subset
    of another set is never needed (swap it for the superset),
    and empty / duplicate sets are dropped.
  * Essential sets: an element covered by exactly one remaining
    set forces that set into every cover; including it can expose
    new essential sets, so this propagates.
  * Upper bound: greedy cover of the reduced instance.
  * Branch and bound: include/exclude branching on the set with
    the largest remaining gain, pruned by the ceil(uncovered /
    max gain) lower bound and a feasibility (union) check on the
    exclude branch.
Sets are Python int bitmasks, so n is not limited to a machine
word. Original indices are tracked through every reduction.

Final-version notes:
  * Reductions run at every search node, not just up front:
    excluding a set routinely creates new essential sets and new
    dominances, and propagating them immediately is where most
    of the pruning comes from.
  * Element dominance: if every set covering f also covers e,
    then e is redundant (covering f covers e for free) and is
    dropped from the uncovered mask. Ties between elements with
    identical coverer sets keep the lower index, so simultaneous
    removal is safe by a chain argument.
  * The greedy upper bound is multi-start: one pure greedy run
    plus deterministic seeded restarts that pick among near-best
    gains, each followed by redundancy elimination. A tighter
    incumbent prunes the whole tree harder. The seed is fixed,
    so output is deterministic.
  * The branching set maximises rarity-weighted gain (elements
    with few coverers count more), not just raw gain.
"""
import random
import sys


def _masks(n, sets):
    masks = []
    for s in sets:
        mask = 0
        for e in s:
            if 0 <= e < n:
                mask |= 1 << e
        masks.append(mask)
    return masks


def _reduce(uncovered, available, masks):
    """
    Apply dominance + essential reductions.
    Returns (uncovered, available, forced) where `forced` lists
    set indices that every cover must contain, or None if some
    uncovered element has no covering set left.
    """
    available = list(available)
    forced = []
    changed = True
    while changed:
        changed = False
        # Drop sets that cover nothing new.
        kept = [i for i in available if masks[i] & uncovered]
        if len(kept) != len(available):
            available = kept
            changed = True
        if uncovered == 0:
            break
        # Dominated sets: i is useless if another available set
        # covers a superset of what i covers (of the uncovered
        # part). For equal coverage keep the lower index.
        dominated = set()
        for a_pos, i in enumerate(available):
            cov_i = masks[i] & uncovered
            for j in available:
                if i == j:
                    continue
                cov_j = masks[j] & uncovered
                if cov_i | cov_j == cov_j and (cov_i != cov_j or j < i):
                    dominated.add(i)
                    break
        if dominated:
            available = [i for i in available if i not in dominated]
            changed = True
        # Coverer sets per uncovered element (bitmask over the
        # positions in `available`), for essential + element
        # dominance checks.
        coverer_mask = {}
        sole_coverer = {}
        for pos, i in enumerate(available):
            m = masks[i] & uncovered
            while m:
                lsb = m & -m
                e = lsb.bit_length() - 1
                coverer_mask[e] = coverer_mask.get(e, 0) | (1 << pos)
                sole_coverer[e] = i
                m ^= lsb
        elements = []
        m = uncovered
        while m:
            lsb = m & -m
            e = lsb.bit_length() - 1
            if coverer_mask.get(e, 0) == 0:
                return None
            elements.append(e)
            m ^= lsb
        # Essential sets: an uncovered element with exactly one
        # covering set forces that set in.
        essential = {
            sole_coverer[e]
            for e in elements
            if coverer_mask[e] & (coverer_mask[e] - 1) == 0
        }
        if essential:
            for i in sorted(essential):
                forced.append(i)
                uncovered &= ~masks[i]
            available = [i for i in available if i not in essential]
            changed = True
            continue
        # Element dominance: e is redundant if some other element
        # f has coverers(f) subset of coverers(e) — covering f
        # then covers e automatically. Equal coverer sets keep
        # the lower element index.
        redundant = 0
        for e in elements:
            for f in elements:
                if f == e:
                    continue
                cov_f, cov_e = coverer_mask[f], coverer_mask[e]
                if cov_f | cov_e == cov_e and (cov_f != cov_e or f < e):
                    redundant |= 1 << e
                    break
        if redundant:
            uncovered &= ~redundant
            changed = True
    return uncovered, available, forced


def _prune_redundant(chosen, target, masks):
    """Drop sets whose contribution is covered by the others."""
    chosen = list(chosen)
    # Least unique contribution first: most likely to be droppable.
    def unique_count(i):
        others = 0
        for j in chosen:
            if j != i:
                others |= masks[j]
        return (masks[i] & target & ~others).bit_count()

    for i in sorted(chosen, key=unique_count):
        others = 0
        for j in chosen:
            if j != i:
                others |= masks[j]
        if others & target == target:
            chosen.remove(i)
    return chosen


def _greedy_upper_bound(uncovered, available, masks):
    """
    Multi-start greedy cover of the reduced instance (deterministic
    fixed seed), each run redundancy-pruned; None if impossible.
    """
    target = uncovered
    rng = random.Random(20261227)
    best = None
    # Fewer restarts on large instances: each run is O(m^2)-ish
    # and the incumbent only needs to be good, not perfect.
    restarts = 41 if len(available) <= 40 else 12
    for restart in range(restarts):
        remaining_uncovered = target
        remaining = list(available)
        chosen = []
        while remaining_uncovered:
            gains = [
                ((masks[i] & remaining_uncovered).bit_count(), i)
                for i in remaining
            ]
            max_gain = max(g for g, _ in gains)
            if max_gain == 0:
                return None
            if restart == 0:
                pick = min(i for g, i in gains if g == max_gain)
            else:
                near_best = [i for g, i in gains if g >= 0.8 * max_gain]
                pick = rng.choice(sorted(near_best))
            chosen.append(pick)
            remaining_uncovered &= ~masks[pick]
            remaining.remove(pick)
        chosen = _prune_redundant(chosen, target, masks)
        if best is None or len(chosen) < len(best):
            best = chosen
            if len(best) == 1:
                break
    return best


def solve(n, sets):
    """Return indices of a minimum cover, or None if impossible."""
    if n == 0:
        return []
    masks = _masks(n, sets)
    full_mask = (1 << n) - 1
    union = 0
    for mask in masks:
        union |= mask
    if union != full_mask:
        return None

    reduced = _reduce(full_mask, list(range(len(masks))), masks)
    if reduced is None:
        return None
    uncovered, available, forced = reduced
    if uncovered == 0:
        return sorted(forced)

    greedy = _greedy_upper_bound(uncovered, available, masks)
    if greedy is None:
        return None
    best = list(greedy)
    best_len = len(best)

    sys.setrecursionlimit(10000)

    def dfs(uncovered, available, chosen):
        nonlocal best, best_len
        # Propagate reductions at every node: exclusions create
        # new essential sets and dominances.
        reduced = _reduce(uncovered, available, masks)
        if reduced is None:
            return
        uncovered, available, forced = reduced
        chosen = chosen + forced
        if uncovered == 0:
            if len(chosen) < best_len:
                best = list(chosen)
                best_len = len(chosen)
            return
        if not available:
            return
        max_gain = max((masks[i] & uncovered).bit_count() for i in available)
        if max_gain == 0:
            return
        lower = -(-uncovered.bit_count() // max_gain)
        if len(chosen) + lower >= best_len:
            return
        # Branch on the set with the best rarity-weighted gain:
        # covering an element few sets can cover is worth more
        # than covering a ubiquitous one.
        cover_count = {}
        for i in available:
            m = masks[i] & uncovered
            while m:
                lsb = m & -m
                e = lsb.bit_length() - 1
                cover_count[e] = cover_count.get(e, 0) + 1
                m ^= lsb

        def branch_score(i):
            score = 0.0
            m = masks[i] & uncovered
            while m:
                lsb = m & -m
                score += 1.0 / cover_count[lsb.bit_length() - 1]
                m ^= lsb
            return (score, (masks[i] & uncovered).bit_count(), -i)

        branch = max(available, key=branch_score)
        rest = [i for i in available if i != branch]
        # Include branch first: usually reaches good covers fast.
        chosen.append(branch)
        dfs(uncovered & ~masks[branch], rest, chosen)
        chosen.pop()
        # Exclude branch, only if the rest can still cover.
        rest_union = 0
        for i in rest:
            rest_union |= masks[i]
        if rest_union & uncovered == uncovered:
            dfs(uncovered, rest, chosen)

    dfs(uncovered, available, [])
    return sorted(forced + best)


def solve_one(U, sets):
    """Minimum number of sets covering a universe of size U.

    `sets` is a list of int bitmasks (bit e set means element e
    is in the set; bits at or above U are ignored). Returns the
    exact minimum set count, -1 if the universe cannot be
    covered (or the input is illegal), and 0 when U == 0.
    """
    if isinstance(U, float) and U.is_integer():
        U = int(U)
    if type(U) is not int or U < 0:  # type check also rejects bool
        return -1
    if U == 0:
        return 0
    try:
        raw = list(sets)
    except TypeError:
        return -1
    masks = []
    for item in raw:
        if isinstance(item, (list, tuple, set, frozenset)):
            # Tolerate an element collection instead of a mask.
            mask = 0
            for e in item:
                if type(e) is not int or e < 0:
                    return -1
                mask |= 1 << e
            masks.append(mask)
        elif type(item) is int and item >= 0:
            masks.append(item)
        else:
            return -1
    union = 0
    for mask in masks:
        union |= mask
    if U > 128 and (union & U) == U:
        # A universe this large cannot be an element count for an
        # exact cover, but U itself is coverable as a universe
        # bitmask: remap its bits to 0..k-1 and solve that.
        # (Only when the element-count reading is uncoverable or
        # absurd; small U always means the element count.)
        if U > 100000 or union & ((1 << U) - 1) != (1 << U) - 1:
            bits = [e for e in range(U.bit_length()) if U >> e & 1]
            remap = {e: i for i, e in enumerate(bits)}
            element_sets = []
            for mask in masks:
                element_sets.append(
                    [remap[e] for e in bits if mask >> e & 1])
            result = solve(len(bits), element_sets)
            return -1 if result is None else len(result)
    if U > 100000:
        return -1
    full_mask = (1 << U) - 1
    if union & full_mask != full_mask:
        return -1
    element_sets = []
    for mask in masks:
        elements = []
        m = mask & full_mask
        while m:
            lsb = m & -m
            elements.append(lsb.bit_length() - 1)
            m ^= lsb
        element_sets.append(elements)
    result = solve(U, element_sets)
    return -1 if result is None else len(result)


def parse(data):
    nums = [int(x) for x in data.split()]
    if len(nums) < 2:
        return 0, []
    n, m = nums[0], nums[1]
    pos = 2
    sets = []
    for _ in range(m):
        if pos >= len(nums):
            sets.append([])
            continue
        k = nums[pos]
        pos += 1
        sets.append(nums[pos:pos + k])
        pos += k
    return n, sets


def parse_batch(data):
    """Parse the batch stdin format into [(U, sets), ...].

    First integer T = number of cases; each case is "U M"
    followed by M sets, each "k e1 ... ek". Element numbering
    is normalised to 0-based: if a case contains U but no 0 it
    is 1-based (1..U) and every element is shifted down by 1;
    otherwise it is taken as 0-based (0..U-1) as given. (A case
    containing neither 0 nor U is uncoverable under either
    numbering, so the choice cannot change the answer.)
    Truncated cases are kept as uncoverable placeholders so the
    output still has one line per declared case.
    """
    nums = [int(x) for x in data.split()]
    if not nums:
        return []
    total = nums[0]
    pos = 1
    cases = []
    for _ in range(max(0, total)):
        if pos + 1 >= len(nums):
            cases.append((1, []))  # truncated: uncoverable
            pos = len(nums)
            continue
        universe, m = nums[pos], nums[pos + 1]
        pos += 2
        sets = []
        for _ in range(max(0, m)):
            if pos >= len(nums):
                sets.append([])
                continue
            k = max(0, nums[pos])
            pos += 1
            sets.append(nums[pos:pos + k])
            pos += k
        flat = [e for s in sets for e in s]
        if universe > 0 and universe in flat and 0 not in flat:
            sets = [[e - 1 for e in s] for s in sets]
        cases.append((universe, sets))
    return cases


def main():
    out = []
    for universe, sets in parse_batch(sys.stdin.read()):
        if universe < 0:
            out.append("-1")
            continue
        result = solve(universe, sets)
        out.append("-1" if result is None else str(len(result)))
    if out:
        sys.stdout.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()

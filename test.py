#!/usr/bin/env python3
"""
Tests for exact set cover, variant B (dominance reduction +
greedy upper bound).

Input format under test (stdin, whitespace-separated integers):
    n m
    k1 e...e     set 0 has k1 elements (0-based, in [0, n))
    k2 e...e     set 1
    ...
Output: minimum set count on line 1, the chosen set indices on
line 2, or -1 alone when covering is impossible.

Correctness is checked against brute-force enumeration over all
subsets of sets on many random small instances, plus cases built
to exercise dominance (subset/duplicate sets), essential-set
chains, and a CLI round-trip.
"""
import itertools
import random
import subprocess
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from main import solve


def brute_force(n, sets):
    universe = set(range(n))
    for r in range(len(sets) + 1):
        for combo in itertools.combinations(range(len(sets)), r):
            covered = set()
            for i in combo:
                covered |= set(sets[i])
            if covered >= universe:
                return r
    return None


def check(n, sets):
    result = solve(n, sets)
    expected = brute_force(n, sets)
    if expected is None:
        assert result is None, (n, sets, result)
        return
    assert result is not None, (n, sets)
    assert len(result) == expected, (n, sets, result, expected)
    assert len(set(result)) == len(result), "duplicate set index"
    covered = set()
    for i in result:
        assert 0 <= i < len(sets)
        covered |= set(sets[i])
    assert covered >= set(range(n)), (n, sets, result)


def main():
    # Edge cases.
    check(0, [])
    check(0, [[], []])
    check(1, [[0]])
    check(3, [[0], [1]])               # impossible
    check(4, [[0, 1], [2, 3], [0, 1, 2, 3], []])
    # Dominance: subsets and duplicates must not break optimality
    # or index reporting.
    check(4, [[0], [0, 1], [0, 1], [2], [2, 3], [0, 1, 2, 3]])
    check(5, [[0, 1], [0], [1], [2, 3, 4], [2, 3], [4], [0, 1, 2, 3, 4]])
    # Essential chain: element 0 only in set 0, which then makes
    # element 3 essential to set 2, and so on.
    check(6, [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5]])
    check(6, [[0, 1, 2], [3, 4, 5], [0, 3], [1, 4], [2, 5]])
    # Greedy trap: greedy needs 3, optimum is 2.
    check(6, [[0, 1, 2, 3], [0, 1, 4], [2, 3, 5], [4], [5]])

    # Random small instances vs brute force.
    rng = random.Random(20261227)
    trials = 0
    for _ in range(300):
        n = rng.randint(0, 11)
        m = rng.randint(0, 14)
        sets = [[e for e in range(n) if rng.random() < 0.35]
                for _ in range(m)]
        check(n, sets)
        trials += 1
    # Instances seeded with subset/duplicate sets to stress the
    # dominance reduction.
    for _ in range(150):
        n = rng.randint(4, 12)
        base = [[e for e in range(n) if rng.random() < 0.5]
                for _ in range(rng.randint(4, 8))]
        sets = list(base)
        for s in base:
            if s and rng.random() < 0.8:
                sets.append(sorted(rng.sample(s, rng.randint(0, len(s)))))
            if rng.random() < 0.4:
                sets.append(list(s))
        rng.shuffle(sets)
        check(n, sets)
        trials += 1

    # CLI round-trip.
    here = __file__.rsplit("/", 1)[0]
    proc = subprocess.run(
        [sys.executable, here + "/main.py"],
        input="6 5\n4 0 1 2 3\n3 0 1 4\n3 2 3 5\n1 4\n1 5\n",
        capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    lines = proc.stdout.strip().splitlines()
    assert lines[0] == "2", proc.stdout
    assert sorted(int(x) for x in lines[1].split()) == [1, 2]

    proc = subprocess.run(
        [sys.executable, here + "/main.py"],
        input="3 2\n1 0\n1 1\n",
        capture_output=True, text=True, timeout=30)
    assert proc.stdout.strip() == "-1"

    print(f"set-cover-b: all tests passed ({trials} random instances "
          "matched brute force)")


if __name__ == "__main__":
    main()

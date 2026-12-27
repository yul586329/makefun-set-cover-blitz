#!/usr/bin/env python3
"""Tests for main.py: brute-force cross-check on small cases + large-case
performance.  Run: python3 test.py"""
import itertools
import random
import subprocess
import sys
import time

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from main import solve_one


def brute(U, sets):
    full = (1 << U) - 1
    for r in range(len(sets) + 1):
        for combo in itertools.combinations(sets, r):
            u = 0
            for s in combo:
                u |= s
            if u == full:
                return r
    return -1


def mask(elems):
    m = 0
    for e in elems:
        m |= 1 << e
    return m


def check(U, sets, label=""):
    got = solve_one(U, sets)
    want = brute(U, sets)
    assert got == want, f"{label} U={U} sets={sets}: got {got}, want {want}"
    return got


def main():
    # --- edge cases -------------------------------------------------------
    assert solve_one(0, []) == 0
    assert solve_one(1, [0]) == -1
    assert solve_one(3, [mask([0, 1, 2])]) == 1
    assert solve_one(3, [mask([0]), mask([1])]) == -1
    assert solve_one(4, [mask([0, 1]), mask([2, 3]), mask([0, 1, 2, 3])]) == 1
    assert solve_one(4, [mask([0, 1]), mask([1, 2]), mask([2, 3])]) == 2
    print("edge cases ok")

    # --- random small vs brute force --------------------------------------
    rng = random.Random(12345)
    n = 0
    for trial in range(4000):
        U = rng.randint(0, 14)
        M = rng.randint(0, 16)
        p = rng.choice([0.1, 0.2, 0.3, 0.5, 0.7])
        sets = []
        for _ in range(M):
            sets.append(mask([e for e in range(U) if rng.random() < p]))
        check(U, sets, f"random#{trial}")
        n += 1
    # structured: fixed set size
    for trial in range(2000):
        U = rng.randint(1, 16)
        M = rng.randint(0, 18)
        k = rng.randint(1, max(1, U // 2))
        sets = [mask(rng.sample(range(U), min(k, U))) for _ in range(M)]
        check(U, sets, f"ksize#{trial}")
        n += 1
    print(f"brute-force cross-check ok ({n} cases)")

    # --- stdin/stdout format ----------------------------------------------
    inp = "3\n4 3\n2 0 1\n2 2 3\n4 0 1 2 3\n3 2\n1 0\n1 1\n0 0\n"
    here = __file__.rsplit("/", 1)[0]
    r = subprocess.run([sys.executable, here + "/main.py"], input=inp,
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["1", "-1", "0"], r.stdout
    print("stdin/stdout format ok")

    # --- large-case performance (U=40, M=64) -------------------------------
    print("large cases U=40 M=64:")
    for label, gen in [
        ("p=0.15", lambda r: mask([e for e in range(40) if r.random() < 0.15])),
        ("p=0.25", lambda r: mask([e for e in range(40) if r.random() < 0.25])),
        ("p=0.40", lambda r: mask([e for e in range(40) if r.random() < 0.40])),
        ("k=4",    lambda r: mask(r.sample(range(40), 4))),
        ("k=6",    lambda r: mask(r.sample(range(40), 6))),
        ("k=8",    lambda r: mask(r.sample(range(40), 8))),
        ("k=12",   lambda r: mask(r.sample(range(40), 12))),
    ]:
        times, answers = [], []
        for seed in range(20):
            r = random.Random(hash((label, seed)) & 0xFFFFFFFF)
            sets = [gen(r) for _ in range(64)]
            t0 = time.perf_counter()
            answers.append(solve_one(40, sets))
            times.append(time.perf_counter() - t0)
        print(f"  {label:7s} avg {sum(times)/len(times)*1000:8.1f} ms  "
              f"max {max(times)*1000:8.1f} ms  answers {min(answers)}..{max(answers)}")

    # worst-case style: planted cover + decoys
    times = []
    for seed in range(20):
        r = random.Random(9000 + seed)
        elems = list(range(40)); r.shuffle(elems)
        sets = [mask(elems[i:i + 5]) for i in range(0, 40, 5)]  # 8 planted
        sets += [mask(r.sample(range(40), 5)) for _ in range(56)]
        r.shuffle(sets)
        t0 = time.perf_counter()
        ans = solve_one(40, sets)
        times.append(time.perf_counter() - t0)
        assert 0 < ans <= 8
    print(f"  planted avg {sum(times)/len(times)*1000:8.1f} ms  "
          f"max {max(times)*1000:8.1f} ms")

    # full batch: T=64 large cases through stdin
    r = random.Random(777)
    lines = ["64"]
    for _ in range(64):
        lines.append("40 64")
        for _ in range(64):
            s = sorted(r.sample(range(40), 6))
            lines.append(str(len(s)) + " " + " ".join(map(str, s)))
    t0 = time.perf_counter()
    proc = subprocess.run([sys.executable, here + "/main.py"],
                          input="\n".join(lines), capture_output=True,
                          text=True, timeout=300)
    dt = time.perf_counter() - t0
    assert proc.returncode == 0, proc.stderr
    assert len(proc.stdout.split()) == 64
    print(f"T=64 x (U=40,M=64,k=6) via stdin: {dt:.2f} s total")
    print("ALL OK")


if __name__ == "__main__":
    main()

"""Check the bit-parallel simulator and fault injection against brute force."""
import itertools
from pathlib import Path

import numpy as np

from crgnn.analytical import observability, signal_probability
from crgnn.bench import load_bench, parse_bench
from crgnn.simulate import error_propagation_probability, simulate
from crgnn.synthetic import layered_circuit

ROOT = Path(__file__).resolve().parents[1]

_PY = {
    "AND": lambda a: all(a), "NAND": lambda a: not all(a),
    "OR": lambda a: any(a), "NOR": lambda a: not any(a),
    "XOR": lambda a: sum(a) % 2 == 1, "XNOR": lambda a: sum(a) % 2 == 0,
    "NOT": lambda a: not a[0], "BUFF": lambda a: a[0],
}


def _eval(c, assignment, flip=None):
    vals = [False] * c.n
    pi = iter(assignment)
    for v in range(c.n):
        t = c.types[v]
        vals[v] = next(pi) if t == "INPUT" else _PY[t]([vals[u] for u in c.fanins[v]])
        if v == flip:
            vals[v] = not vals[v]
    return [vals[o] for o in c.outputs], vals


def _exhaustive_words(k):
    """All 2^k assignments packed into a single 64-bit word per input (k <= 6)."""
    rows = list(itertools.product([0, 1], repeat=k))
    rows += [rows[0]] * (64 - len(rows))  # pad by repeating the first assignment
    words = np.zeros((k, 1), dtype=np.uint64)
    for bit, row in enumerate(rows):
        for i, b in enumerate(row):
            if b:
                words[i, 0] |= np.uint64(1) << np.uint64(bit)
    return words, len(set(rows)), rows


def _brute_epp(c, rows):
    epp = np.zeros(c.n)
    for row in rows:
        good, _ = _eval(c, row)
        for v in range(c.n):
            bad, _ = _eval(c, row, flip=v)
            epp[v] += bad != good
    return epp / len(rows)


def test_c17_parses_and_simulates():
    c = load_bench(ROOT / "data/bench/c17.bench")
    assert (len(c.inputs), len(c.outputs), c.n_gates) == (5, 2, 6)
    words, _, rows = _exhaustive_words(5)
    vals = simulate(c, words)
    for bit, row in enumerate(rows[:32]):
        _, ref = _eval(c, row)
        got = [(int(vals[v, 0]) >> bit) & 1 for v in range(c.n)]
        assert got == [int(r) for r in ref]


def test_epp_matches_brute_force():
    rng = np.random.default_rng(1)
    circuits = [load_bench(ROOT / "data/bench/c17.bench")]
    circuits += [layered_circuit(6, 40, 6, rng, name=f"t{i}") for i in range(3)]
    for c in circuits:
        k = len(c.inputs)
        words, _, rows = _exhaustive_words(k)
        got = error_propagation_probability(c, pi_words=words)
        # the padded word repeats rows[0]; brute force over the same 64 rows
        want = _brute_epp(c, rows)
        np.testing.assert_allclose(got, want, atol=1e-12)


def test_cop_exact_on_fanout_free_circuit():
    # a tree (no reconvergence): COP observability equals the true EPP
    c = parse_bench("""
        INPUT(a)\nINPUT(b)\nINPUT(c)\nINPUT(d)\nOUTPUT(z)
        x = AND(a, b)\ny = OR(c, d)\nz = NAND(x, y)
    """, "tree")
    words, _, rows = _exhaustive_words(4)
    epp = error_propagation_probability(c, pi_words=words)
    p = signal_probability(c)
    obs = observability(c, p)
    # exhaustive rows for 4 inputs: 16 unique rows, padding biases toward rows[0];
    # compare on the unpadded set instead
    want = _brute_epp(c, rows[:16])
    np.testing.assert_allclose(obs, want, atol=1e-12)
    assert epp.shape == obs.shape


def _to_int(bits_words, bit):
    return sum(((int(w) >> bit) & 1) << i for i, w in enumerate(bits_words))


def test_structured_blocks_compute_correct_arithmetic():
    from crgnn.bench import Circuit
    from crgnn.structured import Builder
    rng = np.random.default_rng(0)
    for nand in (False, True):
        b = Builder(rng)
        b.nand_style = nand
        A = [b.inp() for _ in range(5)]
        B = [b.inp() for _ in range(4)]
        S = b.adder(A, B[:4] + [b.inp()])
        P = b.multiplier(A, B)
        eq, gt = b.comparator(A, A[:0] + B + [b.inp()])
        c = Circuit("blk", [f"n{i}" for i in range(len(b.types))], b.types, b.fanins, S + P + [eq, gt])
        pis = c.inputs
        words = rng.integers(0, 2**64, size=(len(pis), 1), dtype=np.uint64)
        vals = simulate(c, words)
        pos = {v: i for i, v in enumerate(pis)}
        for bit in range(64):
            val = {v: (int(words[pos[v], 0]) >> bit) & 1 for v in pis}
            a = sum(val[x] << i for i, x in enumerate(A))
            bb = sum(val[x] << i for i, x in enumerate(B))
            b5 = bb + (val[pis[9]] << 4)  # extra adder input bit
            assert _to_int(vals[S, 0], bit) == a + b5
            assert _to_int(vals[P, 0], bit) == a * bb
            cmp_b = bb + (val[pis[10]] << 4)
            assert ((int(vals[eq, 0]) >> bit) & 1) == int(a == cmp_b)
            assert ((int(vals[gt, 0]) >> bit) & 1) == int(a > cmp_b)


def test_structured_circuits_are_harder_for_cop():
    from crgnn.structured import structured_suite
    maes = []
    for c in structured_suite(6, seed=3, gates_range=(150, 400)):
        y = error_propagation_probability(c, words=16)
        maes.append(np.abs(observability(c) - y).mean())
    assert np.mean(maes) > 0.04

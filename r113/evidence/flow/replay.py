"""Replay Table 13 and Figure 3 from the public joint correctness frequencies."""
import argparse
import csv
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TASKS = 'BANKING77 HWU64 SNIPS QIC Curekart SOFMattress MICCS ACID'.split()
SIZES = dict(zip(TASKS, [3080, 1076, 224, 345, 448, 248, 8800, 11042], strict=True))
SETTINGS = ('full', 'cap10')
B = 10_000
COLUMNS = 'NT FT RT NE FE RE'.split()
PATTERNS = list(product((0, 1), repeat=len(COLUMNS)))
INDEX = {key: j for j, key in enumerate(PATTERNS)}
FIELDS = 'n11 n00 n_mixed X_only R_only both_lost X_fixes00 R_fixes00 P Q U I_n'.split()


def read(name):
    with (HERE / name).open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


def verify_csv(name, rows, write):
    if write:
        with (HERE / name).open('w', encoding='utf-8', newline='') as file:
            writer = csv.DictWriter(file, list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    for a, b in zip(rows, read(name), strict=True):
        assert a.keys() == b.keys()
        for key, v in a.items():
            if isinstance(v, str):
                assert v == b[key], (name, key, v, b[key])
            else:
                assert abs(float(v) - float(b[key])) < 1e-9, (name, key, v, b[key])


def input_counts():
    raw = defaultdict(Counter)
    for source in ('../interpolation/joint.csv', '../paths/acid_paths.csv'):
        for row in read(source):
            task, setting, g = row['task'], row['budget'], int(row['label'])
            outcome = tuple(int(row[key]) for key in COLUMNS)
            n = int(row['n'])
            assert task in SIZES and setting in SETTINGS and n > 0 and outcome in INDEX
            raw[task, setting, g][outcome] += n
    for t in TASKS:
        a, b = [{g: sum(w.values()) for (task, reg, g), w in raw.items()
                 if (task, reg) == (t, s)} for s in SETTINGS]
        assert a == b and sum(a.values()) == SIZES[t]
    assert sum(SIZES.values()) == 25263
    return raw


def sampled_counts(raw, t, s, joint_rng, edge_rng):
    # Row 0 contains the observed counts. Reproduce the Table 10 bootstrap
    # stream by sampling T first, followed by E conditional on each T pattern.
    out = np.zeros((B + 1, len(PATTERNS)), dtype=np.int64)
    for stratum in sorted(k for k in raw if k[:2] == (t, s)):
        groups = defaultdict(Counter)
        for key, n in raw[stratum].items():
            out[0, INDEX[key]] += n
            groups[key[:3]][key[3:]] += n
        triples = sorted(groups)
        freq = np.array([sum(groups[k].values()) for k in triples])
        draws = joint_rng.multinomial(freq.sum(), freq / freq.sum(), size=B)
        for triple, amount in zip(triples, draws.T, strict=True):
            edges = sorted(groups[triple])
            w = np.array([groups[triple][k] for k in edges])
            parts = amount[:, None] if len(edges) == 1 else edge_rng.multinomial(amount, w / w.sum())
            assert np.array_equal(parts.sum(axis=1), amount)
            for edge, counts in zip(edges, parts.T, strict=True):
                out[1:, INDEX[triple + edge]] += counts
    assert np.all(out.sum(axis=1) == SIZES[t])
    return out


def contribution(key, j):
    xt, rt, xe, re = key[j], key[2], key[j + 3], key[5]
    shared, wrong, mixed = xe * re, (1 - xe) * (1 - re), int(xe != re)
    diff = (rt - re) - (xt - xe)
    return (shared, wrong, mixed,
            shared * (1 - xt) * rt, shared * xt * (1 - rt), shared * (1 - xt) * (1 - rt),
            wrong * xt, wrong * rt, shared * diff, wrong * diff, mixed * diff, diff)


def interval(values):
    return np.percentile(values[1:], [2.5, 97.5])


def main():
    if not __debug__:
        raise SystemExit('Run without -O')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='replace the two local CSV outputs')
    args = parser.parse_args()
    raw = input_counts()
    refs = {(r['dataset'], r['setting'], r['pair']): r for r in read('../interaction/table10.csv')}
    totals = {(r['dataset'], r['setting'], r['pair']): r for r in read('../interaction/counts.csv')}
    acid = {(r['setting'], r['X']): r for r in read('../interaction/acid_flows.csv')}
    table, counts = [], []

    def record(t, s, pair, values):
        p, q, u, interaction, gap = values.T
        np.testing.assert_allclose(p + q + u, interaction, atol=1e-10, rtol=0)
        ref = refs[t, s, pair]
        np.testing.assert_allclose([interaction[0], *interval(interaction)],
                                   [float(ref[k]) for k in ('interaction', 'lo', 'hi')],
                                   atol=1e-9, rtol=0)
        lo, hi = interval(gap)
        table.append(dict(dataset=t, setting=s, pair=pair, P_pp=p[0], Q_pp=q[0], U_pp=u[0],
                          I_pp=interaction[0], loss_gap=gap[0], lo=lo, hi=hi))

    for s in SETTINGS:
        joint_rng = np.random.default_rng(5101)
        edge_rng = np.random.default_rng(np.random.SeedSequence([5101, 1]))
        by_pair = defaultdict(list)
        for t in TASKS:
            n = SIZES[t]
            samples = sampled_counts(raw, t, s, joint_rng, edge_rng)
            margins = samples[0] @ np.array(PATTERNS)
            for j, pair in enumerate(('RN', 'RF')):
                coeff = np.array([contribution(k, j) for k in PATTERNS])
                data = samples @ coeff
                z = dict(zip(FIELDS, data.T, strict=True))
                assert np.all(z['n11'] + z['n00'] + z['n_mixed'] == n)
                assert np.all(z['n11'] > 0)
                assert np.array_equal(z['P'], z['X_only'] - z['R_only'])
                assert np.array_equal(z['Q'], z['R_fixes00'] - z['X_fixes00'])
                assert np.array_equal(z['I_n'], z['P'] + z['Q'] + z['U'])
                ref = totals[t, s, pair]
                assert int(ref['n']) == n and int(ref['interaction_count']) == z['I_n'][0]
                assert margins.tolist() == [int(ref[k]) for k in COLUMNS]
                obs = {k: int(v[0]) for k, v in z.items()}
                counts.append(dict(dataset=t, setting=s, pair=pair, n=n, **obs))
                gap = 100 * z['P'] / z['n11']
                if t == 'ACID':
                    check = acid[s, pair[1]]
                    for k in ('n11', 'X_only', 'R_only', 'P', 'Q', 'U', 'I_n'):
                        assert obs[k] == int(check[k])
                    np.testing.assert_allclose([gap[0], *interval(gap)],
                                               [float(check[k]) for k in ('rate', 'lo', 'hi')],
                                               atol=1e-9, rtol=0)
                values = np.column_stack((100 * data[:, -4:] / n, gap))
                record(t, s, pair, values)
                by_pair[pair].append(values)
        for pair, values in by_pair.items():
            assert len(values) == 8
            record('Average', s, pair, np.mean(values, axis=0))
    assert len(table) == 36 and len(counts) == 32
    verify_csv('counts.csv', counts, args.write)
    verify_csv('table13.csv', table, args.write)
    print('PASS Table 13 and Figure 3. All 32 contrasts and four equal-weight means '
          'agree with the Table 10 interactions and intervals.')


if __name__ == '__main__':
    main()

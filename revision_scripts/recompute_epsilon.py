"""Recompute every epsilon in the paper with Opacus 1.6.0 (the version used for training).
Pure accounting: no data, no model, no GPU. The output is in recompute_epsilon_output.txt.

Usage:  python recompute_epsilon.py <site_dir>
        <site_dir> is searched first for Opacus, e.g. after pip install --target <site_dir> opacus==1.6.0
"""
import sys, math, numpy as np
sys.path.insert(0, sys.argv[1])
from opacus.accountants import RDPAccountant
from opacus.accountants.utils import get_noise_multiplier
import opacus; print('Opacus', opacus.__version__)

B = 512; SEED = 42; K = 5; KSEL = 2
SIZES = {'botiot': [1642214, 1077538, 1244751, 211090, 2425447],
         'nbaiot': [229706, 313964, 151553, 315164, 309613]}

def eps_of(steps_by_sr, delta):
    a = RDPAccountant()
    for sr, n in steps_by_sr:
        for _ in range(n): a.step(noise_multiplier=SIG, sample_rate=sr)
    return a.get_epsilon(delta=delta)

def acct(sigma, entries, delta):
    a = RDPAccountant()
    a.history = [(sigma, sr, n) for sr, n in entries]   # same (nm, sr, count) form step() coalesces into
    return a.get_epsilon(delta=delta)

# Case labels follow the numbering of the original notebooks: "E5/E6 sweep" is the DP sweep and
# adaptive clipping of the article (E3, E4); "E7/E8 robustness" are E7 and E8 of the article.
print('\n== 1. Calibration (smallest client in every round) ==')
cases = [('E5/E6 sweep BoT-IoT', 'botiot', 30, 5, [0.5, 1, 2, 5, 10]),
         ('E5/E6 sweep N-BaIoT', 'nbaiot', 30, 5, [0.5, 1, 2, 5, 10]),
         ('E7 robustness BoT-IoT', 'botiot', 30, 5, [2]),
         ('E8 robustness N-BaIoT', 'nbaiot', 15, 2, [2])]
calib = {}
for name, ds, R, E, targets in cases:
    nmin = min(SIZES[ds]); q = B / nmin; T = R * E * math.ceil(nmin / B)
    for t in targets:
        s = get_noise_multiplier(target_epsilon=t, target_delta=1e-5, sample_rate=q, steps=T, accountant='rdp')
        e5 = acct(s, [(q, T)], 1e-5); e7 = acct(s, [(q, T)], 1e-7)
        calib[(name, t)] = s
        print(f'{name:24s} T={T:6d} eps*={t:4}: sigma={s:.4f}  eps(1e-5)={e5:.3f}  eps(1e-7)={e7:.3f}')

print('\n== 2. E7/E8 per-client epsilon, replaying the seeded client sequence of NB05/05b ==')
def malicious(n):
    return set() if n == 0 else set(int(c) for c in np.random.default_rng(SEED).choice(K, n, replace=False))
def select(mal, rng):
    mal_l = sorted(mal); k = max(KSEL, len(mal_l)); pool = [c for c in range(K) if c not in mal]
    nf = min(k - len(mal_l), len(pool))
    fill = rng.choice(pool, nf, replace=False).tolist() if nf > 0 else []
    return sorted(mal_l + [int(c) for c in fill])
for ds, R, E, sigma, runs in [('botiot', 30, 5, calib[('E7 robustness BoT-IoT', 2)], [0, 1, 2]),
                              ('nbaiot', 15, 2, calib[('E8 robustness N-BaIoT', 2)], [0, 1])]:
    for nm in runs:
        mal = malicious(nm); count = np.zeros(K, int)
        for rnd in range(1, R + 1):
            for c in select(mal, np.random.default_rng(SEED * 1000 + rnd)): count[c] += 1
        res = []
        for c in range(K):
            if count[c] == 0: res.append((0, 0, 0)); continue
            n = SIZES[ds][c]; steps = count[c] * E * math.ceil(n / B)
            res.append((count[c], acct(sigma, [(B / n, steps)], 1e-5), acct(sigma, [(B / n, steps)], 1e-7)))
        w = max(range(K), key=lambda c: res[c][1])
        print(f'{ds} n_mal={nm} malicious={sorted(mal)} rounds/client={list(count)} '
              f'worst=client {w}: eps(1e-5)={res[w][1]:.3f} eps(1e-7)={res[w][2]:.3f}')

print('\n== 3. What a SHARED accountant (NB04 code) reports, for comparison with the logged sweep ==')
for ds in ['botiot', 'nbaiot']:
    for t in [0.5, 1, 2, 5, 10]:
        sigma = calib[(f'E5/E6 sweep {"BoT-IoT" if ds=="botiot" else "N-BaIoT"}', t)]
        vals = []
        for trial in range(20):
            rng = np.random.default_rng(1000 + trial); tot = {}
            for rnd in range(30):
                for c in rng.choice(K, KSEL, replace=False):
                    n = SIZES[ds][c]; tot[B / n] = tot.get(B / n, 0) + 5 * math.ceil(n / B)
            vals.append(acct(sigma, list(tot.items()), 1e-5))
        print(f'{ds} eps*={t:4}: shared-accountant eps over 20 random sequences = '
              f'{np.min(vals):.3f} .. {np.max(vals):.3f} (median {np.median(vals):.3f})')

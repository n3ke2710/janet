"""Reproduce the two worked examples from the JANET slides. No refitting on test data."""
import numpy as np
from experiment import ar_data, SEED, simulate, windows
from janet import standardize, kth, rank, quantile, intervals


def small():
    c = np.array([2, 3, 5, 4, 8, 7])
    rows = np.stack([np.roll(c, -r) for r in range(len(c))])
    x, y = rows[:, :2], rows[:, 2:4]
    pred = np.repeat(x[:, -1:], 2, axis=1)
    z = standardize(y, pred, [1, 2])
    s = kth(z, 1)
    for r in range(len(c)):
        print(r, 'X', x[r], 'Y', y[r], 'z', z[r], 'S', s[r])
    np.testing.assert_array_equal(s, [2, 1.5, 4, 3, 5, 1.5])
    print("identity p", np.mean(s >= s[0]), "sorted", np.sort(s))
    print("j", rank(6, .3), "q", quantile(s, .3), "q90", quantile(s, .1))
    print("b=2", rows[::2])
    return s

def single(seed=0):
    v = simulate(np.random.default_rng([SEED, 1, seed]), 1, 1103)[0]
    c = v[600:1079]
    a = windows(np.r_[c, c[:29]], 30)
    for r in range(len(c)):
        np.testing.assert_array_equal(a[r], np.roll(c, -r)[:30])
    y, f, scales, n = ar_data(seed, True)
    np.testing.assert_array_equal(a[:, 6:], y[:n])
    np.testing.assert_array_equal(y[n], v[-24:])
    s = scales['JANET']
    z = standardize(y, f, s)
    print("row r=0", a[0, :6], "first y, f, scale, z", y[0,0], f[0,0], s[0,0], z[0,0])
    for k in (1, 2, 3):
        scores = kth(z[:n], k)
        j = rank(n, .1)
        q = quantile(scores, .1)
        idx = np.argsort(scores)[j-1]
        print('K', k, 'S0', scores[0], 'j', j, 'q', q, 'at rotation', idx)
        lo, hi = intervals(f[n], s[n], q)
        print('test first y, f, s, lo, hi', y[n,0], f[n,0], s[n,0], lo[0], hi[0])
        misses = np.flatnonzero((y[n] < lo) | (y[n] > hi)) + 1
        score = kth(z[n:], k)[0]
        print('test score', score, 'misses at h', misses, 'success', score <= q)
        assert (len(misses) < k) == (score <= q)


def candidates(scores):
    """Check both candidate continuations on slides 10 and 11."""
    alpha = .3
    q = quantile(scores, alpha)
    for y in ([11, 9], [12, 9]):
        score = kth(standardize([y], [[7, 7]], [1, 2]), 1)[0]
        upper_rank = 1 + np.count_nonzero(scores >= score)
        total = len(scores) + 1
        keep = score <= q
        assert keep == (upper_rank / total > alpha)
        print("candidate", y, "S", score, "p", f"{upper_rank}/{total}", "q", q, "keep", keep)


if __name__ == '__main__':
    candidates(small())
    single()

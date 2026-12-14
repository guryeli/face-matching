"""Shared helpers of the conference scripts (LFW View 2, ArcFace buffalo_l, preprocessing of the application)."""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, 'cache')        # derived from LFW (crops, embeddings): not committed, see .gitignore
RESULTS = os.path.join(HERE, 'results')
SIZES = (112, 64, 48, 32, 24, 16)

# Identity pairs that are the same person filed under two names in LFW. They were found among the impostor pairs
# above 0.50 (results/false_accepts_050.json) and are counted separately; they are NOT removed from any rate.
ALIASES = [('Joseph_Blatter', 'Sepp_Blatter'), ('Nan_Wang', 'Wang_Nan'), ('Hasan_Wirayuda', 'Hassan_Wirajuda'),
           ('Mireya_Elisa_Moscoso_Rodriguez', 'Mireya_Moscoso'), ('Felipe_De_Borbon', 'Prince_Felipe'),
           ('John_Gruden', 'Jon_Gruden'), ('Cristina_Fernandez', 'Cristina_Kirchner'), ('Odai_Hussein', 'Uday_Hussein'),
           ('Chyung_Dai-chul', 'Dai_Chul_Chyung')]
ALIAS = {frozenset(p) for p in ALIASES}


def read_pairs(path):
    """LFW View 2 pairs.txt -> list of (image_a, image_b, same) with image names like Abel_Pacheco_0001.jpg."""
    out = []
    for t in [l.split() for l in open(path).read().strip().split('\n')[1:]]:
        if len(t) == 3:
            out.append((f'{t[0]}_{int(t[1]):04d}.jpg', f'{t[0]}_{int(t[2]):04d}.jpg', 1))
        else:
            out.append((f'{t[0]}_{int(t[1]):04d}.jpg', f'{t[2]}_{int(t[3]):04d}.jpg', 0))
    return out


def image_list(pairs):
    return sorted({a for a, _, _ in pairs} | {b for _, b, _ in pairs})


def identity(name):
    return name.rsplit('_', 1)[0]


def load_embeddings(size):
    z = np.load(os.path.join(CACHE, f'emb_{size}.npz'))
    return list(z['names']), z['E']


def all_pairs(E, names, thresholds=(0.5, 0.4), collect=0.5):
    """Compare every image with every other one. Returns the sorted genuine scores, the sorted impostor scores
    (float32) and, per threshold, the number of impostor pairs at or above it and how many of them are LFW aliases;
    impostor pairs >= `collect` are listed."""
    ident = np.array([identity(n) for n in names]); _, lab = np.unique(ident, return_inverse=True)
    g, im, listed = [], [], []
    fa = {t: [0, 0] for t in thresholds}
    for a in range(len(E)):
        s = E[a + 1:] @ E[a]; same = lab[a + 1:] == lab[a]
        g.append(s[same]); im.append(s[~same].astype(np.float32))
        for t in thresholds:
            j = np.where((s >= t) & ~same)[0]
            fa[t][0] += len(j); fa[t][1] += sum(frozenset((ident[a], ident[a + 1 + k])) in ALIAS for k in j)
        for k in np.where((s >= collect) & ~same)[0]:
            listed.append((round(float(s[k]), 4), names[a], names[a + 1 + k],
                           frozenset((ident[a], ident[a + 1 + k])) in ALIAS))
    return np.sort(np.concatenate(g)), np.sort(np.concatenate(im)), fa, sorted(listed, reverse=True)


def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def poisson(k):
    from scipy.stats import chi2
    return (0.0 if k == 0 else float(chi2.ppf(0.025, 2 * k) / 2)), float(chi2.ppf(0.975, 2 * k + 2) / 2)

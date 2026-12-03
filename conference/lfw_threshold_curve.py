"""TAR and FAR of ArcFace versus the decision threshold over all pairs of LFW View 2 — conference paper, Fig. 1.
Input: the ArcFace embedding cache written by eval_lfw.py (lfw_results/embeddings_arcface.npz: keys, vecs).
Usage:  python conference/lfw_threshold_curve.py [--emb lfw_results/embeddings_arcface.npz]
Output: conference/results/threshold_curve.json and conference/results/fig_threshold.{pdf,png}"""
import argparse, json, os
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument('--emb', default='lfw_results/embeddings_arcface.npz'); a = ap.parse_args()
z = np.load(a.emb, allow_pickle=True)
X = z['vecs'].astype(np.float32); keep = np.isfinite(X).all(1); X = X[keep]; X /= np.linalg.norm(X, axis=1, keepdims=True)
_, inv = np.unique([os.path.basename(os.path.dirname(k)) for k in z['keys'][keep]], return_inverse=True)
S = X @ X.T; iu = np.triu_indices(len(X), 1); same = inv[iu[0]] == inv[iu[1]]; s = S[iu]
g, im = np.sort(s[same]), np.sort(s[~same])
th = np.linspace(0.15, 0.75, 241)
tar = 1 - np.searchsorted(g, th, 'left') / len(g); nfa = len(im) - np.searchsorted(im, th, 'left')
os.makedirs(f'{HERE}/results', exist_ok=True)
json.dump({'n_gen': int(len(g)), 'n_imp': int(len(im)), 'threshold': th.round(4).tolist(), 'tar': tar.tolist(), 'false_accepts': nfa.tolist()},
          open(f'{HERE}/results/threshold_curve.json', 'w'))
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'], 'font.size': 8, 'pdf.fonttype': 42})
fig, a1 = plt.subplots(figsize=(3.4, 2.45)); a2 = a1.twinx()
a1.plot(th, 100 * tar, color='#1f4e79', lw=1.5, label='TAR (%)'); a2.semilogy(th, np.maximum(nfa / len(im), 1e-9), color='#c55a11', lw=1.5, ls='--', label='FAR')
a1.axvline(0.5, color='k', lw=0.8, ls=':'); a1.set_xlabel('Decision threshold (cosine similarity)'); a1.set_ylabel('True accept rate (%)'); a2.set_ylabel('False accept rate')
a1.set_ylim(0, 102); a2.set_ylim(1e-8, 1); fig.tight_layout()
for ext in ('pdf', 'png'): fig.savefig(f'{HERE}/results/fig_threshold.{ext}', dpi=600, bbox_inches='tight')
for t in (0.3, 0.4, 0.5, 0.6):
    print(t, 'TAR %.4f' % (1 - np.searchsorted(g, t, 'left') / len(g)), 'false accepts', len(im) - np.searchsorted(im, t, 'left'))

"""P1 (threshold) and the watch-list search of the conference paper: Fig. 1 and Section "Results: choosing the
decision threshold". Uses conference/cache/emb_112.npz from extract_embeddings.py.

All pairs of the 7,701 images (8,101 genuine, 29,640,749 impostor pairs): TAR and number of false accepts for
thresholds 0.15-0.75, TAR at FAR = 1e-3 ... 1e-6, every impostor pair above 0.50 (with a flag for the same person
filed under two names in LFW), and an open-set search: galleries of N persons with one image each (persons with at
least two images), the other images of the enrolled persons as genuine probes and all images of the other persons as
impostor probes, 20 repetitions (numpy default_rng(42)), DIR and FPIR at the thresholds 0.50 and 0.40.

Usage:  python conference/lfw_threshold_curve.py
Output: conference/results/threshold_curve.json, threshold_points.json, false_accepts_050.json, open_set.json,
        fig_threshold.{pdf,png}
"""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, load_embeddings, all_pairs, identity

os.makedirs(RESULTS, exist_ok=True)
names, E = load_embeddings(112)
g, im, fa, listed = all_pairs(E, names, thresholds=(0.5, 0.4), collect=0.5)
n_imp = len(im); ims = im[::-1]
th = np.linspace(0.15, 0.75, 241)
tar = 1 - np.searchsorted(g, th, 'left') / len(g); nfa = n_imp - np.searchsorted(im, th, 'left')
json.dump({'n_gen': int(len(g)), 'n_imp': int(n_imp), 'threshold': th.round(4).tolist(), 'tar': tar.tolist(),
           'false_accepts': nfa.tolist()}, open(os.path.join(RESULTS, 'threshold_curve.json'), 'w'))
pts = {'n_gen': int(len(g)), 'n_imp': int(n_imp), 'mean_genuine_score': float(g.mean()), 'points': {}, 'tar_at_far': {}}
for t in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60):
    pts['points'][f'{t:.2f}'] = {'tar': float(1 - np.searchsorted(g, t, 'left') / len(g)), 'nfa': int(n_imp - np.searchsorted(im, t, 'left'))}
for far in (1e-3, 1e-4, 1e-5, 1e-6):
    thr = float(ims[int(far * n_imp)]); pts['tar_at_far'][f'{far:g}'] = {'threshold': thr, 'tar': float((g > thr).mean())}
pts['false_accepts_same_person_two_names'] = {f'{t:.2f}': {'all': v[0], 'aliases': v[1]} for t, v in fa.items()}
json.dump(pts, open(os.path.join(RESULTS, 'threshold_points.json'), 'w'), indent=1)
json.dump([{'score': s, 'a': a, 'b': b, 'same_person_two_names': al} for s, a, b, al in listed],
          open(os.path.join(RESULTS, 'false_accepts_050.json'), 'w'), indent=1)

ident = np.array([identity(n) for n in names]); _, lab = np.unique(ident, return_inverse=True)
rng = np.random.default_rng(42); uid = np.unique(lab); multi = np.array([np.sum(lab == k) >= 2 for k in uid]); res = []
for N in (10, 100, 500):
    acc = {0.5: [[], []], 0.4: [[], []]}
    for rep in range(20):
        enr = rng.choice(np.where(multi)[0], size=N, replace=False); es = set(enr.tolist())
        gal = np.array([rng.choice(np.where(lab == k)[0]) for k in enr]); gs = set(gal.tolist())
        pg = np.array([i for i in range(len(E)) if lab[i] in es and i not in gs]); pi = np.array([i for i in range(len(E)) if lab[i] not in es])
        Sg = E[pg] @ E[gal].T; Si = E[pi] @ E[gal].T; top = Sg.argmax(1)
        for t in (0.5, 0.4):
            acc[t][0].append(((lab[gal][top] == lab[pg]) & (Sg.max(1) >= t)).mean()); acc[t][1].append((Si.max(1) >= t).mean())
    for t in (0.5, 0.4):
        res.append({'N': N, 'threshold': t, 'DIR': float(np.mean(acc[t][0])), 'FPIR': float(np.mean(acc[t][1]))})
json.dump(res, open(os.path.join(RESULTS, 'open_set.json'), 'w'), indent=1)

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'], 'font.size': 8, 'pdf.fonttype': 42})
fig, a1 = plt.subplots(figsize=(3.5, 2.5)); a2 = a1.twinx()
l1, = a1.plot(th, 100 * tar, color='#1f4e79', lw=1.5, label='TAR (%)')
l2, = a2.semilogy(th, np.maximum(nfa / n_imp, 1e-9), color='#c55a11', lw=1.5, ls='--', label='FAR')
for t, txt in ((0.40, '0.40'), (0.50, '0.50 (app.)')):
    a1.axvline(t, color='0.35', lw=0.8, ls=':'); a1.text(t + 0.006, 4, txt, fontsize=7, color='0.35', rotation=90, va='bottom')
a1.set_xlim(0.15, 0.75); a1.set_ylim(0, 102); a2.set_ylim(1e-8, 1e-2)
a1.set_xlabel('Decision threshold (cosine similarity)'); a1.set_ylabel('True accept rate (%)'); a2.set_ylabel('False accept rate')
a1.spines['top'].set_visible(False); a2.spines['top'].set_visible(False)
a1.legend(handles=[l1, l2], loc='lower left', fontsize=7, frameon=False); fig.tight_layout()
for ext in ('pdf', 'png'): fig.savefig(os.path.join(RESULTS, f'fig_threshold.{ext}'), dpi=400, bbox_inches='tight')
for t in ('0.30', '0.40', '0.50', '0.60'):
    print(t, 'TAR %.4f' % pts['points'][t]['tar'], 'false accepts', pts['points'][t]['nfa'])
print('TAR at FAR 1e-5: %.4f' % pts['tar_at_far']['1e-05']['tar'], '| same person under two names at 0.50:', fa[0.5][1], 'of', fa[0.5][0])
for r in res: print(r)

"""P2 (face size) of the conference paper: Table 1 and Fig. 2. Uses conference/cache/emb_<r>.npz from
extract_embeddings.py (all 7,701 images, centred face, both images of a pair degraded to r x r pixels).

Per face size: 10-fold accuracy on the 6,000 pairs of View 2 (threshold chosen on the other nine folds), mean genuine
score, TAR over all 8,101 genuine pairs at 0.50 and 0.40 with 95% Wilson intervals, and the number of false accepts
among all 29,640,749 impostor pairs with 95% exact Poisson intervals and the number of them that are the same person
filed under two names in LFW (common.ALIASES).

Usage:  python conference/lfw_face_size.py --pairs pairs.txt
Output: conference/results/lfw_face_size.json, fig_face_size.{pdf,png}
"""
import argparse, json, os, sys
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, SIZES, read_pairs, load_embeddings, all_pairs, wilson, poisson

ap = argparse.ArgumentParser(); ap.add_argument('--pairs', default='pairs.txt'); a = ap.parse_args()
pairs = read_pairs(a.pairs); pl = np.array([p[2] for p in pairs])
out = {}
for r in SIZES:
    names, E = load_embeddings(r); idx = {n: i for i, n in enumerate(names)}
    pi = np.array([[idx[x], idx[y]] for x, y, _ in pairs]); s = np.sum(E[pi[:, 0]] * E[pi[:, 1]], 1)
    grid = np.linspace(-1, 1, 2001); accs = []
    for f in range(10):
        te = np.zeros(len(pairs), bool); te[f * 600:(f + 1) * 600] = True; tr = ~te
        t = grid[int(np.argmax([((s[tr] >= t) == pl[tr]).mean() for t in grid]))]; accs.append(((s[te] >= t) == pl[te]).mean())
    g, im, fa, _ = all_pairs(E, names, thresholds=(0.5, 0.4), collect=2.0)
    k50, k40 = int((g >= 0.5).sum()), int((g >= 0.4).sum())
    out[r] = {'acc': 100 * float(np.mean(accs)), 'acc_sd': 100 * float(np.std(accs)), 'mean_gen': float(g.mean()),
              'tar50': 100 * k50 / len(g), 'tar50_ci': wilson(k50, len(g)), 'tar40': 100 * k40 / len(g), 'tar40_ci': wilson(k40, len(g)),
              'fa50': fa[0.5][0], 'fa50_alias': fa[0.5][1], 'fa50_ci': poisson(fa[0.5][0]),
              'fa40': fa[0.4][0], 'fa40_alias': fa[0.4][1], 'fa40_ci': poisson(fa[0.4][0]), 'n_gen': int(len(g)), 'n_imp': int(len(im))}
    print(r, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in out[r].items() if not k.endswith('_ci')}, flush=True)
json.dump(out, open(os.path.join(RESULTS, 'lfw_face_size.json'), 'w'), indent=1, default=float)

ratio = json.load(open(os.path.join(RESULTS, 'box_crop_ratio.json')))['crop_side_over_box_width_median'] \
    if os.path.exists(os.path.join(RESULTS, 'box_crop_ratio.json')) else 1.38
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'], 'font.size': 8, 'pdf.fonttype': 42})
x = np.array(SIZES, float); C1, C2, C3 = '#1f4e79', '#c55a11', '#548235'
fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.5, 4.3), sharex=True)
for ax in (a1, a2):
    ax.set_xscale('log'); ax.set_xlim(125, 14.5); ax.axvline(24 * ratio, color='0.35', lw=0.8, ls=':')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
a1.plot(x, [out[r]['acc'] for r in SIZES], 'o-', color=C1, lw=1.3, ms=3.5, label='Accuracy (re-optimised θ)')
for key, c, m, ls, lab in (('tar50', C2, 's', '--', 'TAR at θ = 0.50'), ('tar40', C3, '^', ':', 'TAR at θ = 0.40')):
    v = np.array([out[r][key] for r in SIZES]); lo = np.array([out[r][key + '_ci'][0] for r in SIZES]); hi = np.array([out[r][key + '_ci'][1] for r in SIZES])
    a1.errorbar(x, v, yerr=[v - lo, hi - v], fmt=m + ls, color=c, lw=1.2, ms=3.5, capsize=2, label=lab)
a1.set_ylabel('Rate (%)'); a1.set_ylim(25, 102); a1.legend(loc='lower left', fontsize=7, frameon=False)
for key, c, m, ls, lab in (('fa50', C2, 's', '--', 'θ = 0.50'), ('fa40', C3, '^', ':', 'θ = 0.40')):
    v = np.array([out[r][key] for r in SIZES], float); lo = np.array([out[r][key + '_ci'][0] for r in SIZES]); hi = np.array([out[r][key + '_ci'][1] for r in SIZES])
    a2.errorbar(x, v, yerr=[v - lo, hi - v], fmt=m + ls, color=c, lw=1.2, ms=3.5, capsize=2, label=lab)
a2.set_yscale('log'); a2.set_ylim(8, 4000); a2.set_yticks([10, 30, 100, 300, 1000, 3000]); a2.set_yticklabels(['10', '30', '100', '300', '1k', '3k'])
a2.text(24 * ratio * 1.04, 600, 'crop of a 24-px\nbox (app limit)', fontsize=7, va='center', ha='right', color='0.35')
a2.set_ylabel('False accepts (29.6M pairs)'); a2.legend(loc='upper left', fontsize=7, frameon=False)
a2.set_xticks(x); a2.set_xticklabels([str(r) for r in SIZES]); a1.minorticks_off(); a2.minorticks_off()
a2.set_xlabel('Aligned face crop (pixels)')
a1.text(-0.18, 1.02, 'a', transform=a1.transAxes, fontweight='bold', fontsize=9); a2.text(-0.18, 1.02, 'b', transform=a2.transAxes, fontweight='bold', fontsize=9)
fig.tight_layout(h_pad=1.0)
for ext in ('pdf', 'png'): fig.savefig(os.path.join(RESULTS, f'fig_face_size.{ext}'), dpi=400, bbox_inches='tight')

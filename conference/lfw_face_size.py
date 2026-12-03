"""Effect of the face size on ArcFace verification (LFW View 2) — conference paper, Section 4.3 / Fig. 2.

Images of the first F folds of LFW View 2 (default F = 3: 1,800 pairs, 2,320 images) are aligned once
(InsightFace buffalo_l detector + 5-point alignment, 112 x 112). A face of r x r pixels is simulated by down-sampling
the aligned crop to r x r (area interpolation) and up-sampling it back to 112 x 112 (bilinear), as the application
does for small crops; both images of a pair are degraded. ArcFace (buffalo_l, w600k_r50) embeddings are compared
with the cosine similarity. Per resolution: F-fold accuracy on the pairs (threshold chosen on the other folds);
TAR and number of false accepts at the thresholds 0.50 and 0.40 over all pairs of the selected images.
(The paper uses F = 3 because one embedding takes about 0.3 s on the CPU used; F = 10 uses all 7,701 images.)

Usage:  python conference/lfw_face_size.py --lfw lfw-deepfunneled --pairs pairs.txt [--folds 3] [--res 112,64,48,32,24,16]
Output: conference/results/lfw_face_size.json (aligned crops are cached in conference/results/aligned_crops.npz,
        which is third-party data derived from LFW and is not committed)
"""
import argparse, json, os, time
import numpy as np, cv2
from insightface.app import FaceAnalysis
from insightface.utils import face_align

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--lfw', default='lfw-deepfunneled'); ap.add_argument('--pairs', default='pairs.txt')
ap.add_argument('--folds', type=int, default=3); ap.add_argument('--res', default='112,64,48,32,24,16')
a = ap.parse_args()
RES = [int(x) for x in a.res.split(',')]
os.makedirs(f'{HERE}/results', exist_ok=True)
OUT, CACHE = f'{HERE}/results/lfw_face_size.json', f'{HERE}/results/aligned_crops.npz'


def path(n, i): return os.path.join(a.lfw, n, f'{n}_{i:04d}.jpg')


pairs = []
for t in [l.split() for l in open(a.pairs).read().strip().split('\n')[1:]]:
    pairs.append((t[0], int(t[1]), t[0], int(t[2]), 1) if len(t) == 3 else (t[0], int(t[1]), t[2], int(t[3]), 0))
pairs = pairs[:600 * a.folds]
imgs = sorted({path(x, i) for x, i, _, _, _ in pairs} | {path(y, j) for _, _, y, j, _ in pairs})
print(a.folds, 'folds,', len(pairs), 'pairs,', len(imgs), 'images', flush=True)

app = FaceAnalysis(name='buffalo_l', allowed_modules=['detection', 'recognition'])
app.prepare(ctx_id=-1, det_size=(320, 320))
rec = app.models['recognition']
Z = np.load(CACHE, allow_pickle=True) if os.path.exists(CACHE) else None
if Z is not None and list(Z['imgs']) == imgs:
    crops, ok = Z['crops'], Z['ok']
else:
    crops = np.zeros((len(imgs), 112, 112, 3), np.uint8); ok = np.zeros(len(imgs), bool)
    for k, p in enumerate(imgs):
        im = cv2.imread(p); bb, kps = app.det_model.detect(im, max_num=0, metric='default')
        if bb is not None and len(bb):
            j = int(np.argmax((bb[:, 2] - bb[:, 0]) * (bb[:, 3] - bb[:, 1])))
            crops[k] = face_align.norm_crop(im, kps[j], image_size=112); ok[k] = True
    np.savez_compressed(CACHE, crops=crops, ok=ok, imgs=np.array(imgs))
print('aligned', int(ok.sum()), '/', len(imgs), flush=True)

idx = {p: i for i, p in enumerate(imgs)}
_, inv = np.unique([os.path.basename(os.path.dirname(p)) for p in imgs], return_inverse=True)
pi = np.array([[idx[path(x, i)], idx[path(y, j)]] for x, i, y, j, _ in pairs]); lab = np.array([p[4] for p in pairs])
res = {'folds': a.folds, 'n_pairs': len(pairs), 'n_images': len(imgs), 'results': {}}
for r in RES:
    t0 = time.time(); E = np.zeros((len(imgs), 512), np.float32)
    for s in range(0, len(imgs), 16):
        ids = np.arange(s, min(s + 16, len(imgs)))
        X = [crops[k] if r == 112 else cv2.resize(cv2.resize(crops[k], (r, r), interpolation=cv2.INTER_AREA), (112, 112), interpolation=cv2.INTER_LINEAR) for k in ids]
        F = rec.get_feat(X); E[ids] = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9)
    sc = np.sum(E[pi[:, 0]] * E[pi[:, 1]], 1); th = np.linspace(-1, 1, 2001); accs = []
    for f in range(a.folds):
        te = np.zeros(len(pairs), bool); te[f * 600:(f + 1) * 600] = True; tr = ~te
        t = th[int(np.argmax([((sc[tr] >= t) == lab[tr]).mean() for t in th]))]
        accs.append(float(((sc[te] >= t) == lab[te]).mean()))
    S = E @ E.T; iu = np.triu_indices(len(imgs), 1); same = inv[iu[0]] == inv[iu[1]]; sv = S[iu]; g, im = sv[same], sv[~same]
    d = {'acc_mean': float(np.mean(accs)), 'acc_folds': accs,
         'tar@t0.50': float((g >= 0.5).mean()), 'nfa@t0.50': int((im >= 0.5).sum()),
         'tar@t0.40': float((g >= 0.4).mean()), 'nfa@t0.40': int((im >= 0.4).sum()),
         'mean_genuine': float(g.mean()), 'mean_impostor': float(im.mean()), 'n_gen': int(len(g)), 'n_imp': int(len(im))}
    res['results'][str(r)] = d; json.dump(res, open(OUT, 'w'), indent=1)
    print(r, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in d.items() if k != 'acc_folds'}, f'{time.time() - t0:.0f} s', flush=True)

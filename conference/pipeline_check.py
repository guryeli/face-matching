"""Why the ArcFace values of the conference paper differ from those of the companion journal study (conference paper,
paragraph after Fig. 2). On the 2,320 images of the first three folds of LFW View 2 (1,800 pairs; 2,891 genuine and
2,687,149 impostor pairs among all their pairs), three embedding paths are compared at the thresholds 0.50 and 0.40:

  largest_bgr      : image read in BGR, buffalo_l detector (320 x 320), LARGEST face aligned to 112 x 112, network fed
                     with RGB (swapRB=True), as insightface does when it is given a BGR image;
  largest_swapped  : the same crops, but the network is fed with BGR (swapRB=False), which is what happens when an RGB
                     image is passed to insightface, as ArcFace.py of this repository does (cv2.cvtColor(..., BGR2RGB));
  journal          : the embeddings written by eval_lfw.py / ArcFace.py (lfw_results/embeddings_arcface.npz), where the
                     detector also runs on the RGB image and the first detected face is kept.

Usage:  python conference/pipeline_check.py --lfw lfw-deepfunneled --pairs pairs.txt [--journal lfw_results/embeddings_arcface.npz]
Output: conference/results/pipeline_check.json
"""
import argparse, json, os, sys, time
import numpy as np, cv2, onnxruntime as ort
from insightface.model_zoo import get_model
from insightface.utils import face_align
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, read_pairs, image_list, identity

ap = argparse.ArgumentParser()
ap.add_argument('--lfw', default='lfw-deepfunneled'); ap.add_argument('--pairs', default='pairs.txt')
ap.add_argument('--journal', default='lfw_results/embeddings_arcface.npz'); ap.add_argument('--threads', type=int, default=2)
ap.add_argument('--models', default=os.path.expanduser('~/.insightface/models/buffalo_l')); a = ap.parse_args()
names = image_list(read_pairs(a.pairs)[:1800])
det = get_model(os.path.join(a.models, 'det_10g.onnx'), providers=['CPUExecutionProvider']); det.prepare(ctx_id=-1, input_size=(320, 320))
so = ort.SessionOptions(); so.intra_op_num_threads = a.threads
sess = ort.InferenceSession(os.path.join(a.models, 'w600k_r50.onnx'), so, providers=['CPUExecutionProvider']); inp = sess.get_inputs()[0].name
crops = []
for n in names:
    im = cv2.imread(os.path.join(a.lfw, identity(n), n)); bb, kps = det.detect(im, max_num=0, metric='default')
    k = int(np.argmax((bb[:, 2] - bb[:, 0]) * (bb[:, 3] - bb[:, 1]))); crops.append(face_align.norm_crop(im, kps[k], image_size=112))
E = {'largest_bgr': [], 'largest_swapped': []}; t0 = time.time()
for s in range(0, len(crops), 16):
    for key, swap in (('largest_bgr', True), ('largest_swapped', False)):
        b = cv2.dnn.blobFromImages(crops[s:s + 16], 1 / 127.5, (112, 112), (127.5,) * 3, swapRB=swap); f = sess.run(None, {inp: b})[0]
        E[key].append(f / np.linalg.norm(f, axis=1, keepdims=True))
E = {k: np.concatenate(v) for k, v in E.items()}
if os.path.exists(a.journal):
    J = np.load(a.journal, allow_pickle=True); jn = {os.path.basename(k): i for i, k in enumerate(J['keys'])}
    V = J['vecs'][[jn[n] for n in names]].astype(np.float32); E['journal'] = V / np.linalg.norm(V, axis=1, keepdims=True)
_, lab = np.unique([identity(n) for n in names], return_inverse=True); iu = np.triu_indices(len(names), 1); same = lab[iu[0]] == lab[iu[1]]
out = {'n_images': len(names), 'n_gen': int(same.sum()), 'n_imp': int((~same).sum()), 'paths': {}}
for k, X in E.items():
    s = (X @ X.T)[iu]; g, im = s[same], s[~same]
    out['paths'][k] = {'tar50': float((g >= 0.5).mean()), 'fa50': int((im >= 0.5).sum()), 'tar40': float((g >= 0.4).mean()), 'fa40': int((im >= 0.4).sum()),
                       'mean_genuine': float(g.mean()), 'mean_impostor': float(im.mean())}
    print(k, {kk: round(v, 4) for kk, v in out['paths'][k].items()})
os.makedirs(RESULTS, exist_ok=True); json.dump(out, open(os.path.join(RESULTS, 'pipeline_check.json'), 'w'), indent=1)

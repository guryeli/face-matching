"""Face size versus box size (conference paper, Section "Evaluation protocols"): how wide the detector box is inside
the aligned 112-pixel crop. For one image of 300 randomly chosen LFW persons (numpy default_rng(0), first image of each
person), the buffalo_l detector (SCRFD-10GF, 320 x 320) finds the largest face; its box is mapped into the crop with
the similarity transform of the 5-point alignment (insightface estimate_norm, as used by norm_crop).

Usage:  python conference/box_crop_ratio.py --lfw lfw-deepfunneled
Output: conference/results/box_crop_ratio.json
"""
import argparse, glob, json, os, sys
import numpy as np, cv2
from insightface.model_zoo import get_model
from insightface.utils import face_align
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS

ap = argparse.ArgumentParser(); ap.add_argument('--lfw', default='lfw-deepfunneled')
ap.add_argument('--models', default=os.path.expanduser('~/.insightface/models/buffalo_l')); a = ap.parse_args()
det = get_model(os.path.join(a.models, 'det_10g.onnx'), providers=['CPUExecutionProvider']); det.prepare(ctx_id=-1, input_size=(320, 320))
rng = np.random.default_rng(0); people = sorted(os.listdir(a.lfw))
files = [sorted(glob.glob(os.path.join(a.lfw, p, '*.jpg')))[0] for p in rng.choice(people, 300, replace=False)]
w_crop = []
for f in files:
    im = cv2.imread(f); bb, kps = det.detect(im, max_num=0, metric='default')
    if len(bb) == 0: continue
    k = int(np.argmax((bb[:, 2] - bb[:, 0]) * (bb[:, 3] - bb[:, 1])))
    M = face_align.estimate_norm(kps[k], 112); s = np.sqrt(abs(np.linalg.det(M[:, :2])))
    w_crop.append((bb[k, 2] - bb[k, 0]) * s)
w = np.array(w_crop); r = 112 / w
res = {'n_images': int(len(w)), 'box_width_in_112_crop_median': float(np.median(w)), 'box_width_iqr': [float(x) for x in np.percentile(w, [25, 75])],
       'crop_side_over_box_width_median': float(np.median(r)), 'iqr': [float(x) for x in np.percentile(r, [25, 75])],
       'detector': 'SCRFD-10GF (buffalo_l det_10g), 320x320 input, largest face; 300 LFW people, first image each, numpy default_rng(0)'}
os.makedirs(RESULTS, exist_ok=True); json.dump(res, open(os.path.join(RESULTS, 'box_crop_ratio.json'), 'w'), indent=1)
print(json.dumps(res, indent=1))

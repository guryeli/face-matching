"""ArcFace embeddings of all 7,701 LFW View 2 images with the preprocessing of the application (conference paper).

Every image is read with OpenCV (BGR channel order, as the application reads camera frames). The InsightFace buffalo_l
detector (SCRFD-10GF, 320 x 320 input) finds the faces; the face closest to the image centre, which is the labelled
person in LFW, is aligned to 112 x 112 pixels with its five landmarks (insightface norm_crop). For each face size r,
the aligned crop is down-sampled to r x r (INTER_AREA) and up-sampled back to 112 x 112 (INTER_LINEAR); r = 112 is the
crop itself. The embedding is computed with the buffalo_l recognition model (w600k_r50, ONNX Runtime, CPU); the blob is
built with swapRB=True, i.e., the network receives RGB, exactly as insightface does inside FaceAnalysis.get().

Usage:  python conference/extract_embeddings.py --lfw lfw-deepfunneled --pairs pairs.txt [--sizes 112,64,48,32,24,16]
Output: conference/cache/crops_centre.npz and conference/cache/emb_<r>.npz (derived from LFW, not committed).
The work is saved in chunks, so an interrupted run continues where it stopped. On a two-core CPU one size of all
7,701 images takes about 15-25 minutes.
"""
import argparse, os, sys, time
import numpy as np, cv2, onnxruntime as ort
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CACHE, SIZES, read_pairs, image_list, identity

ap = argparse.ArgumentParser()
ap.add_argument('--lfw', default='lfw-deepfunneled'); ap.add_argument('--pairs', default='pairs.txt')
ap.add_argument('--sizes', default=','.join(map(str, SIZES))); ap.add_argument('--threads', type=int, default=2)
ap.add_argument('--models', default=os.path.expanduser('~/.insightface/models/buffalo_l'))
ap.add_argument('--limit', type=int, default=0, help='use only the first N images (for a quick test)')
a = ap.parse_args()
os.makedirs(CACHE, exist_ok=True)
names = image_list(read_pairs(a.pairs))
if a.limit: names = names[:a.limit]
suffix = f'_first{a.limit}' if a.limit else ''

cf = os.path.join(CACHE, f'crops_centre{suffix}.npz')
if not os.path.exists(cf):
    from insightface.model_zoo import get_model
    from insightface.utils import face_align
    det = get_model(os.path.join(a.models, 'det_10g.onnx'), providers=['CPUExecutionProvider'])
    det.prepare(ctx_id=-1, input_size=(320, 320))
    crops = np.zeros((len(names), 112, 112, 3), np.uint8); nface = np.zeros(len(names), int)
    centre_is_largest = np.ones(len(names), bool); t0 = time.time()
    for i, n in enumerate(names):
        im = cv2.imread(os.path.join(a.lfw, identity(n), n))                      # BGR
        bb, kps = det.detect(im, max_num=0, metric='default'); nface[i] = len(bb)
        if len(bb) == 0:
            raise SystemExit(f'no face found in {n}')
        h, w = im.shape[:2]; cx = (bb[:, 0] + bb[:, 2]) / 2; cy = (bb[:, 1] + bb[:, 3]) / 2
        c = int(np.argmin((cx - w / 2) ** 2 + (cy - h / 2) ** 2))                    # LFW labels the centred face
        centre_is_largest[i] = c == int(np.argmax((bb[:, 2] - bb[:, 0]) * (bb[:, 3] - bb[:, 1])))
        crops[i] = face_align.norm_crop(im, kps[c], image_size=112)
        if i % 1000 == 0: print('detect', i, f'{time.time() - t0:.0f} s', flush=True)
    np.savez(cf, names=np.array(names), crops=crops, nface=nface, centre_is_largest=centre_is_largest)
Z = np.load(cf); crops = Z['crops']
print(f"images: {len(names)}; with several faces: {int((Z['nface'] > 1).sum())}; "
      f"centre face is not the largest: {int((~Z['centre_is_largest']).sum())}", flush=True)

so = ort.SessionOptions(); so.intra_op_num_threads = a.threads
sess = ort.InferenceSession(os.path.join(a.models, 'w600k_r50.onnx'), so, providers=['CPUExecutionProvider'])
inp = sess.get_inputs()[0].name


def embed(X):
    b = cv2.dnn.blobFromImages(X, 1 / 127.5, (112, 112), (127.5,) * 3, swapRB=True)
    f = sess.run(None, {inp: b})[0]
    return f / np.linalg.norm(f, axis=1, keepdims=True)


for r in [int(x) for x in a.sizes.split(',')]:
    out = os.path.join(CACHE, f'emb_{r}{suffix}.npz')
    if os.path.exists(out): continue
    t0 = time.time(); parts = []
    for c0 in range(0, len(names), 800):
        fc = os.path.join(CACHE, f'part_{r}{suffix}_{c0:05d}.npy')
        if not os.path.exists(fc):
            E = []
            for s in range(c0, min(c0 + 800, len(names)), 16):
                X = list(crops[s:min(s + 16, c0 + 800, len(names))])
                if r != 112:
                    X = [cv2.resize(cv2.resize(x, (r, r), interpolation=cv2.INTER_AREA), (112, 112),
                                    interpolation=cv2.INTER_LINEAR) for x in X]
                E.append(embed(X))
            np.save(fc, np.concatenate(E).astype(np.float32))
        parts.append(np.load(fc))
    np.savez(out, names=np.array(names), E=np.concatenate(parts))
    for c0 in range(0, len(names), 800):
        os.remove(os.path.join(CACHE, f'part_{r}{suffix}_{c0:05d}.npy'))
    print(f'size {r}: {time.time() - t0:.0f} s', flush=True)

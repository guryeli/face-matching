# Conference paper: face verification for watch-list alerts

Scripts of the conference paper *Face Verification for Watch-List Alerts in Live Video Surveillance: Decision
Threshold and Minimum Face Size* (Güryeli & Deniz). LFW (deep-funneled) and `pairs.txt` must be obtained from the
original source; the crops and embeddings derived from them are written to `conference/cache/`, which is not committed.
Run the scripts from the repository root.

All embeddings use the preprocessing of the real-time application (`realtime-surveillance`, face verification module):
the image is read with OpenCV in BGR order, the InsightFace buffalo_l detector (SCRFD-10GF, 320 × 320) finds the faces,
the face closest to the image centre (the labelled person in LFW) is aligned to 112 × 112 pixels, and the buffalo_l
ArcFace model (w600k_r50) computes the embedding on the CPU with ONNX Runtime.

| Order | Script | Content | Output in `results/` |
|---|---|---|---|
| 1 | `extract_embeddings.py` | Aligned crops of all 7,701 images and their embeddings at the face sizes 112, 64, 48, 32, 24, and 16 pixels (crop down-sampled with INTER_AREA and up-sampled with INTER_LINEAR). Resumable; about 15–25 min per size on a two-core CPU. | (cache only) |
| 2 | `box_crop_ratio.py` | Width of the detector box inside the 112-pixel crop (300 images): crop side ≈ 1.38 × box width. | `box_crop_ratio.json` |
| 3 | `lfw_threshold_curve.py` | P1: TAR and false accepts versus the threshold over all 29.6 million impostor pairs (Fig. 1), TAR at FAR = 10⁻³…10⁻⁶, every impostor pair above 0.50, and the watch-list search (DIR / FPIR, N = 10, 100, 500, 20 repetitions). | `threshold_curve.json`, `threshold_points.json`, `false_accepts_050.json`, `open_set.json`, `fig_threshold.*` |
| 4 | `lfw_face_size.py` | P2: 10-fold accuracy, TAR (95% Wilson interval) and false accepts (95% Poisson interval) at θ = 0.50 and 0.40 for each face size (Table 1, Fig. 2). | `lfw_face_size.json`, `fig_face_size.*` |
| 5 | `pipeline_check.py` | Why the values differ from the companion journal study: colour order and face selection on the first three folds. | `pipeline_check.json` |

```bash
python conference/extract_embeddings.py --lfw lfw-deepfunneled --pairs pairs.txt
python conference/box_crop_ratio.py --lfw lfw-deepfunneled
python conference/lfw_threshold_curve.py
python conference/lfw_face_size.py --pairs pairs.txt
python conference/pipeline_check.py --lfw lfw-deepfunneled --pairs pairs.txt
```

`common.py` holds the pair reader, the confidence intervals and `ALIASES`: identity pairs that are the same person
filed under two names in LFW (e.g., Joseph and Sepp Blatter, Nan Wang and Wang Nan). They were found by inspecting the
impostor pairs above 0.50 (`results/false_accepts_050.json`); they are counted separately in the results and are not
removed from any rate.

**Difference from the journal evaluation.** `ArcFace.py` of this repository (used by `eval_lfw.py` for the journal
study) converts the image to RGB before passing it to InsightFace, which expects BGR, and keeps the first detected face.
The scripts in this folder follow the application instead (BGR, centred face). `pipeline_check.py` quantifies the
difference; `ArcFace.py` itself is left unchanged so that the journal results remain reproducible.

`results/` contains the values reported in the paper.

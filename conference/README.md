# Conference paper: face verification for watch-list alerts

Scripts for the additional analyses of the conference paper *Face Verification for Watch-List Alerts in Live Video
Surveillance: Choosing the Model, the Decision Threshold and the Minimum Face Size* (Güryeli & Deniz).
Run them from the repository root after `eval_lfw.py` (LFW and `pairs.txt` must be obtained from the original source).

| Script | Content |
|---|---|
| `lfw_threshold_curve.py` | TAR / FAR of ArcFace versus the decision threshold over all 29.6 million pairs of LFW View 2 (Fig. 1). |
| `lfw_face_size.py` | Effect of the face size (aligned face down-sampled to r × r pixels and up-sampled back) on the accuracy and on TAR / false accepts at the thresholds 0.50 and 0.40 (Fig. 2; first 3 folds of View 2). |

`results/` contains the values reported in the paper.

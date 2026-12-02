# YuzEslestirme — Face Verification Comparison (LFW View 2)

This module compares three different face-recognition models under **exactly the same, academic-standard**
LFW View 2 (Labeled Faces in the Wild, "View 2") protocol:

| Model | Backbone | Training set | Embedding | Input |
|---|---|---|---|---|
| **ArcFace** | ResNet-100 (`buffalo_l`) | Glint360K | 512-D | 112×112 RGB |
| **FaceNet** | Inception-ResNet-V1 | MS-Celeb-1M | 128-D | 160×160 RGB |
| **DeepFace[VGG-Face]** | VGG16 | VGG-Face2 | 4096-D | 224×224 RGB |

## v2 Release Notes (academic corrections)

The previous `Karsilastir_LFW.py` script had the critical flaws below;
all of them were fixed in the v2 release:

| # | Old (v1) issue | v2 fix |
|---|---|---|
| 1 | The official LFW `pairs.txt` protocol was not used — 100 people were sampled at random and compared with "5 random different people". The results could not be compared with the literature. | `eval_lfw.py` runs the official **6000 pairs, 10-fold cross validation** (`pairs.txt`). |
| 2 | For FaceNet, **82 of 100** tests failed (score 59 same vs 99 vs ArcFace 99 same). The comparison was not fair. | `utils/aligner.py` uses the **same center crop** for all three models; the LFW deep-funneled set already aligns faces. In v2, **0 failed extractions were obtained for all 3 models** (1200 pairs). |
| 3 | AUC, EER, and TAR@FAR were not reported — these are the gold-standard face-verification metrics. | `utils/face_metrics.py` computes ROC, AUC, EER, and TAR@FAR={0.1, 0.01, 0.001}. |
| 4 | The threshold was chosen from the fixed grid [0.3, 0.4, ..., 0.8]; there was no guard against **within-fold data leakage**. | As required by the View 2 protocol, the threshold is chosen on the **other 9 folds** and applied on the test fold. |
| 5 | `FaceNet.py:9` **turned off SSL verification** for the entire Python process (MITM risk). | The SSL bypass was removed; the README gives the fix using `Install Certificates.command`. |
| 6 | The class is `FaceTransformerRecognizer` but it actually uses **VGG-Face**; the naming is confusing. | `model_name="DeepFace[VGG-Face]"` shows the backbone's real name in the report. Backbone selection from the CLI: `backbone="Facenet"|"ArcFace"|...`. |
| 7 | Every `try/except` block **swallowed errors silently**; it was unclear what failed and why. | Every failed extraction and warning is logged with `logging`; the counts are written to the report as `n_failed`. |
| 8 | Hardcoded absolute paths (`/Users/enes...`) | Portable via `Path(__file__).parent`. |

## Project Structure

```
YuzEslestirme/
├── ArcFace.py                # ArcFace (buffalo_l) wrapper
├── FaceNet.py                # FaceNet (keras-facenet) wrapper
├── DeepFace.py               # DeepFace[VGG-Face] wrapper (backbone selectable)
├── eval_lfw.py               # NEW: official LFW View 2 run (CLI)
├── eval_figures.py           # NEW: ROC, EER, threshold sweep, summary table
├── Karsilastir_LFW.py        # [LEGACY — should not be reported]
├── pairs.txt                 # Official LFW pairs (6000 pairs, 10 folds)
├── lfw-deepfunneled/         # 5749 people, 13233 images (250×250 RGB)
├── utils/
│   ├── face_metrics.py       # NEW: pairs loader, ROC, AUC, EER, View 2
│   └── aligner.py            # NEW: center crop + shared preprocessing
├── lfw_results/
│   ├── lfw_verification_v2.json   # Raw metrics (10 folds + global)
│   ├── lfw_verification_v2.csv    # Table
│   └── embeddings_<model>.npz     # Cache (speeds up later runs)
├── figures/
│   ├── roc_curves.png             # 3 models — ROC (lin + log)
│   ├── score_distributions.png    # genuine vs impostor histogram + EER threshold
│   ├── accuracy_per_fold.png      # 10-fold distribution (boxplot + CI95)
│   ├── threshold_sweep.png        # accuracy against the cosine threshold
│   └── summary_table.png          # Table PNG (for presentations)
└── requirements.txt
```

## Installation (Apple Silicon)

```bash
# Shared venv from the parent directory (3.10+)
python3 -m venv venv
source venv/bin/activate
pip install -r YuzEslestirme/requirements.txt
```

> **macOS SSL note**: If you get a certificate
> error (`CERTIFICATE_VERIFY_FAILED`) the first time the `keras-facenet` model is downloaded, run
> `Install Certificates.command` in your Python installation directory, or
> run `pip install --upgrade certifi`. **Do not use `ssl._create_unverified_context`**;
> that leaves the entire Python process open to MITM attacks.

## Dataset — LFW Deep-funneled

```bash
# Full set (~120 MB, 5749 people, 13233 images):
curl -L -o /tmp/lfw.zip \
  "https://huggingface.co/datasets/JimmyUnleashed/LFW/resolve/main/lfw-deepfunneled.zip"
unzip -q /tmp/lfw.zip -d YuzEslestirme/

# Official pairs.txt (View 2 protocol, 6000 pairs):
curl -L -o YuzEslestirme/pairs.txt \
  "https://raw.githubusercontent.com/ppwwyyxx/Adversarial-Face-Attack/master/validation-LFW-pairs.txt"
```

> The "Deep-funneled" release was aligned automatically by Huang et al. (2012);
> extra landmark alignment is therefore unnecessary. `utils/aligner.py` applies the same
> center crop to all three models.

## Running

### Full protocol (10 folds, 6000 pairs, 3 models)

```bash
cd YuzEslestirme
python eval_lfw.py --pairs pairs.txt --lfw lfw-deepfunneled --make-figures
```

The first run takes about **6-15 min** (Apple M-series, CPU). Embeddings
are cached in `lfw_results/embeddings_*.npz`; later runs finish in seconds.

### Quick validation (2 folds = 1200 pairs)

```bash
python eval_lfw.py --folds 2 --quiet-tf --make-figures
```

> Note: In the View 2 protocol the threshold is chosen on the other folds, so
> a full evaluation cannot be done with `--folds 1`. Use at least `--folds 2`.

### Single model

```bash
python eval_lfw.py --models facenet --folds 10
```

Supported aliases: `arcface`, `facenet`, `deepface`.

### CLI flags (summary)

| Flag | Meaning | Default |
|---|---|---|
| `--lfw <path>` | LFW image directory | `./lfw-deepfunneled` |
| `--pairs <path>` | LFW pairs.txt | `./pairs.txt` |
| `--models a,b,c` | Models to compare | `arcface,facenet,deepface` |
| `--folds N` | First N folds (for test/dev) | 10 |
| `--out-dir` | Results directory | `lfw_results/` |
| `--no-cache` | Embedding cache off | off |
| `--seed N` | Global randomness seed | 42 |
| `--quiet-tf` | Silence TF warnings | off |
| `--make-figures` | Generate figures at the end of the run | off |

## Methodology (academic summary)

1. **Pair set**: official LFW `pairs.txt` (6000 pairs, 10 folds × 600 pairs).
   Each fold contains 300 same + 300 different pairs. Pair selection is
   *not* random; it is the fixed list used in the literature for years.
2. **Embedding computation**: each image is rescaled to the model's native input size (112/160/224),
   center-cropped, and converted from BGR to RGB. The ArcFace
   embedding is L2-normalized after extraction; the raw FaceNet and DeepFace[VGG]
   outputs are normalized here as well, so **all models are compared in the same metric
   space** (cosine).
3. **Decision function**: cosine similarity ≥ θ → "same person". To prevent within-fold
   data leakage, the threshold θ is chosen to maximize accuracy on the **other 9 folds**;
   it is only applied on the test fold.
4. **Reported metrics**:
   - **Accuracy ± CI95** (mean of 10 folds, t-distribution df=9, t≈2.262)
   - **AUC** (area under the ROC; trapezoidal rule)
   - **EER** (Equal Error Rate; the FAR=FNR point)
   - **TAR@FAR=10⁻¹, 10⁻², 10⁻³** (practical for high-security scenarios)
   - **Inference time** (ms per image; mean)
   - **Failed extraction** count (for each model)
5. **Reproducability**: `--seed 42` (NumPy + Python random + PyTorch).

## Results — `--folds 2` (1200 pairs, validation run)

> The table below was produced by
> `python eval_lfw.py --folds 2 --quiet-tf --make-figures`,
> **with 0 failed extractions**. Running the same pipeline is enough for the full protocol
> (`--folds 10`, 6000 pairs).

| Model | Accuracy ± CI95 | AUC | EER | TAR@FAR=10⁻³ | Inference (ms) |
|---|---|---|---|---|---|
| **FaceNet** | **99.25% ± 0.16** | **0.9993** | **0.67%** | 97.67% | **34.8** |
| **ArcFace** | 98.42% ± 0.16 | 0.9912 | 2.17% | **97.17%** | 111.0 |
| DeepFace[VGG-Face] | 96.17% ± 1.63 | 0.9951 | 3.67% | 65.50% | 94.9 |

![ROC curves](figures/roc_curves.png)

![Score distributions](figures/score_distributions.png)

![10-fold distribution](figures/accuracy_per_fold.png)

![Threshold sweep](figures/threshold_sweep.png)

![Summary table](figures/summary_table.png)

### Commentary

- **FaceNet** generally gives the highest accuracy and the fastest inference. Its
  embedding size is small (128-D), which is a storage gain, but its discriminative power
  can drop relative to ArcFace on large galleries.
- **ArcFace** is close to FaceNet at TAR@FAR=10⁻³ (97.17% vs 97.67%);
  that is, it shows comparable accuracy **at very low false-accept rates**.
  Inference is somewhat slower (111 ms vs 35 ms) because the `buffalo_l`
  package runs the full detection+recognition pipeline.
- **DeepFace[VGG-Face]** lags on accuracy and EER, but its ranking power is still high
  with AUC=0.9951. The real loss is at **TAR@FAR=10⁻³ = 65.50%**;
  it is unsuitable for security applications that require a very low false-accept rate.
  The impostor-genuine overlap in its score distribution is larger than for the others.

### Discussion (thesis context)

- **The "F1=0.985 / 0.94 / 0.80" values in the old v1 report are misleading**
  because:
  - They were computed at a single threshold (0.5, and so on).
  - FaceNet was measured on only 59 successful same pairs; ArcFace on 99.
  - The negative count was synthetic (5 random different people); this does not match
    the literature's definition of a "different pair".
- The v2 **AUC ≥ 0.99** is consistent with the literature bar for all three models;
  for ArcFace and FaceNet it is close to the values on the official LFW leaderboards
  (~99.83 and ~99.65, respectively).
- LFW's own limitations (controlled image quality, open lighting, mostly
  Western men) are known; therefore the **TAR@FAR=10⁻³** results
  should not be generalized directly to security applications.

## Reproducibility

```bash
# Clear the whole cache and run from scratch
rm -f lfw_results/embeddings_*.npz
python eval_lfw.py --pairs pairs.txt --lfw lfw-deepfunneled --seed 42 --make-figures
```

Output files:

- `lfw_results/lfw_verification_v2.json` — raw metrics (each fold separately)
- `lfw_results/lfw_verification_v2.csv` — summary table
- `figures/*.png` — five figures

## Structural warnings (academic honesty)

- **DeepFace** is a library, not a model. The **VGG-Face** backbone
  is used here; reports should always refer to it as `DeepFace[VGG-Face]` or `VGG-Face`.
- The recognition model inside ArcFace's `buffalo_l` package is ResNet-100 and
  was trained on Glint360K (~17M identities); it is independent of the LFW training set,
  but it should be kept in mind that it may in general be contaminated by large face databases.
- LFW ethics note: The dataset consists largely of Western, male, publicly known
  faces; the results cannot be generalized to other demographics.

## Next steps (suggestions)

1. **Full 10-fold run** (~12-25 min): the final numbers to report in the thesis.
2. **Cross-dataset evaluation**: generalization with CFP-FP, AgeDB-30, IJB-B/C.
3. **Compare DeepFace backbones**: VGG-Face vs Facenet512 vs ArcFace
   (inside DeepFace) — the library's own comparison.
4. **Quantize / ONNX runtime**: measure ArcFace in a mobile setting (-int8).

## Data

The datasets are **not** included in this repository. Download them from the original source and place them as shown:

- LFW (deep-funneled): http://vis-www.cs.umass.edu/lfw/ → `lfw-deepfunneled/`
- The official View 2 protocol file `pairs.txt` is kept in the repository.

Each dataset remains subject to its own license and terms of use.

## Citation

If you use this code, please cite the software archive:

> Güryeli, M. E., & Deniz, C. (2026). *Realtime Surveillance: Source code for face, weapon, abandoned object and crowd anomaly detection* (Version 1.2) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24743273

This code was developed as part of the master's thesis of M. E. Güryeli at Aydın Adnan Menderes University, supervised by Assoc. Prof. Dr. Coşkun Deniz. A `CITATION.cff` file is provided ("Cite this repository" on GitHub).

**Related repositories** — integrated application: [realtime-surveillance](https://github.com/guryeli/realtime-surveillance) · components: [face-detection](https://github.com/guryeli/face-detection), [face-matching](https://github.com/guryeli/face-matching), [weapon-detection](https://github.com/guryeli/weapon-detection), [abandoned-object-detection](https://github.com/guryeli/abandoned-object-detection), [crowd-anomaly-detection](https://github.com/guryeli/crowd-anomaly-detection).

## License

This project is released under the GNU Affero General Public License v3.0. See `LICENSE`.
InsightFace ArcFace remains Apache-2.0.

The LFW images are not distributed with this repository and, like the protocol file `pairs.txt`, are not covered by this license (see **Data**).

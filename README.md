# Detecting AI-Generated Images with Deep Learning (CIFAKE)

A convolutional neural network that tells real photographs from AI-generated images, built and evaluated on the
[CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) benchmark.
The final model reaches **96.39% ± 0.68% test accuracy** (mean ± standard deviation over four random seeds),
with **96.13% precision** and **96.69% recall** on the fake class.

This is a course project for a deep learning course (UBC Okanagan). A full write-up is in
[`report/CIFAKE_Technical_Report.pdf`](report/CIFAKE_Technical_Report.pdf).

![Test accuracy and precision per run](figures/results_summary.png)

## Objective

AI image generators now produce pictures that people struggle to tell apart from photographs (in a large Microsoft study,
participants were right only 62% of the time). This project asks how well a small deep learning model can do the job, and
which design choices matter. The starting point was a public Kaggle notebook that reports about 91.0% test accuracy.
We rebuilt a small CNN as a controlled baseline and changed **one factor at a time**: training schedule, network design and
data augmentation, then measured each change on the same data split.

## Dataset

[CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) (Bird & Lotfi, 2024):
120,000 RGB images of 32×32 pixels, balanced between two classes. The real images come from CIFAR-10; the fake images were
generated with Stable Diffusion 1.4 for the same ten classes. There are 100,000 training and 20,000 test images.

- Labels: `FAKE = 0`, `REAL = 1` (alphabetical folder order). The model outputs P(real); above 0.5 means REAL.
- 10% of the training set (10,000 images, seed 42) is held out for validation. The test set is only used to score finished runs.
- The data is not included in this repository. It is downloaded from Kaggle (see *How to reproduce*).

## Approach

| Run | Description | Parameters | Epochs | Acc. (%) | Prec. (%) | Rec. (%) | Fakes missed | Real flagged |
|---|---|---|---|---|---|---|---|---|
| A | Small CNN, 5 epochs (re-implemented baseline) | 78,945 | 5 | 90.2 | 86.4 | 95.4 | 463 | 1,504 |
| B | Same CNN, up to 30 epochs, early stopping + LR reduction | 78,945 | 28 | 94.3 | 94.3 | 94.2 | 577 | 570 |
| C | Wider CNN with batch normalization (seed 42) | 304,993 | 30 | 96.9 | 96.7 | 97.0 | 301 | 328 |
| D | Run C + random flip and translation | 304,993 | 24 | 96.2 | 94.7 | 97.8 | 221 | 550 |
| Baseline | aabhak02's public notebook, **as reported** (not re-run) | n/a | 5 | 91.0 | 95.9 | 85.7 | n/a | n/a |

Precision and recall are for the fake class (FAKE is the positive class). Runs A, B and D are single runs (seed 42).
Run C is also repeated with three more seeds:

| Seed | Epochs | Acc. (%) | Prec. (%) | Rec. (%) |
|---|---|---|---|---|
| 42 | 30 | 96.86 | 96.73 | 96.99 |
| 7 | 12 | 95.39 | 94.61 | 96.27 |
| 123 | 30 | 96.69 | 96.78 | 96.60 |
| 2024 | 24 | 96.63 | 96.39 | 96.88 |
| **Mean ± SD** | | **96.39 ± 0.68** | **96.13 ± 1.03** | **96.69 ± 0.32** |

Architectures (Runs A/B on the left, C/D on the right):

![Network architectures](figures/architectures.png)

Training settings shared by all runs: Adam (learning rate 1e-3), binary cross-entropy, batch size 128. Runs B to D use
early stopping on validation accuracy (patience 5, best weights restored) and halve the learning rate when validation loss
stalls for two epochs (minimum 1e-5). Epoch ceiling: 30 (50 for Run D).

## Key findings

1. **The final model (Run C) reaches 96.39% ± 0.68% accuracy** (mean ± SD over four seeds; the saved model, seed 42,
   scores 96.86%). Every seed beats the best small-network run, so the ranking is not an accident of one initialization,
   but seed 7 is clearly weaker (95.39%), so differences of about a point or less should not be over-interpreted.
2. **Training schedule mattered most, then network design.** Longer training with early stopping and learning-rate reduction gave
   about +4.1 points over the 5-epoch run. Widening the CNN and adding batch normalization gave about +2.1 points on average over
   the longer-trained small network.
3. **Against the public baseline notebook** (91.0% accuracy, 95.9% precision, 85.7% recall, as reported), Run C gains about 5.4 points
   in accuracy and 11 points in recall. Precision is on par (96.1% mean), so the gain is in accuracy and recall.
4. **Augmentation gave no clear gain** (96.2% for Run D, one seed, within the seed-to-seed spread of Run C). It shifted
   the balance toward recall (97.8%) at the cost of precision (94.7%) and made early training less stable.
5. **Errors are balanced for Run C:** 301 fakes missed and 328 real images wrongly flagged out of 10,000 each.
6. **Dataset note:** about 89% of grayscale test images are fake, so colour statistics may act as a shortcut (not tested).
7. **Mild overfitting:** training accuracy approaches 100% while validation accuracy plateaus near 96.7%.

![Confusion matrix of Run C](figures/confusion_matrix_run_c.png)

![Validation accuracy per epoch](figures/validation_curves.png)

## Repository structure

```
.
├── README.md
├── requirements.txt
├── LICENSE
├── notebooks/
│   └── cifake_experiments.ipynb     # all code: data loading, models, training, evaluation, figures
├── results/
│   ├── results_table.csv            # one row per run (plus the reported baseline)
│   └── seed_runs_run_c.csv          # Run C repeated with 4 seeds
├── figures/                         # figures used in the report and this README
├── models/                          # trained models (see below)
└── report/
    └── CIFAKE_Technical_Report.pdf  # 4-page technical report
```

## How to reproduce

The code is a single Jupyter notebook, `notebooks/cifake_experiments.ipynb`, written for TensorFlow/Keras. It was run on
Kaggle (Python 3.13, TensorFlow 2.21.0, GPU T4).

### On Kaggle (recommended)

1. Create a new Kaggle notebook and upload `notebooks/cifake_experiments.ipynb` (*File → Import notebook*).
2. Click *Add Input* and add the dataset **CIFAKE: Real and AI-generated synthetic images** (`birdy654`).
3. In the settings, set *Accelerator* to a GPU. Internet is not needed.
4. Run all cells. The first data load is slow on Kaggle (about 25 minutes in our run, because 100,000 small files are read
   lazily); after that, the small model trains at about 3 seconds per epoch.

### Locally

1. `pip install -r requirements.txt`
2. Download the dataset (needs a [Kaggle API token](https://www.kaggle.com/docs/api)):
   `kaggle datasets download -d birdy654/cifake-real-and-ai-generated-synthetic-images` and unzip it so that
   `train/FAKE`, `train/REAL`, `test/FAKE` and `test/REAL` exist.
3. In the notebook, the cell that finds the data searches `/kaggle/input`. Replace it with `DATA_ROOT = "path/to/unzipped/folder"`.
   (The local route has not been tested; the notebook was run on Kaggle.)
4. Run all cells. A GPU is strongly recommended.

Results will differ slightly between runs (GPU training is not perfectly deterministic), typically by about a tenth of a point.

## Trained models

`models/C_wide_bn.keras` is the trained Run C model (seed 42). If it is not present, run the notebook; training Run C takes
a few minutes on a GPU after the data has loaded. To use it:

```python
from tensorflow import keras
import numpy as np

model = keras.models.load_model("models/C_wide_bn.keras")
# x: float array of shape (N, 32, 32, 3) with raw pixel values 0-255 (the model rescales internally)
p_real = model.predict(x).ravel()      # probability that each image is REAL
is_fake = p_real < 0.5
```

## Limitations

- **One generator, low resolution.** All fakes come from Stable Diffusion 1.4, at 32×32 pixels. Detectors trained on one
  generator are known to transfer poorly to others, and we did not test other generators or real-world photographs.
- Runs A, B and D use a single seed, the four seeds of Run C differ by about 0.7 points (SD), and the baseline figures come from the notebook rather than our own re-run.
- Runs were compared on the test set, so the reported accuracy of the selected model may be slightly optimistic.
- No tests for robustness to compression or resizing, and no explainability analysis.
- Hyperparameters other than those described were not tuned.

## Future work

Test on other generators and higher resolutions, train on a mixture of generators, compare pretrained backbones, check robustness
to JPEG compression and resizing, and add Grad-CAM heatmaps to see which regions drive each verdict.

## References and acknowledgements

- J. J. Bird and A. Lotfi, "CIFAKE: Image classification and explainable identification of AI-generated synthetic images,"
  *IEEE Access*, vol. 12, pp. 15642-15650, 2024. doi:10.1109/ACCESS.2024.3356122
- Dataset: [CIFAKE on Kaggle](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) (birdy654).
- Baseline reference: aabhak02, ["final_detector"](https://www.kaggle.com/code/aabhak02/final-detector), Kaggle notebook.
  Its published numbers are quoted for comparison; its code is not reused here.
- T. Roca et al., "How good are humans at detecting AI-generated images? Learnings from an experiment," arXiv:2507.18640, 2025.
- Built with TensorFlow / Keras, NumPy, pandas, scikit-learn and Matplotlib.

## Author

Ebosetale (Eby) Obozele, University of British Columbia, Okanagan campus. December 2026.

Released under the [MIT License](LICENSE).

# Cardiac MRI segmentation: robustness, failure detection and a k-space ghosting detector

A cardiac MRI segmentation model can match experts on clean scans and still give a wrong ejection fraction on a scan with noise or artifacts, **with nothing to tell the user the result is wrong**. This project measures how a standard U-Net breaks under realistic MRI problems, tests two physics-based fixes, and checks which label-free signals catch the failures before they reach a report.

**Three questions:**
1. **Robustness.** How much does segmentation, and the clinical numbers computed from it, degrade under MRI problems?
2. **Failure detection.** Without the expert label, can we tell when a result is wrong?
3. **Deployment decision.** When the model changes, is the new one actually safer to use?

![Same slice under ghosting, all three models](results/figures/ghosting_examples.png)

## Summary of results

50 test patients (ACDC), end-diastole and end-systole frames, mean Dice of RV, myocardium and LV:

| Condition | Baseline | MRI augmentation (fixed) | MRI augmentation (randomized) |
|---|---|---|---|
| Clean | 0.908 | 0.906 | 0.902 |
| Noise, stronger than training | 0.444 | 0.892 | 0.885 |
| Ghosting, every 4th line | 0.395 | 0.804 | 0.800 |
| Ghosting, every 3rd line (unseen spacing) | 0.013 | 0.103 | **0.549** |
| Ghosting, columns (unseen direction) | 0.586 | 0.780 | 0.756 |

- **Physics-based augmentation** fixed noise, even beyond the training range, and the ghosting pattern seen in training.
- **Randomizing the ghosting** in training partly fixed an unseen ghosting spacing (0.103 → 0.549 Dice). That is not solved, but it's a large change.
- **A k-space ghosting detector on the input** flagged 100% of ghosted volumes and 0% of clean ones. It needs no training and no labels.
- On the baseline model, the detector together with an anatomical plausibility check caught **85% of failures, with 3% false alarms**.
- **The deployment gate held back** the randomized model because of a small drop on clean scans. That decision is borderline and is discussed below.

## Data

- **ACDC** (Automated Cardiac Diagnosis Challenge): 150 patients, short-axis cine MRI, expert labels at end-diastole (ED) and end-systole (ES). Labels: 1 = right ventricle (RV), 2 = myocardium, 3 = left ventricle (LV).
- The notebooks use the pre-processed copy `mathpluscode/ACDC` on Hugging Face: slices resampled to 192 × 192, voxel size 1 × 1 × 10 mm.
- Split: the 100 training patients are divided into training and validation (80/20 by patient); the 50 official test patients are used for testing only.
- The data is **not** included in this repository (see [Data and licences](#data-and-licences)).

## Method

### Model
A U-Net with a ResNet-34 encoder (ImageNet weights; `segmentation-models-pytorch`), with dropout before the output layer. It is applied **slice by slice**. The 10 mm spacing between slices is ten times the 1 mm in-plane spacing, so a 2D model is a standard and reasonable choice. A 2.5D variant (3 neighbouring slices as input channels) was also tested.

Training: 30 epochs, batch size 32, AdamW (learning rate 1e-3), cosine schedule, cross-entropy + Dice loss, rotation (±15°), scaling (±10%) and gamma augmentation. The best epoch is chosen on validation Dice.

### Clinical numbers
- LV volume at ED and ES gives **EDV, ESV and ejection fraction (EF)**.
- **Myocardial mass** is myocardium volume at ED × 1.05 g/mL.
- Agreement with the expert labels is shown with Bland-Altman plots.

### Simulated MRI problems

| Condition | What it simulates |
|---|---|
| `noise_low`, `noise_high_unseen` | Rician noise (σ 0.03 and 0.08); 0.08 is beyond any training noise |
| `bias_field` | Smooth intensity variation from coil sensitivity |
| `ghost_every4` | Phase error on every 4th k-space row → ghost copies of the heart |
| `ghost_every3_unseen` | Same, every 3rd row: a spacing excluded from all training |
| `ghost_cols_unseen` | Every 4th line along columns: a direction excluded from all training |
| `low_res` | In-plane resolution halved |
| `gamma_dark`, `gamma_bright` | Contrast changes |

### Label-free failure checks
- **Monte Carlo dropout:** 10 forward passes with dropout on; mean predictive entropy in a fixed central region. The alarm level is the 95th percentile on clean scans.
- **Plausibility check (on the output):** the LV volume must be 5–450 mL, myocardium ≥ 20 mL, RV ≥ 5 mL, and at least 60% of the LV border must touch myocardium.
- **K-space ghosting detector (on the input):** see below.

A volume counts as a **failure** when its mean Dice is below 0.8.

### The k-space ghosting detector
A phase error on every *n*-th k-space line adds copies of the image shifted by 1/*n* of its size. These copies show up as peaks in the image's **autocorrelation**, which is the inverse FFT of the power spectrum. The detector:
1. computes the autocorrelation of each slice;
2. for each spacing *n* = 2…8 along both axes, measures how far the autocorrelation at shifts *k*·N/*n* rises above nearby shifts;
3. takes the 90th percentile over the slices of a volume;
4. raises an alarm above the 99th percentile of **clean validation** volumes (0.044 here), never using the test set.

![Ghosting detector](results/figures/ghost_detector.png)

### Deployment gate
A candidate replaces the baseline only if its clean Dice drops by no more than 0.005 and no condition drops by more than 0.01.

## Results by run

### Run 1: baseline

| Structure | Dice (clean) |
|---|---|
| RV | 0.899 |
| Myocardium | 0.877 |
| LV | 0.930 |

- EF mean absolute error: 2.79 points. Myocardial mass was overestimated by about 4 g, so the myocardium is drawn slightly too thick.
- Under strong noise, mean Dice fell by 75%; under ghosting, by 48%.
- The worst failures came with **low** uncertainty: the model was confidently wrong. Monte Carlo dropout caught only 16% of failures.

### Run 2: corruption training and 2.5D

| Condition | Baseline | 2.5D | MRI augmentation |
|---|---|---|---|
| Clean | 0.908 | 0.904 | 0.906 |
| Noise, stronger than training | 0.444 | 0.729 | 0.892 |
| Ghosting, every 4th line (seen in training) | 0.395 | 0.458 | 0.804 |
| Ghosting, every 3rd line (unseen) | 0.013 | 0.016 | 0.103 |

- Training with MRI corruptions fixed noise and the ghosting pattern it was trained on, but **not a new ghosting spacing**: the model segmented a ghost copy as the heart.
- The plausibility check cannot catch that case, because the wrong answer looks like a real heart. This motivated run 3.
- 2.5D did not improve the apex slices, but unexpectedly improved robustness to noise.

### Run 3: physics-based fixes

**Fix 1: randomized k-space augmentation.** During training, phase errors hit every *n*-th row for *n* in {2, 4, 5, 6, 7, 8}, or a random subset of rows, with random strength. Spacing 3 and the column direction were held out.

**Fix 2:** the ghosting detector described above.

**Robustness:** see the [summary table](#summary-of-results). EF mean absolute error on clean scans: 2.49 (baseline), 2.51 (fixed), 2.13 (randomized) points.

![Robustness of the three models](results/figures/robustness.png)

**Ghosting detector:**

| Condition | Median score | Volumes flagged |
|---|---|---|
| Clean | 0.020 | 0% |
| Noise, bias field, low resolution, gamma | 0.018–0.020 | 0–2% |
| Ghosting, every 4th line | 0.273 | 100% |
| Ghosting, every 3rd line (unseen) | 0.235 | 100% |
| Ghosting, columns (unseen) | 0.293 | 100% |

**Catching failures** (mean Dice < 0.8, all conditions):

| Model | Check | Failures caught | Good results flagged |
|---|---|---|---|
| Baseline | MC dropout | 21% | 9% |
| Baseline | Plausibility (output) | 50% | 0% |
| Baseline | Ghosting detector (input) | 73% | 3% |
| Baseline | Plausibility + detector | 85% | 3% |
| Randomized augmentation | MC dropout | 79% | 16% |
| Randomized augmentation | Plausibility (output) | 9% | 0% |
| Randomized augmentation | Ghosting detector (input) | 86% | 14% |

![Which failures get flagged](results/figures/failure_detection.png)

**What this shows:**
- **Randomized augmentation generalizes better** to an unseen ghosting spacing, but an average of 0.55 still includes many failed volumes. It did not help the unseen direction, as expected, because only rows were randomized.
- **Uncertainty became informative.** With randomized augmentation, Monte Carlo dropout caught 79% of failures, compared with 21% for the baseline. The baseline's worst failures had low uncertainty; the new model's failures have high uncertainty.
- **The input check catches what the output check misses.** "Heart drawn on a ghost copy" passes the plausibility check but is flagged by the detector. For the randomized model, the failures that remain look anatomically plausible (only 9% flagged by the plausibility check), which makes an input check more important.
- **"Good results flagged" for the robust models** are mostly ghosted scans that the model handled well. The detector correctly found ghosting; the model survived it. Sending such a scan for review is still reasonable.

**Deployment gate:**
- Fixed augmentation: **DEPLOY** (clean Dice change −0.002).
- Randomized augmentation: **HOLD** (clean change −0.006, just past the 0.005 margin). The loss is in the RV (0.909 → 0.895), yet it has the lowest clean EF error.

With one training seed, a difference this small may be chance. For that reason the package also includes a **bootstrap version of the gate** (`bootstrap_gate`), which holds a model only when the drop is larger than the margin with 95% confidence. It was added after run 3 and has not been rerun on these results yet.

**Unchanged across all models:**
- apex slices are the weakest (Dice about 0.75–0.77, vs about 0.90 at mid-ventricle and base);
- myocardial mass is overestimated by 3.6–4.7 g.

![EF agreement on clean scans](results/figures/ef_bland_altman.png)

## Limitations

- **The ghosting test is partly circular.** The ghosting was simulated as exactly periodic phase errors, and the detector looks for that pattern. Real motion ghosting (breathing, heartbeat) is irregular, so 100% detection here will not carry over directly to real scans.
- One public dataset, one scanner population, one training seed per model.
- All corruptions are simulated.
- This is a research and portfolio project, not a clinical tool.

## Next steps

1. Validate the detector and the models on **real motion artifacts**.
2. Randomize the ghosting **direction** as well as the spacing.
3. Rerun the gate with the bootstrap test, and train 3 seeds per model.
4. Test on multi-vendor data (for example M&Ms) for scanner shift.

## Repository structure

```
cardiac-mri-readiness/
├── README.md
├── requirements.txt
├── .gitignore                         keeps data, weights and secrets out of Git
├── notebooks/                         self-contained Kaggle notebooks (training and full evaluation)
│   ├── 01_baseline_unet.ipynb
│   ├── 02_corruption_training_and_2p5d.ipynb
│   └── 03_kspace_augmentation_and_ghost_detector.ipynb
├── src/cardiac_readiness/             reusable, tested parts (NumPy/OpenCV, no deep-learning framework)
│   ├── corruptions.py                 Rician noise, bias field, k-space ghosting, low resolution, augmentations
│   ├── ghost_detector.py              autocorrelation-based ghosting score and calibration
│   ├── checks.py                      Dice, EF / volumes / mass, plausibility check, catch rates
│   └── gate.py                        threshold gate (runs 2–3) and bootstrap gate
├── scripts/
│   └── check_scan.py                  run the ghosting detector on NIfTI files
├── tests/
│   └── test_cardiac_readiness.py
├── results/                           tables and figures exported from the notebooks
│   └── figures/
└── tools/
    └── wait_and_download.py           waits for a Kaggle run to finish and downloads its outputs
```

The notebooks contain the training and evaluation code as it was run. The package in `src/` holds the same corruption, detector and check functions, made reusable and covered by tests.

## How to run

### The notebooks (Kaggle, GPU)
1. In Kaggle: **Create → New Notebook → File → Import Notebook**, and choose a notebook from `notebooks/`.
2. **Settings → Accelerator → GPU T4**, and turn **Internet** on (this needs a phone-verified account).
3. Run with `QUICK_TEST = True` first (a few minutes).
4. Set `QUICK_TEST = False`, then **Save Version → Save & Run All (Commit)**. A full run takes about 45–60 minutes on a T4. Results and trained weights are in the version's **Output** tab as a zip file.

The notebooks download ACDC from Hugging Face. If the download asks for a token, add a Hugging Face token as a Kaggle secret named `HF_TOKEN`.

### The package and tests (any computer, no GPU)
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests
```

### Check scans for ghosting
```bash
python scripts/check_scan.py path/to/scan.nii.gz
```
The default alarm level comes from clean ACDC validation scans. For other scanners or protocols, calibrate a new level on known-clean scans:
```python
from cardiac_readiness import calibrate_threshold
threshold = calibrate_threshold(list_of_clean_volumes)  # each volume: (H, W, slices), intensities scaled to [0, 1]
```

## Data and licences

- **ACDC:** O. Bernard et al., "Deep Learning Techniques for Automatic MRI Cardiac Multi-Structures Segmentation and Diagnosis: Is the Problem Solved?", *IEEE Transactions on Medical Imaging*, 37(11), 2018. Pre-processed copy: `mathpluscode/ACDC` on Hugging Face, licensed **CC BY-NC-SA 4.0** (non-commercial). Data and anything derived from it, including trained weights, are not distributed here.
- Code in this repository: see `LICENSE` if present.

## Author

Mahmoud Hamdy Hashim, MSc Biomedical Engineering, University of Alberta · [GitHub](https://github.com/mahmoudhamddy)

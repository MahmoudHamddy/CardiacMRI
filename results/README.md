# Results

Copied from the notebook outputs. Trained weights are not stored here (ACDC is licensed for non-commercial use, and weight files are large).

## Run 3: baseline vs fixed vs randomized MRI augmentation, with the ghosting detector

| File | Content |
|---|---|
| `run3_report.md` | full summary report |
| `run3_robustness.csv` | mean Dice and EF error per model and condition |
| `run3_ghost_detector.csv` | detector scores and share of volumes flagged per condition |
| `run3_failure_detection.csv` | failures caught and false alarms for each check |
| `run3_dice_by_slice_position.csv` | Dice at base, middle and apex slices |
| `run3_training_history.csv` | training loss and validation Dice per epoch |
| `run3_per_volume_results.csv` | Dice, plausibility flags, uncertainty and ghost score per test volume |
| `run3_clinical_measures.csv` | EDV, ESV, EF and myocardial mass per patient (model and label) |

## Figures

| File | Content |
|---|---|
| `figures/ghosting_examples.png` | same slice under each ghosting condition, all models |
| `figures/ghost_detector.png` | k-space with and without ghosting, detector score histograms |
| `figures/robustness.png` | mean Dice of the three models under each condition |
| `figures/failure_detection.png` | uncertainty vs Dice, with plausibility flags |
| `figures/ef_bland_altman.png` | EF agreement with expert labels on clean scans |
| `figures/test_conditions.png` | one slice under every simulated condition |
| `figures/training_curves.png` | training loss and validation Dice |
| `figures/dice_by_slice_position.png` | Dice at base, middle and apex |

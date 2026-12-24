# Physical Features and Spiking Reservoirs for PMUT Glucose-Loading Classification

Mohammad Zaid, Ziyi Cheng and Ashwin Seshia

This repository contains measurements from a dual-electrode aluminium nitride PMUT, models and analysis files for five glucose-loading conditions (50, 100, 250, 500 and 1000 mM). Three fresh loadings per concentration gave 15 sweeps on one device. The 46 windows taken from each sweep stay together in every split. Different partitions and random seeds reuse the same measurements.

## Find the paper results

| Paper item | Source or output |
| --- | --- |
| Measurements and splits | [Dataset](docs/DATASET.md), [raw files](data/raw/), [splits](data/splits/) |
| Figures 1–8 | [Current figures](figures/ieee_sensors/), [figure sources](figures/figure_assets.json) |
| Figures 4–7 and CNN summaries | [Numerical exports](results/ieee_sensors/) |
| Figure 8 and Table S13 | [Paired feedback reproduction](results/feedback_check/) |
| Tables S1–S13 | [Tables](results/supplementary/tables/) and [study records](results/supplementary/) |
| Evaluation details | [Methods and provenance](docs/VALIDATION.md), [results index](docs/RESULTS_INDEX.csv) |

## Reproduce the analysis figures

Use a complete checkout with the supplied arrays and model exports. From the repository root, use a Python 3.12 virtual environment with the versions used for the independent check:

```sh
python -m pip install -r requirements-report.txt
python scripts/ieee_report.py
```

The command recalculates the classifier scores, reservoir summaries, partition comparison and CNN summary from saved records. It then independently reproduces the recurrent feedback comparison from the frozen reservoir weights and fold data, fits the paired ridge classifiers, checks every feedback-on prediction against its saved counterpart and draws Figs. 4–8. It does not train new reservoirs or CNNs. See [validation details](docs/VALIDATION.md) for the input files and scope of the check.

To inspect Figs. 4–7 and the CNN summary without fitting readouts, run `python scripts/export_sensors_results.py` (standard library only). The existing `python scripts/verify_supplementary.py` checks archived evidence for S1–S12 using NumPy and pandas.

## Earlier work

The folders `figures/final`, `figures/regenerated` and the original `scripts/report.py` belong to an earlier paper version. The original configuration and records remain available for provenance. The [hardware files](hardware/) and [precision study](docs/PRECISION.md) are separate work and are not part of this manuscript's supplementary results.

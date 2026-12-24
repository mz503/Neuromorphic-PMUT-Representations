# Scripts

For the revised paper use `python scripts/ieee_report.py`. It writes the current exports and independently checks Table S13.

## Historical workflow

Run from the repository root: `python scripts/prepare_data.py`, `python scripts/evaluate.py`, then `python scripts/report.py`. `train.py --family features|reservoir|precision` regenerates fitted models; `train.py --family cnn1d --fold 0 --seed 7` starts a new neural training run. `run_notebooks.py` executes the numbered workflow.

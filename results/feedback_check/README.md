# Figure 8 and Table S13: independent reproduction

These are independently regenerated outputs, not the original feedback-off experiment logs. No new measurements were added. The implementation uses the archived normalised fold arrays in `data/processed/windows/` and fixed LSM spike parameters in `models/reservoir/LSM_spikes/` from commit `76a46fc2`.

Run from the repository root:

```sh
python scripts/reproduce_feedback.py --output results/feedback_check
```

Each 128-point window starts with zero potential and spikes. With feedback disabled, only the recurrent current is removed. After a ten-point warm-up, each neuron's spike activity is averaged over 118 samples. A separate ridge classifier with alpha = 1 is fitted for each fold, seed and feedback condition. Majority voting combines 46 windows, with ties assigned to the lowest class index.

- `window_predictions.csv`: 3,450 paired window predictions. The script checks all feedback-on labels against the archived exports.
- `sweep_predictions.csv`: 75 paired sweep predictions from 15 measured sweeps and five seeds. The class IDs 0–4 correspond to 50, 100, 250, 500 and 1000 mM.
- `paired_runs.csv`: percentages per fold, seed and unit. Gain is on minus off, in percentage points.
- `S13_recurrence-ablation.csv`: fold rows summarise five seeds. Overall rows summarise the three fold means. All SDs use the population convention. Differences are calculated before rounding.

The reproduction yields 66/75 correct sweep predictions with feedback and 63/75 without. These are repeated predictions on the same sweeps. The full report command also copies the summary to the supplementary tables directory.

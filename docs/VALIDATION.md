# Evaluation and provenance

The paper uses 15 glucose sweeps from one PMUT. At each concentration the three loading repeats are kept separate. Each window-based run uses 46 non-overlapping 128-point windows per sweep (5,888 of the 6,000 samples). In the three original rotations there are five fitting, five validation and five test sweeps. Unless noted otherwise, runs use seeds 7, 42, 123, 999 and 2024. Averages across seeds within folds precede the mean and population SD across folds.

## Sources

- **Figures 4–5.** The 17-feature classifiers use three stratified folds with ten training and five test sweeps. Extract only `training_fold_only_imputation` from `results/metrics/individual_runs.json`. For each classifier, pool the three confusion matrices and calculate accuracy and macro-F1 across the 15 held-out sweeps. The random forest correctly labels 14 of 15. The separate matched ten-sweep comparison uses different test assignments (Table S11).
- **CNNs.** Use the five-seed 128-point CNN1D results in `results/supplementary/S05_S06_window_and_matching/test_runs.json` (79.2% window, 78.7% by majority vote). The spiking CNN uses the window results in `results/metrics/individual_runs.json` (78.9%). The earlier two-seed selection, its checkpoints and its score-averaging settings are not the source of the revised conventional CNN result.
- **Figure 6.** Use five majority-vote sweep accuracies in each fold and model from `results/metrics/individual_runs.json`. Error bars are population SDs across those seeds.
- **Figure 7.** Use the 18 assignments in the Table S8 records. Average seeds per assignment before comparing the original three with the other fifteen; direct matching is deterministic. Assignments reuse measurements.
- **Figure 8.** See [feedback reproduction](../results/feedback_check/README.md). The paired comparison uses the same sweeps, seeds, inputs and biases with and without recurrent spike feedback.

## Reservoir implementation

The fixed ESN and LSM use 300 units, spectral radius 0.95 and a ten-sample warm-up. Only the readout is fitted. The stored parameter named `sparsity` is 0.9, but the implementation zeros entries with probability `1 - sparsity`. The 45 exported matrices have 9.88–10.05% zero entries, so approximately 90% of connections are present. The LSM assigns 240 positive and 60 negative labels. These labels multiply weights that already have mixed signs. They do not impose purely excitatory or inhibitory outputs on each neuron. No connectivity was changed for the verification.

## Record versions

The reporting inputs are the archive at [76a46fc2](https://github.com/mz503/Neuromorphic-PMUT-Representations/tree/76a46fc2fa0e128005445959fb011bafbe1aeae5). Some model files are regenerated exports: see the per-run `parameters.json` files. Historical settings, including the legacy imputation and selection rules, are described [separately](VALIDATION_legacy.md). The updated report was checked with Python 3.12.16, NumPy 2.3.5, scikit-learn 1.8.0, threadpoolctl 3.6.0 and Matplotlib 3.10.8. These versions describe the reproduction, not the original training environment.

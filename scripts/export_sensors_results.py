"""Export IEEE Sensors Figs. 4-7 and CNN summary from archived runs, without retraining.

Run: python scripts/export_sensors_results.py (Python 3.8+, standard library).
Output: results/ieee_sensors/*.csv. Scores and population SDs are in percentage
units; Fig. 5 contains counts, with true concentrations in rows. The historical
reporting pipeline and its output files are not used or changed.
"""
import csv
import json
from pathlib import Path
from statistics import mean, pstdev

RESULTS = Path(__file__).resolve().parents[1] / "results"
SUPP = RESULTS / "supplementary"
OUT = RESULTS / "ieee_sensors"
SEEDS = [7, 42, 123, 999, 2024]
CLASSES = [50, 100, 250, 500, 1000]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(name, header, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def scores(rows, field, seeds=SEEDS):
    if len(rows) != len(seeds) or {r["seed"] for r in rows} != set(seeds):
        raise ValueError(f"Missing, unexpected or duplicate runs; expected seeds {seeds}")
    return [100 * r[field] for r in rows]


def stats(values):
    return round(mean(values), 6), round(pstdev(values), 6)


def physical(runs):
    # Macro-F1 from the pooled 15 held-out predictions, not a mean of fold F1s.
    rows = []
    labels = ["SVM_RBF", "SVM_Linear", "Random_Forest", "KNN_k=3", "KNN_k=5", "MLP"]
    for model in labels:
        folds = [r for r in runs if r["model"] == model
                 and r["variant"] == "training_fold_only_imputation"
                 and r["evaluation_unit"] == "sweep"]
        if sorted(r["fold"] for r in folds) != [0, 1, 2]:
            raise ValueError(f"Expected one run per fold for {model}")
        cm = [[sum(r["confusion_matrix"][i][j] for r in folds)
               for j in range(5)] for i in range(5)]
        support = [sum(row) for row in cm]
        if support != [3] * 5:
            raise ValueError(f"Expected three held-out sweeps per concentration for {model}")
        accuracy = sum(cm[i][i] for i in range(5)) / sum(support)
        f1 = mean(2 * cm[i][i] / (support[i] + sum(row[i] for row in cm)) for i in range(5))
        rows.append([model, round(100 * accuracy, 6), round(100 * f1, 6)])
        if model == "Random_Forest":
            matrix = [[label, *row] for label, row in zip(CLASSES, cm)]
    write("Figure_04_data.csv", ["model", "accuracy_pct", "macro_f1_pct"], rows)
    write("Figure_05_data.csv", ["true_mM/predicted_mM", *CLASSES], matrix)


def reservoir(runs):
    rows = []
    for fold in range(3):
        for model in ("ESN", "LSM_membrane", "LSM_spikes"):
            group = [r for r in runs if r["variant"] == "main" and r["model"] == model
                     and r["fold"] == fold and r["evaluation_unit"] == "sweep"
                     and r["aggregation"] == "majority_vote"]
            rows.append([fold, model, *stats(scores(group, "accuracy")), len(group)])
    write("Figure_06_data.csv", ["fold", "model", "accuracy_pct", "sd_seeds_pp", "n_seeds"], rows)


def partitions():
    # Table S8: average seeds within each partition before summarising partitions.
    runs = read(SUPP / "S07_S12_partition_and_readout" / "partition_results.json")
    rows = []
    for model in ("matching", "rf_physical", "cnn1d", "esn", "lsm"):
        seeds = [None] if model == "matching" else SEEDS
        for group, ids in [("original", range(3)), ("additional", range(3, 18))]:
            means = []
            for part in ids:
                matches = [r for r in runs if r["group"] == group and r["model"] == model
                           and r["partition"] == part]
                means.append(mean(scores(matches, "sweep_accuracy", seeds)))
            rows.append([model, group, len(means), *stats(means)])
    write("Figure_07_data.csv", ["model", "group", "n_partitions", "accuracy_pct",
                                "sd_partitions_pp"], rows)


def cnn(runs):
    # The fixed CNN1D paper baseline is the five-seed, 128-point window study.
    tests = read(SUPP / "S05_S06_window_and_matching" / "test_runs.json")
    fixed = [{**r["identity"], **r["test"]} for r in tests
             if r["identity"]["model"] == "cnn1d" and r["identity"]["length"] == 128]
    spiking = [r for r in runs if r["model"] == "spiking_cnn1d"
               and r["evaluation_unit"] == "window" and r["variant"] == "selected"]
    rows = []
    for model, data, unit, field in [
        ("CNN1D", fixed, "window", "window_accuracy"),
        ("CNN1D", fixed, "sweep_majority_vote", "sweep_accuracy_majority"),
        ("SpikingCNN1D", spiking, "window", "accuracy"),
    ]:
        means = [mean(scores([r for r in data if r["fold"] == f], field)) for f in range(3)]
        rows.append([model, unit, *stats(means), len(means), len(SEEDS)])
    write("cnn_summary.csv", ["model", "evaluation", "accuracy_pct", "sd_folds_pp",
                              "n_folds", "seeds_per_fold"], rows)


if __name__ == "__main__":
    records = read(RESULTS / "metrics" / "individual_runs.json")
    physical(records)
    reservoir(records)
    partitions()
    cnn(records)

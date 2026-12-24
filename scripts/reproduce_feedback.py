"""Independent reproduction, not the original run archive, for Table S13 / Fig. 8.

Run from the repository root: python scripts/reproduce_feedback.py --output results/feedback_check
Requires NumPy and scikit-learn. Input: released fold arrays and saved LSM spike
parameters. The optional --repo accepts an extracted checkout or GitHub source ZIP.
This uses frozen reservoir weights unchanged and fits only the two ridge readouts.
Reference snapshot: mz503/Neuromorphic-PMUT-Representations @ 76a46fc2fa0e128005445959fb011bafbe1aeae5
"""
import argparse
import csv
import io
from pathlib import Path
import zipfile

import numpy as np
from sklearn.linear_model import RidgeClassifier
from threadpoolctl import threadpool_limits

SEEDS = (7, 42, 123, 999, 2024)


def arrays(repo, path):
    if repo.is_dir():
        source = repo / path
    else:
        with zipfile.ZipFile(repo) as archive:
            name, = [p for p in archive.namelist() if p == path or p.endswith('/' + path)]
            source = io.BytesIO(archive.read(name))
    with np.load(source, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def features(x, model, feedback):
    # Each row of this batch has a separate state, zeroed at each window start.
    v = np.zeros((len(x), model['W_in'].shape[0]))
    spikes = np.zeros_like(v)
    total = np.zeros_like(v)
    for t in range(x.shape[1]):
        current = x[:, t, :] @ model['W_in'].T
        if feedback:
            current += spikes @ model['W_res'].T
        current += model['bias']
        before_reset = 0.9 * v + current
        spikes = (before_reset >= 1.0).astype(np.float64)
        v = np.maximum(before_reset - spikes, -1.0)
        if t >= 10:
            total += spikes
    return total / (x.shape[1] - 10)


def fit_predict(data, model, feedback):
    train = features(data['x_train'], model, feedback)
    test = features(data['x_test'], model, feedback)
    classifier = RidgeClassifier(alpha=1.0).fit(train, data['y_train'])
    return classifier.predict(test)


def write_csv(folder, filename, rows):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / filename).open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def reproduce(repo, output):
    windows, sweeps, runs, table = [], [], [], []
    for fold in range(3):
        data = arrays(repo, f'data/processed/windows/fold{fold}.npz')
        group = data['test_groups']
        truth = data['y_test']
        if data['x_train'].shape != (230, 128, 4) or data['x_test'].shape != (230, 128, 4):
            raise ValueError('Expected five 46-window training and test sweeps.')
        groups = [set(data[key + '_groups']) for key in ('train', 'val', 'test')]
        if len(set.union(*groups)) != 15 or any(len(g) != 5 for g in groups):
            raise ValueError('Expected 15 disjoint sweeps in each rotation.')
        for seed in SEEDS:
            model = arrays(repo, f'models/reservoir/LSM_spikes/fold{fold}_seed{seed}/fitted_parameters.npz')
            for a, b in [('test_targets', 'y_test'), ('test_groups', 'test_groups'),
                         ('normalization_mean', 'normalization_mean'), ('normalization_std', 'normalization_std')]:
                np.testing.assert_array_equal(model[a], data[b])
            on = fit_predict(data, model, True)
            np.testing.assert_array_equal(on, model['test_predictions'])
            off = fit_predict(data, model, False)
            status = dict(fold=fold, seed=seed)
            correct = []
            for key in np.unique(group):
                idx = np.flatnonzero(group == key)
                if len(idx) != 46 or len(np.unique(truth[idx])) != 1:
                    raise ValueError('Expected 46 windows and one label per test sweep.')
                for j, i in enumerate(idx):
                    windows.append(dict(**status, sweep=key, window=j, target=truth[i],
                                        on=on[i], off=off[i]))
                # np.argmax chooses the smallest class index in a tie.
                votes = np.array([np.argmax(np.bincount(p[idx])) for p in (on, off)])
                target = truth[idx[0]]
                correct.append(votes == target)
                sweeps.append(dict(**status, sweep=key, target=target, on=votes[0], off=votes[1]))
            for unit, values in [('Window', np.column_stack((on == truth, off == truth))),
                                 ('Sweep', np.array(correct))]:
                a, b = 100 * np.mean(values, axis=0)
                runs.append(dict(unit=unit, **status, on_pct=a, off_pct=b, gain_pp=a-b))
        print('Verified stored feedback-on predictions for fold', fold, flush=True)
    for unit in ('Window', 'Sweep'):
        values = np.array([[r['on_pct'], r['off_pct'], r['gain_pp']]
                           for r in runs if r['unit'] == unit]).reshape(3, len(SEEDS), 3)
        for group_name, sub in list(enumerate(values)) + [('All', values.mean(axis=1))]:
            row = dict(unit=unit, fold=group_name)
            for name, col in zip(('on_pct', 'off_pct', 'gain_pp'), sub.T):
                row[name] = f'{col.mean():.2f}'
                row[name + '_sd'] = f'{col.std(ddof=0):.2f}'
            print(*row.values())
            table.append(row)
    if output:
        for name, rows in [('window_predictions', windows), ('sweep_predictions', sweeps),
                           ('paired_runs', runs), ('S13_recurrence-ablation', table)]:
            write_csv(output, name + '.csv', rows)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--repo', type=Path, default=Path('.'))
    cli.add_argument('--output', type=Path, help='Optional destination for derived CSVs.')
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        reproduce(args.repo, args.output)

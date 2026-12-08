"""Check file hashes, retained predictions and summary claims using the standard library."""
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import zipfile
from unpack_evidence import validate_archives

ROOT = Path(__file__).resolve().parent
KEY = ['topology', 'fold', 'seed', 'precision', 'mode', 'readout', 'split']


def readcsv(path):
    with path.open(newline='') as fp:
        return list(csv.DictReader(fp))


def close(a, b, label):
    if not math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-10):
        raise AssertionError(f'{label}: {a} != {b}')


def main():
    manifest = json.loads((ROOT / 'MANIFEST_SHA256.json').read_text())
    for name, digest in manifest['files'].items():
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        if actual != digest:
            raise AssertionError(f'File checksum mismatch: {name}')
    archives = validate_archives()
    metrics = readcsv(ROOT / 'results/metrics.csv')
    test = {tuple(row[k] for k in KEY): row for row in metrics if row['split'] == 'test'}
    if len(metrics) != 1200 or len(test) != 600:
        raise AssertionError('Unexpected experiment-condition counts')
    aggregate = {}
    count = 0
    with (ROOT / 'results/predictions.csv').open(newline='') as fp:
        for row in csv.DictReader(fp):
            key = tuple(row[k] for k in KEY)
            item = aggregate.setdefault(key, {'n': 0, 'correct': 0, 'sweeps': {}, 'windows': set()})
            window = int(row['window'])
            if window in item['windows']:
                raise AssertionError('Duplicate prediction within an experiment condition')
            item['windows'].add(window)
            truth, prediction = int(row['truth']), int(row['prediction'])
            item['n'] += 1
            item['correct'] += truth == prediction
            sweep = item['sweeps'].setdefault(row['group'], {'truth': truth, 'votes': [0] * 5})
            if sweep['truth'] != truth:
                raise AssertionError('Mixed labels within one physical sweep')
            sweep['votes'][prediction] += 1
            count += 1
    if set(aggregate) != set(test):
        raise AssertionError('Prediction conditions do not match metric conditions')
    for key, item in aggregate.items():
        if item['n'] != 230 or len(item['sweeps']) != 5:
            raise AssertionError('Wrong test denominator')
        sweep_correct = 0
        for sweep in item['sweeps'].values():
            if sum(sweep['votes']) != 46:
                raise AssertionError('Wrong window count per sweep')
            # list.index resolves tied votes to the smallest class label.
            pred = sweep['votes'].index(max(sweep['votes']))
            sweep_correct += pred == sweep['truth']
        close(item['correct'] / 230, test[key]['window_accuracy'], 'window accuracy')
        close(sweep_correct / 5, test[key]['sweep_accuracy'], 'sweep accuracy')
    summary = json.loads((ROOT / 'deliverables/results_summary.json').read_text())
    for result in summary['precision']:
        selected = [row for row in test.values() if row['topology'] == 'sparse'
                    and row['mode'] == 'spikes' and row['readout'] == 'retrained'
                    and row['precision'] == result['precision']]
        if len(selected) != 15:
            raise AssertionError('Precision summary does not have three folds and five seeds')
        for metric, field, sd in [('window_accuracy', 'window_accuracy_percent', 'window_seed_sd_pp'),
                                  ('sweep_accuracy', 'sweep_accuracy_percent', 'sweep_seed_sd_pp')]:
            close(100 * statistics.mean(float(r[metric]) for r in selected), result[field], field)
            seeds = collections.defaultdict(list)
            for row in selected:
                seeds[row['seed']].append(float(row[metric]))
            close(100 * statistics.stdev(statistics.mean(v) for v in seeds.values()), result[sd], sd)
    with zipfile.ZipFile(ROOT / 'evidence/verification_evidence.zip') as archive:
        verification = [json.loads(archive.read(f'results/verification/summary_b{b}.json')) for b in [6, 8, 12, 16]]
        expected = {'arithmetic_cases': sum(x['math']['cases'] for x in verification),
                    'neuron_transactions': sum(x['neuron']['transactions'] for x in verification),
                    'reservoir_windows': sum(x['reservoir']['windows'] for x in verification),
                    'reservoir_state_spike_pairs': sum(x['reservoir']['state_and_spike_pairs'] for x in verification),
                    'mismatches': sum(x['reservoir']['mismatches'] for x in verification)}
        for key, value in expected.items():
            close(value, summary['verification'][key], key)
        storage = json.loads(archive.read('results/verification/storage_comparison.json'))
        for row in storage:
            close(row['cycles_per_spectral_step'], summary['cycles_per_step'][row['storage']], 'schedule cycles')
    with zipfile.ZipFile(ROOT / 'evidence/synthesis_evidence.zip') as archive:
        for row in summary['hardware']:
            evidence = json.loads(archive.read(f'results/synthesis/{row["run"]}/results.json'))
            if len(evidence) != 3:
                raise AssertionError('Missing routing seeds')
            utilization = evidence[0]['report']['utilization']
            for field, primitive in [('logic_cells', 'TRELLIS_COMB'), ('flip_flops', 'TRELLIS_FF'),
                                     ('block_ram_18k', 'DP16KD'), ('multipliers', 'MULT18X18D')]:
                close(utilization[primitive]['used'], row[field], field)
            frequencies = [next(iter(x['report']['fmax'].values()))['achieved'] for x in evidence]
            close(min(frequencies), row['minimum_fmax_mhz'], 'minimum routed frequency')
            close(max(frequencies), row['maximum_fmax_mhz'], 'maximum routed frequency')
    print(json.dumps({'status': 'PASS', 'hashed_files': len(manifest['files']),
                      'evidence_archives': len(archives), 'archive_members': sum(x['members'] for x in archives),
                      'metric_rows': len(metrics), 'test_conditions': len(test),
                      'predictions_reaggregated': count, 'routing_configurations': len(summary['hardware']),
                      'scope': 'Package integrity and retained-evidence consistency; not a new FPGA synthesis run.'}, indent=2))


if __name__ == '__main__':
    main()

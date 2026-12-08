"""Recompute fold-0/seed-42 test predictions from input arrays and saved readouts."""
import io
import json
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from model import simulate

ROOT = Path(__file__).resolve().parent


def main():
    with np.load(ROOT / 'inputs/fold0.npz', allow_pickle=False) as data:
        x = data['x_test'].astype(np.float64)
    with np.load(ROOT / 'inputs/sparse_seed42.npz', allow_pickle=False) as weights:
        params = tuple(weights[k] for k in ['W_in', 'W_res', 'bias'])
    retained = pd.read_csv(ROOT / 'results/predictions.csv', dtype={'precision': str})
    retained = retained.query("topology == 'sparse' and fold == 0 and seed == 42 and mode == 'spikes' and readout == 'retrained'")
    outcomes = []
    with zipfile.ZipFile(ROOT / 'evidence/readout_models.zip') as models:
        for precision, bits in [('float_matched', None), ('6', 6), ('8', 8), ('12', 12), ('16', 16)]:
            features = simulate(x, params, bits=bits)['spikes']
            name = f'results/models/f0_s42_{precision}_spikes.npz'
            with np.load(io.BytesIO(models.read(name)), allow_pickle=False) as readout:
                scores = features @ readout['coef'].T + readout['intercept']
                predicted = readout['classes'][scores.argmax(axis=1)]
            reference = retained[retained.precision == precision].sort_values('window')
            assert len(reference) == len(predicted) == 230
            mismatches = int(np.count_nonzero(predicted != reference.prediction.to_numpy()))
            if mismatches:
                raise AssertionError(f'{precision}: {mismatches} prediction mismatches')
            outcomes.append({'precision': precision, 'windows': len(predicted), 'mismatches': mismatches})
    print(json.dumps({'status': 'PASS', 'scope': 'fold 0, seed 42, sparse topology, spike readout',
                      'total_predictions': sum(x['windows'] for x in outcomes), 'conditions': outcomes}, indent=2))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()

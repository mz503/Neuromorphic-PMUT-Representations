"""Recheck archived predictions and prototype compilation against the pinned source."""
import argparse
import json
import subprocess
from pathlib import Path
import pandas as pd
from verify import compiler

ROOT = Path(__file__).resolve().parent
COMMIT = 'a841467f52dcc0dc5843418aaf5268d8afc3716e'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=source, text=True).strip()
    assert commit == COMMIT, f'Expected source snapshot {COMMIT}, received {commit}'
    output = ROOT / 'results/audit'
    output.mkdir(parents=True, exist_ok=True)
    original = pd.read_csv(source / 'results/predictions/identified_predictions.csv')
    for key in ['fold', 'seed']:
        original[key] = pd.to_numeric(original[key], errors='coerce')
    new = pd.read_csv(ROOT / 'results/predictions.csv')
    new = new.query("topology == 'legacy_dense' and precision == 'float_original' and readout == 'retrained' and split == 'test'")
    rows = []
    for (mode, fold, seed), q in new.groupby(['mode', 'fold', 'seed']):
        q = q.sort_values('window').copy()
        q['within_sweep'] = q.groupby('group').cumcount()
        old = original.loc[(original.model == 'LSM_' + mode) & (original.variant == 'main') &
                           (original.fold == fold) & (original.seed == seed) &
                           (original.precision == 'float') & (original.evaluation_unit == 'window')].copy()
        old['within_sweep'] = old.window_id.str.extract(r'_w(\d+)$', expand=False).astype(int)
        joined = q.merge(old, left_on=['group', 'within_sweep'], right_on=['sweep_key', 'within_sweep'],
                         validate='one_to_one', suffixes=('_new', '_old'))
        assert len(joined) == len(q) == len(old) == 230
        assert (joined.truth == joined.target).all()
        mismatches = int((joined.prediction_new != joined.prediction_old).sum())
        rows.append({'mode': mode, 'fold': int(fold), 'seed': int(seed),
                     'windows': len(joined), 'prediction_mismatches': mismatches})
    assert len(rows) == 30 and sum(r['windows'] for r in rows) == 6900
    (output / 'baseline_reproduction.json').write_text(json.dumps(rows, indent=2))
    assert sum(r['prediction_mismatches'] for r in rows) == 0
    iv, _ = compiler()
    result = subprocess.run(iv + ['-g2012', '-s', 'lif_neuron_fxp', '-o', str(output / 'original.vvp'),
                                 str(source / 'hardware/hdl/lif_neuron_fxp.v')],
                            capture_output=True, text=True)
    (output / 'original_compile.log').write_text(result.stdout + result.stderr)
    assert result.returncode != 0, 'Pinned prototype unexpectedly compiled; inspect compiler and snapshot.'
    print('PASS: 6,900 archived predictions matched; original prototype compile failure reproduced.')


if __name__ == '__main__':
    main()

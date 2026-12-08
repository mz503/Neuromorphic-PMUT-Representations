"""Plot measured 300–600 kHz amplitude/phase; three recorded sweeps per load."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
COLOURS = ['#3264A8', '#B66C38', '#3B8D5B', '#B84B56', '#8054A3']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT.parent / 'data/processed/high_glucose_90000_samples.csv')
    args = parser.parse_args()
    data = pd.read_csv(args.data)
    figures = ROOT / 'figures'
    tables = ROOT / 'deliverables'
    figures.mkdir(exist_ok=True)
    tables.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.labelsize': 16,
                         'axes.labelweight': 'bold', 'xtick.labelsize': 14,
                         'ytick.labelsize': 14, 'axes.linewidth': 1.6,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none',
                         'figure.facecolor': 'white', 'savefig.facecolor': 'white'})
    fig, left = plt.subplots(figsize=(6, 4.6))
    fig.subplots_adjust(left=.19, right=.81, bottom=.20, top=.94)
    right = left.twinx()
    records = []
    for load, colour in zip([50, 100, 250, 500, 1000], COLOURS):
        selected = data[data.label == f'Glucose {load} mM']
        groups = [g.sort_values('sample_index_zero_based') for _, g in selected.groupby('sweep_id')]
        if len(groups) != 3 or any(len(g) != 6000 for g in groups):
            raise ValueError(f'{load} mM: expected three complete 6000-point sweeps')
        frequency = groups[0].frequency_hz.to_numpy()
        if any(not np.allclose(g.frequency_hz, frequency, rtol=1e-10, atol=1e-5) for g in groups[1:]):
            raise ValueError('Measured frequency grids differ; no implicit interpolation is performed')
        mask = (frequency >= 300000) & (frequency <= 600000)
        amplitude = np.mean([g.amplitude.to_numpy() for g in groups], axis=0)[mask] * 1000
        phase = np.mean([g.phase.to_numpy() for g in groups], axis=0)[mask]
        x = frequency[mask] / 1000
        left.plot(x, amplitude, '-', color=colour, lw=2.8)
        right.plot(x, phase, ':', color=colour, lw=2.8)
        records.extend({'loading_mM': load, 'frequency_kHz': float(f),
                        'mean_amplitude_mV': float(a), 'mean_phase_deg': float(p),
                        'physical_repeats': 3} for f, a, p in zip(x, amplitude, phase))
    left.set(xlim=(300, 600), xlabel='Frequency (kHz)', ylabel='Amplitude (mV)')
    right.set_ylabel('Phase (°)')
    for ax in [left, right]:
        ax.spines['top'].set_visible(False)
        ax.tick_params(width=1.6, length=5, direction='out')
        for text in ax.get_xticklabels() + ax.get_yticklabels():
            text.set_fontweight('bold')
    left.grid(axis='y', color='#CDD2D8', alpha=.52, lw=.65)
    for extension in ['pdf', 'png', 'svg']:
        fig.savefig(figures / f'PMUT_Amplitude_Phase_300_600kHz.{extension}', dpi=600)
    plt.close(fig)
    handles = [Line2D([], [], color=c, lw=2.8, label=f'{v} mM')
               for c, v in zip(COLOURS, [50, 100, 250, 500, 1000])]
    handles += [Line2D([], [], color='#151515', lw=2.8, ls='-', label='Amplitude'),
                Line2D([], [], color='#151515', lw=2.8, ls=':', label='Phase')]
    legend = plt.figure(figsize=(6, 1.05))
    legend.legend(handles=handles, loc='center', ncol=4, fontsize=12, frameon=False)
    for extension in ['pdf', 'png', 'svg']:
        legend.savefig(figures / f'PMUT_Amplitude_Phase_legend.{extension}', dpi=600)
    plt.close(legend)
    pd.DataFrame(records).to_csv(tables / 'spectra_300_600kHz.csv', index=False)
    provenance = {'source': 'data/processed/high_glucose_90000_samples.csv',
                  'source_sha256': hashlib.sha256(args.data.read_bytes()).hexdigest(),
                  'frequency_range_kHz': [300, 600], 'physical_sweeps_per_load': 3,
                  'loads_mM': [50, 100, 250, 500, 1000],
                  'aggregation': 'Arithmetic mean at matching acquired frequencies; phase in degrees as audited in data/metadata/phase_units_audit.csv.',
                  'smoothing': 'none', 'interpolation': 'none',
                  'scope': 'Display subset only; the classifier uses full acquired sweep windows.'}
    (tables / 'spectra_provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(f'PASS: plotted {len(records)} mean frequency/load points from 15 measured sweeps.')


if __name__ == '__main__':
    main()

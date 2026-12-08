# Verified fixed-point spiking reservoir for PMUT spectra

This study provides a 300-neuron recurrent RTL engine and a controlled numerical
precision/storage evaluation using experimentally acquired PMUT electrical spectra.
It extends the original sensing benchmark in the parent repository. The separate
GC–seRNN project is outside this directory.

**Evidence:** numerical classification, RTL simulation, synthesis and place-and-route
estimates. No FPGA board was programmed or measured, and no power result is reported.
The PMUT supplies recorded measurements; the recurrence executes in the digital model
and RTL. Standardisation, state averaging, Ridge classification and sweep voting run
on the host.

## Results at a glance

| Quantity | Completed result |
|---|---|
| Workload | 15 physical sweeps; five glucose loads; 690 nonoverlapping 128-sample windows |
| Evaluation | Three whole-sweep folds × five paired reservoir seeds |
| Arithmetic | Matched floating point and 6/8/12/16-bit Q3.F, with F = B − 4 |
| Primary 12-bit accuracy | 81.65% per window; 85.33% after sweep voting |
| Matched floating-point accuracy | 81.88% per window; 86.67% after sweep voting |
| Main RTL verification | 109,794 arithmetic cases; 16,000 neuron transactions; 1,536,000 state/spike pairs; zero mismatches |
| Same-network dense/CSR memory | 62 / 14 block RAMs on ECP5-45F |
| Same-network dense/CSR schedule | 183,901 / 21,987 cycles per spectral sample |
| Calculated CSR core latency | 56.29 ms per 128-sample window at 50 MHz, with no output stalls |

Accuracy comes from the numerical model over the full test set. RTL equivalence
covers the declared replay subset. Core latency excludes acquisition, transfers and
host processing. Error bars across seeds describe initialisation variation, not
uncertainty across independent devices. See [the numerical specification](NUMERICAL_SPECIFICATION.md).

Two comparisons must be kept separate: **legacy versus sparse topology** compares
approximately 90% versus 10% nonzero recurrent connections, while **dense versus CSR
storage** stores the same sparse network in two memory layouts. Their results are
not interchangeable. The [source audit](SOURCE_AUDIT.md) explains the original
connectivity-mask and single-neuron-prototype issues.

## Files

| Location | Purpose |
|---|---|
| `rtl/lif_math.v`, `rtl/reservoir_core.v` | Signed LIF arithmetic/sequential neuron and complete recurrent engine |
| `model.py` | Vectorised model and independent scalar integer oracle |
| `inputs/` | Three prepared folds, ten reservoir-weight exports and source manifest |
| `experiments.py`, `protocol.json` | Paired precision/topology/readout evaluation |
| `verify.py`, `compare_storage.py` | Arithmetic, handshake, reset, replay, backpressure and schedule verification |
| `synthesis.py` | ECP5 synthesis and three-seed place-and-route runs |
| `results/` | All 1,200 metric rows, 138,000 test predictions, summary and source audit |
| `deliverables/` | Compact precision, readout, topology and hardware tables |
| `figures/` | Five vector panels, separate legends and technical architecture preview |
| `evidence/` | Four ZIPs retaining full verification, routing, readout-model and figure evidence |
| `unpack_evidence.py` | Validates and restores evidence directories |
| `check_release.py` | Checks hashes and recomputes reported accuracies from retained predictions |
| `smoke_test.py` | Replays saved test inputs through the numerical model and readout |
| `BOARD_VALIDATION.md` | Proposed physical-board work; not completed evidence |

The ZIPs keep this repository update below GitHub's 100-file browser-upload limit.
They contain ordinary source/data files, not opaque executables. Their contents are
available after one extraction command. Compiled simulators, regenerable feature
caches, large synthesis netlists, private review notes and draft manuscripts are omitted.

## Environment and quick checks

Use a separate Python **3.12** virtual environment. The original parent benchmark
has a different recorded environment. From `hdl_study/`:

```bash
python -m venv .venv
# Activate .venv using the command appropriate for your operating system.
python -m pip install -r requirements.txt
python check_release.py
python smoke_test.py
python unpack_evidence.py
```

The release check uses only Python's standard library. The smoke test uses the
scientific dependencies and reads the saved readouts directly from their archive.
`unpack_evidence.py` validates archive checksums and refuses to overwrite changed
local outputs. Use `--overwrite` only when deliberately restoring archived results.

Install Icarus Verilog 12.0 so that `iverilog` and `vvp` are on PATH. Then:

```bash
python verify.py --bits 12 --quick
```

Quick or arithmetic-only runs write under `results/quick_check/`, keeping the full
coverage summaries intact. `--output-dir PATH` selects another location. An extracted
Icarus installation is supported by `--iverilog-root PATH` (containing `bin/` and
`lib/`); `IVERILOG_ROOT` provides the same setting for the other verification scripts.

## Reproduce the full study

The numerical experiment evaluates both topologies, both readout features, matched
and original floating-point conditions, and all four widths. Reduced-precision
readouts are evaluated both after retraining and with the matched floating readout
frozen. This is the long-running classification command:

```bash
python experiments.py
python verify.py
python compare_storage.py
```

For synthesis and routing, install `requirements-hardware.txt`. The commands use
the seed-42 network, an ECP5 CABGA381 speed-grade-6 target and an internal 50 MHz
constraint with automatic pin assignment:

```bash
python -m pip install -r requirements-hardware.txt
python synthesis.py --bits 6 8 12 16 --pnr-seeds 1 2 3
python synthesis.py --bits 12 --device 45k --pnr-seeds 1 2 3
python synthesis.py --bits 12 --device 45k --dense --pnr-seeds 1 2 3
python report_results.py
```

Alternatively, after `unpack_evidence.py`, `report_results.py` regenerates tables
and overview figures directly from the retained runs without retraining or routing.
The optional `python synthesis.py --bits 12 --dense` reproduces the unsuccessful
ECP5-25F attempt: this mapping needs 62 RAM blocks and the device supplies 56.
The retained log documents that expected placement failure.

To rebuild the compact publication panels in the requested paper style:

```bash
python -m pip install -r requirements-figures.txt
python publication_figures/source/build_figures.py
```

The full figure source contains the actual captured RTL trace and its provenance.
An optional A4 layout template includes author placeholders and is not a finished
submission page. Panel labels retain the original figure request and can be
renumbered for the target manuscript.

The measured 300–600 kHz dual-axis plot is also supplied in `figures/`,
with amplitude as solid lines and phase as dotted lines. It averages the three
recorded sweeps at each load without smoothing or interpolation. Its plotted
values and source hash are in `deliverables/spectra_300_600kHz.csv` and
`spectra_provenance.json`. Rebuild it from the parent repository's existing data:

```bash
python plot_spectra.py
```

## Input provenance and original-model audit

The study imported the original repository at commit
`a841467f52dcc0dc5843418aaf5268d8afc3716e`. The release was compared with repository
commit `d05a5e2ea29aa0e900fdd09dd0a36f73f667c0f4` on 8 December 2026; only its root
README had changed since the study snapshot. The prepared inputs allow offline
reproduction without reimporting that snapshot.

`inputs/source_manifest.json` contains import hashes and topology statistics.
For a fresh copy of the original snapshot, optionally run:

```bash
git clone https://github.com/mz503/Neuromorphic-PMUT-Representations.git reference_repo
git -C reference_repo checkout a841467f52dcc0dc5843418aaf5268d8afc3716e
python audit_source.py --source reference_repo
```

The audit checks 6,900 archived predictions and reproduces the original prototype's
compile failure. `prepare.py --source reference_repo` optionally recreates inputs.
The original model/prototype files are preserved in the parent repository; this
study does not silently substitute its results for the archived ones.

Citation and data/code reuse follow the parent repository and the originating PMUT
study. Cite the specific commit used. This update assigns no new licence and invents
no publication identifier, author list or physical-hardware result.

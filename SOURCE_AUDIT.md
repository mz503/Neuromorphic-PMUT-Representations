# Source audit and implications for the companion manuscript

Source commit: `a841467f52dcc0dc5843418aaf5268d8afc3716e`.

## Material findings

| Finding | Evidence | Treatment in this study |
|---|---|---|
| The stated 90% sparsity is inverted. | In `src/pmut_models/reservoir.py`, `mask = rng.rand(...) < (1.0 - sparsity)` is set to zero. At sparsity 0.9 this removes about 10%. Archived seed densities range from 0.899522 to 0.901233. | Preserve the legacy dense topology and all archived results. Evaluate the corrected approximately 10%-dense topology separately. |
| The claimed excitatory/inhibitory constraint is not enforced. | Signed Gaussian weights are multiplied by per-neuron signs without first making magnitudes nonnegative. All 300 columns contain positive and negative nonzeros. | Describe a mixed-sign recurrent network. Do not claim Dale's law or a functional 80:20 E/I split. |
| The original RTL does not compile. | Icarus 12.0 rejects malformed replication expressions in reset assignments. See `results/audit/original_compile.log`. | Provide separately verified replacement RTL. |
| Original sequential expressions inspect old state. | Nonblocking membrane updates are followed by tests and output assignments reading the old membrane. Multiple assignments can override each other. | Calculate one widened next state, then threshold, reset and register it. |
| Signed shift and overflow handling are unsafe in the prototype. | The multiplication temporary is unsigned; comparisons after assignment to a bounded-width membrane cannot detect already-wrapped overflow. | Explicit signed shifts and wide intermediates, with saturation before narrowing. |
| Original request data are not latched. | The prototype reads `i_current` in COMPUTE after an earlier request. | Latch accepted request values and verify changes while busy. |
| Earlier precision results combine model changes. | Floating and quantised membrane lower bounds differ; the readout is retrained and remains floating point. | Match clipping limits; report readout adaptation and implementation boundaries explicitly. |

The numerical reference reconstruction reproduces all 6,900 archived test predictions from the original membrane and spike readouts, with zero mismatches (`results/audit/baseline_reproduction.json`). The audit therefore does not imply that those archived classification counts are fabricated or incorrect. It changes how the underlying implementation should be described.

## Suggested companion-paper corrections

- Describe the archived model as a 300-neuron mixed-sign recurrent network with approximately 90% nonzero recurrent connections, if retaining its existing results.
- Remove the unsupported Dale-law and functional 80:20 E/I descriptions. A biological sign-constrained variant would be a separate model requiring new evaluation.
- Do not replace the archived topology silently with the sparse variant while retaining the original metrics.
- Move the detailed HDL and precision implementation study into the separate conference manuscript and identify the shared measurements and source provenance.
- Keep window-level and sweep-level metrics separate. Do not relabel numerical-model accuracy as a physical FPGA measurement.

## Final new model

The new sparse generator retains the archived input/bias generation and seed sequence, retains the signed Gaussian construction, changes only the connectivity mask to the intended approximately 10% density, and rescales to spectral radius 0.95. It makes no excitatory/inhibitory constraint claim. Both models are evaluated with paired splits, seeds, readouts and arithmetic settings in `results/metrics.csv`.

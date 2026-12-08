# Numerical and hardware specification

## Measurements and evaluation units

The workload contains three sweeps at each of 50, 100, 250, 500 and 1000 mM glucose,
recorded from one PMUT: 15 physical acquisitions. Each 6,000-point sweep spans the
acquired 100 kHz–2.5 MHz range. Amplitude, phase, X and Y are the four input channels;
frequency is the ordering/provenance coordinate. These are related descriptions of
one electrical response, not four independent sensors.

Each sweep yields 46 nonoverlapping windows of 128 samples; 112 trailing samples
are omitted. There are 690 windows in total. Within each fold, five complete sweeps
are used for fitting, five for validation and five for testing, giving 230 windows
per partition. Three rotations make each sweep a test sweep once per reservoir
seed. Seeds are 7, 42, 123, 999 and 2024. No parent sweep crosses partitions within
a fold. Windows and seed repeats do not increase the number of physical acquisitions.

Standardisation uses fitting-window statistics only. The supplied arrays preserve
the original preprocessing. The recurrence runs along frequency-sample index within
each window; this does not establish physical temporal memory in the PMUT.

## Fixed-point state update

For total width $B\in\{6,8,12,16\}$, let $F=B-4$ and $S=2^F$. The signed Q3.F
format reserves one sign bit and three integer-magnitude bits. Exported inputs,
weights and biases use nearest-even rounding followed by clipping to $[-8S,7S]$.
The encoded leak coefficient is $\beta_q=\operatorname{round}_{\mathrm{even}}(0.9S)$.

For neuron $j$ and spectral step $k$, using previous-step binary spikes:

$$A_j[k]=\sum_{c=0}^{3}W^{\rm in}_{q,jc}x_{q,c}[k]
 +S\left(b_{q,j}+\sum_{i=0}^{299}W^{\rm rec}_{q,ji}s_i[k-1]\right).$$

$$I_{q,j}[k]=\operatorname{clip}\left(\left\lfloor A_j[k]/S\right\rfloor,-8S,7S\right).$$

$$u_{q,j}[k]=\operatorname{clip}\left(
 \left\lfloor\beta_q v_{q,j}[k-1]/S\right\rfloor+I_{q,j}[k],-S,7S\right).$$

$$s_j[k]=\mathbf{1}\{u_{q,j}[k]\geq S\},\qquad
 v_{q,j}[k]=u_{q,j}[k]-S s_j[k].$$

Runtime signed rescaling rounds toward negative infinity. There is at most one spike
and one threshold subtraction per spectral step. All neurons use the same previous
spike bank; a separate next bank avoids within-step sequential-neuron feedback.
Each window starts with zero state. The shared signed accumulator has $2B+6$ bits;
the conservative configured-network magnitude bound is $2664S^2$, below its limit
at every tested width. This bound applies to the stated 300-neuron/four-input design.

The matched floating-point condition uses the same real-valued input/current
limits $[-8,7]$ and pre-reset membrane limits $[-1,7]$. The original floating-point
condition is retained separately for the archived-model audit.

## Features and host readout

The first ten samples are discarded as warmup. The remaining 118 post-reset membrane
states or binary spikes are averaged per neuron. A host floating-point Ridge
classifier with regularisation 1 is fitted to those 300-dimensional features.
The primary representation is mean spike activity. Each precision normally has
its own retrained readout; an additional condition freezes the matched floating-point
readout for the same fold, seed and feature type. Preprocessing and readout are
outside RTL. Sweep prediction is the majority of 46 window labels; ties select the
smallest class label.

Accuracy tables average the same three folds and five seeds. Figure error bars
are sample standard deviations (ddof=1) across five seed-level means, each averaging
three folds. They do not establish device-to-device generalisation or statistical
equivalence between precisions.

## Connectivity, memory and schedule

The archived generator retains approximately 90% of recurrent weights. The sparse
variant instead retains approximately 10%; both use the same paired seeds and
spectral-radius target 0.95. Neither enforces Dale's law. The source audit documents
the old masking and nominal E/I labelling.

The hardware storage comparison uses exactly the same sparse seed-42 network
($N=300$, $E=9043$ stored connections) in dense and compressed-sparse-row layouts.
CSR words contain a B-bit signed weight and a 9-bit source index. Row pointers
store start and exclusive-end addresses. Structural zeros are skipped; weights
that become zero through quantisation retain their slots.

$$M_{\rm CSR}=(5N+E)B+9E+2N\lceil\log_2(E+1)\rceil.$$

At 12 bits this is 216,303 logical parameter bits, versus 1,108,200 for the dense
layout including row bounds. These counts exclude state/control storage. Mapped
RAM counts also reflect device packing and cannot be obtained by simple division
by the nominal block capacity.

With nonempty rows and no output stalls, the implemented schedule takes
$13N+2E+1$ cycles per spectral sample. This is 21,987 cycles for CSR and 183,901 for
the dense representation. At an assumed 50 MHz, 128 samples take 56.28672 and
470.78656 ms respectively. Output backpressure extends execution. Acquisition,
data transfers and host work are excluded.

## Verification and implementation boundary

| Width | Arithmetic cases | Neuron transactions | Replay windows | State/spike pairs |
|---|---:|---:|---:|---:|
| 6 | 4,096 | 4,000 | 5 | 192,000 |
| 8 | 65,536 | 4,000 | 5 | 192,000 |
| 12 | 20,081 | 4,000 | 15 | 576,000 |
| 16 | 20,081 | 4,000 | 15 | 576,000 |
| Total | 109,794 | 16,000 | 40 | 1,536,000 |

Every retained comparison has zero mismatches. The reference is an independent
scalar Python integer implementation. The 12/16-bit replays cover one window per
class per fold, while the 6/8-bit replays use fold 0. The selected within-sweep
window is zero-based index 23. These are 40 window/precision combinations, not
40 newly acquired sweeps. Handshake tests include changed inputs while busy,
resets and stable outputs under deterministic backpressure.

An additional dense/CSR test checks 9,600 pairs per layout, exact cycle counts and
aborted-transaction reset. A displayed 38,400-pair RTL capture repeats an existing
window; it is not counted again in the main coverage total.

Synthesis uses ECP5 CABGA381 speed-grade-6 targets with automatic pin assignment.
Successful 25F CSR widths and the matched 45F dense/CSR configurations each have
three routing seeds and meet the internal 50 MHz target. The 12-bit dense mapping
does not fit the 25F's 56 RAM blocks; it requires 62. See the retained failure log.
Routed clocks are tool estimates. No board bitstream, external-interface timing
measurement, measured energy or physical FPGA result is supplied.

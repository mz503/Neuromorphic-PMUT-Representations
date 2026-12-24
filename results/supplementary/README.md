# Supplementary material

The [table files](tables/) correspond to the three sections of the revised supplement.

| Section | Tables | Evidence |
| --- | --- | --- |
| S1. Input channels and model settings | S1–S5 | [Channel comparison](S01_channel_ablation/), [CNN search](S02_S04_cnn_search/), [window lengths](S05_S06_window_and_matching/) |
| S2. Validation and sweep classification | S6–S12 | [Direct matching](S05_S06_window_and_matching/), [partitions, classifiers, aggregation and nested validation](S07_S12_partition_and_readout/) |
| S3. Effect of recurrent spike feedback | S13 | [Independent reproduction of the paired comparison](../feedback_check/) |

For Table S3, the receptive field before global pooling is `k1 + 1 + 2*(k2 - 1)` samples for a two-point pooling layer with stride 2. Kernels 9 and 7 give 22 samples. This correction does not alter any accuracy.

Run `python scripts/verify_supplementary.py` for the archived S1–S12 checks and `python scripts/ieee_report.py` to regenerate S13 and the analysis figures. The feedback comparison appears in Fig. 8 of the main paper.

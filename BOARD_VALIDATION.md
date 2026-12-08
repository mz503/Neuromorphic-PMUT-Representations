# Board validation required for experimental hardware claims

The completed work provides RTL simulation, synthesis and routing. This document specifies the remaining physical experiment; it is not evidence that the experiment has already occurred.

1. Select an actual ECP5 board with the chosen device, or port the generic RTL to the available FPGA. Use the board's verified clock, pin assignments, voltage standards and reset convention. Replace automatic pin assignment and add external input/output timing constraints. Re-run routing and timing analysis for that build.
2. Add a host transport (for example UART, USB or a memory-mapped interface) with reliable flow control and clock-domain crossings where required. Preserve valid/ready and window-reset semantics. The host must supply already-standardised fixed-point input channels.
3. Replay the distributed ROM and input vectors. Capture real hardware membrane codes, spikes and neuron indices, and compare every accepted output with the integer oracle. Exercise new windows, repeated resets and output stalls. Record device, board revision, oscillator frequency, bitstream hash and actual mismatch counts.
4. Replay every test window through the board for the chosen model export. Use its corresponding host readout, not a different precision's retrained model. Save physical-board predictions separately from the existing numerical-model predictions. Report complete-sweep accuracy and the same partition manifest.
5. Measure cycles with an on-device counter and wall-clock time at the host. Report core computation, data transfer and total inference latency separately. The current 56.29 ms/window figure is a calculated no-stall core latency at 50 MHz, not a host measurement.
6. If reporting energy, measure the relevant board rails during idle and inference under a documented workload. Report instrument, averaging interval, idle subtraction and included components. Calculate energy from measured power over the measured inference interval. A single core-energy estimate cannot establish whole-sensing-system energy efficiency.

Acceptance criteria: no unexplained output mismatches on the physical replay; correct frame boundaries and reset behaviour; a documented timing-closed build; and measurement records supporting any latency or energy claims. Until then, retain the manuscript's explicit RTL/routed-estimate scope.

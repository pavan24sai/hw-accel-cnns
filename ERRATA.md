# Errata and clarifications

Corrections to [CNN_Accelerator_Design_Document.pdf](./CNN_Accelerator_Design_Document.pdf) and the original README.
The PDF is kept as originally submitted; this file lists what changed and why.

## 1. CPU energy per inference (Section 5.2)
The document computes CPU energy as 9 W × **7.2 ms** = 64.8 mJ. The measured CPU inference time is **5.2 ms**
(the 7.2 appears to be the GPU slowdown factor, 9.32 / 1.3 ≈ 7.2, copied by mistake).

| | Published | Corrected |
|---|---|---|
| CPU energy per inference | 64.8 mJ | **46.8 mJ** (9 W × 5.2 ms) |
| FPGA (PL only, 32.6 mJ) vs. CPU | 2.0× better | **~1.4× better** |
| FPGA (PL + PS, 46.6 mJ) vs. CPU | 1.4× better | **~1.0× (parity)** |
| GPU (28.6 mJ) vs. CPU | 2.3× better | **~1.6× better** |

The headline "1.4× better energy efficiency" holds when counting PL power only.

## 2. Which design was measured
The document describes the tiled engine (loop tiling with `TM=8`, `TN=4`, double buffering). The design deployed and
measured on the board is the layer-by-layer pipelined implementation in `cpp_fashion_mnist/nnet_fixed.cpp`, which does
not use tiling or unrolling. The tiled engine (`cpp_alexnet/v3_hls_compatible`) was synthesized but not deployed
because HLS synthesis time grew significantly with aggressive unroll/partition factors and the project deadline was close.
This also explains the memory-bound behavior and ~30% DSP utilization reported in Section 5.3.

## 3. Host-accelerator interface
The document states that completion is signaled with a hardware interrupt. The deployed host application
(`processing_sys_application_code/cnn_app.c`) **polls** the `ap_done` bit of the AXI-Lite control register.
Interrupt-driven completion is future work.

## 4. Baselines
The CPU and GPU baselines ran on a laptop (Intel i7-13700H, NVIDIA RTX 4050), not on the KV260's ARM cores.
CPU and GPU power values are estimates based on TDP, not measurements. A fairer comparison would use the
on-board ARM cores with measured power.

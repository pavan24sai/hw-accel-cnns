# hw-accel-cnns
Hardware Accelerator Design for CNNs on FPGAs. **This is an AI-assisted project.**

## Project Overview
The end-to-end project is explained here: [CNN_Accelerator_Design_Document](./CNN_Accelerator_Design_Document.pdf).
For a quick overview, take a look at the [CNN_Accelerator_PPT](./CNN_Accelerator_PPT.pdf) document.
Target FPGA Board: AMD Kria SOM KV260 Vision AI Starter Kit.

Corrections and clarifications to the design document are listed in [ERRATA.md](./ERRATA.md).

## Codebase Overview
The project has two hardware tracks:

1. **Deployed design (measured on the board)**: [cpp_fashion_mnist](./cpp_fashion_mnist)
   - [nnet_fixed.cpp](./cpp_fashion_mnist/nnet_fixed.cpp): Vitis HLS implementation of a custom CNN for Fashion-MNIST
     (conv → pool → conv → pool → FC → FC + softmax), 16-bit fixed point (`ap_fixed<16,5>`, Q5.11).
     Layer-by-layer with pipelined loops; weights and the input image are read directly from DDR over AXI master ports.
     This version does **not** use the tiling/unrolling from the tiled engine below.
   - [processing_sys_application_code](./cpp_fashion_mnist/processing_sys_application_code): bare-metal ARM (PS) host
     application. Writes the image and weights to DDR (with D-cache flush), programs the buffer addresses into the
     accelerator's AXI-Lite registers, sets `ap_start`, polls `ap_done`, then invalidates the D-cache and reads the predictions.
   - The generated HLS IP and bitstream for this design are in [results](./results).
2. **Tiled convolution engine (synthesized, not deployed)**: [cpp_alexnet](./cpp_alexnet)
   - C++ AlexNet baseline (v1), a version with loop tiling, reordering, and unrolling following Zhang et al. (v2),
     and an HLS-compatible tiled engine (v3, `TM=8`, `TN=4`).
   - The v3 engine was synthesized into an IP ([fpga_alexnet](./fpga_alexnet)), but HLS synthesis time grew
     significantly with aggressive unroll/partition factors, so given the project timeline the pipelined design above
     was the one deployed and measured. Integrating the tiled engine is future work.

## Results (deployed design)
1. Inference time on the KV260 PL: 9.32 ms at 100 MHz.
2. Accuracy: 91% with 16-bit fixed point vs. 93.7% with the floating-point reference (2.7 percentage points lower).
3. Power: 3.5 W for the programmable logic (PL), about 5.0 W including the processing system (PS).
4. Energy per inference: about 32.6 mJ (PL only) vs. about 46.8 mJ for the CPU baseline, roughly 1.4× lower.
   Including PS power (about 46.6 mJ), the FPGA is roughly at parity with the CPU. See [ERRATA.md](./ERRATA.md).
5. The design is memory-bandwidth bound (weights streamed from DDR, about 30% DSP utilization). On-chip weight
   buffering, the tiled engine, and double buffering are the main next steps.

Baselines (CPU 5.2 ms, GPU 1.3 ms) were measured on a laptop (Intel i7-13700H, NVIDIA RTX 4050); their power figures
are estimates from TDP, not measurements.

The HLS IP and the hardware bitstream files can be found in the [results](./results) folder.

# PowerSplit v3.0: Outlier Decomposition & Custom Triton 4-Bit LLM Compression

**PowerSplit** is a hardware-aware Large Language Model (LLM) quantization architecture combining activation-aware outlier decomposition, true 4-bit bit-packing, and a coalesced OpenAI Triton GPU kernel.

## Experimental Benchmarks (NVIDIA T4 GPU)

| Benchmark / Model | Method | VRAM Size (MB) | Memory Saved | Perplexity (Lower = Better) |
| :--- | :--- | :---: | :---: | :---: |
| **WikiText-2 (Qwen2.5-0.5B)** | Original FP16 | 942.29 MB | — | 27.77 |
| **WikiText-2 (Qwen2.5-0.5B)** | Standard RTN 4-Bit | ~470.00 MB | ~50.1% | 35.07 |
| **WikiText-2 (Qwen2.5-0.5B)** | **PowerSplit (Ours)** | **441.23 MB** | **53.17%** | **32.54** |
| **Qwen2.5-1.5B (Hardware)** | Original FP16 | 2944.40 MB | — | — |
| **Qwen2.5-1.5B (Hardware)** | **PowerSplit (Ours)** | **1108.74 MB** | **62.34%** | Fluent Generation |
![Quantization Accuracy](download.png)
 

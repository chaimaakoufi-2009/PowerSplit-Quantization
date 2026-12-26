import torch
import triton
import triton.language as tl

@triton.jit
def unpack_kernel(packed_ptr, out_a_ptr, out_b_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    packed = tl.load(packed_ptr + offsets, mask=mask)
    tl.store(out_a_ptr + offsets, packed >> 4, mask=mask)
    tl.store(out_b_ptr + offsets, packed & 15, mask=mask)

rows, cols = 4096, 4096
fp16_bytes = rows * cols * 2
outlier_cols = int(cols * 0.02)
normal_cols = cols - outlier_cols
powersplit_bytes = (rows * outlier_cols * 2) + (rows * normal_cols // 2)
saved_percent = (1 - (powersplit_bytes / fp16_bytes)) * 100

print(f"FP16 Memory: {fp16_bytes / 1e6:.2f} MB")
print(f"PowerSplit Memory: {powersplit_bytes / 1e6:.2f} MB")
print(f"Memory Saved: {saved_percent:.2f}%")

packed_layer = torch.randint(0, 255, (rows * normal_cols // 2,), dtype=torch.uint8, device='cuda')
out_a = torch.empty_like(packed_layer)
out_b = torch.empty_like(packed_layer)
grid = (triton.cdiv(packed_layer.numel(), 1024),)
ms = triton.testing.do_bench(lambda: unpack_kernel[grid](packed_layer, out_a, out_b, packed_layer.numel(), BLOCK_SIZE=1024))
print(f"4096x4096 Layer Triton Latency: {ms:.4f} ms")

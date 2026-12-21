"""Paired FP8 projections from one prepacked NZ weight matrix on Ascend A5.

Each block packs two groups of 256 rows, N/2 rows apart, into one L1 tile.
Each group needs eight 8 KiB bursts with 1152 KiB GM and 16 KiB L1 strides.
A flat copy would overwrite the other group. T.view can model eight 256x32
matrices, but the old T.copy still issues batched ND2NZ on prepacked data.

python examples/ascend/bench_gm2l1_nz.py
Ascend 950DT, CANN 9.2.1, msprof median of four 50-launch means per path
    view + ND2NZ 98.87 us | NZ + ALIGN_V2 91.82 us | GEMM latency -7.14%
"""

from functools import partial
from statistics import median

import torch
import tilelang
import tilelang.ascend.language as T
from tilelang.layout import make_ascend_nz_layout
from tilelang.profiler import do_bench

M, N, K = 16, 36864, 7168
FP8 = "float8_e4m3fn"


def gemm(direct):
    @T.prim_func
    def main(X: T.Tensor((M, K), FP8), W: T.Tensor((N, K), FP8), Y: T.Tensor((M, N), "float32")):
        with T.Kernel(N // 512) as block:
            x = T.alloc_l1((M, 256), FP8)
            w = T.alloc_l1((512, 256), FP8)
            acc = T.alloc_l0c((M, 512), "float32")
            if direct:
                T.annotate_layout({W: make_ascend_nz_layout(W)})
            else:
                panels = T.view(W, (K // 32, N, 32), dtype="uint8")
                slot = T.view(w, (8, 512, 32), dtype="uint8")
                T.annotate_layout({slot: make_ascend_nz_layout(slot)})
            for k in T.Pipelined(K // 256, num_stages=2):
                T.copy(X[:, k * 256 : (k + 1) * 256], x)
                for side in T.unroll(2):
                    dst = side * 256
                    src = block * 256 + side * (N // 2)
                    if direct:
                        T.copy(W[src : src + 256, k * 256 : (k + 1) * 256], w[dst : dst + 256, :], l2_cache_ctrl="NOTALLOC_KEEP")
                    else:
                        T.copy(panels[k * 8 : (k + 1) * 8, src : src + 256, :], slot[:, dst : dst + 256, :], l2_cache_ctrl="NOTALLOC_KEEP")
                T.gemm(x, w, acc, transpose_B=True, clear_accum=k == 0)
            T.copy(acc, Y[:, block * 512 : (block + 1) * 512])

    return main


if __name__ == "__main__":
    torch.manual_seed(0)
    # Small integers give an exact FP32 reference for both FP8 kernels.
    x = torch.randint(-2, 3, (M, K), dtype=torch.float32)
    w = torch.randint(-2, 3, (N, K), dtype=torch.float32)
    ref = (x @ w.T).view(M, 2, -1, 256).transpose(1, 2).reshape(M, N)
    nz = w.view(N, K // 32, 32).transpose(0, 1).contiguous().view(N, K)
    x, nz = (t.to(torch.float8_e4m3fn).npu() for t in (x, nz))
    out = torch.empty_like(ref, device=x.device)
    runs = []
    for direct in (False, True):
        kernel = tilelang.compile(gemm(direct), target="ascend")
        expected = "asc_copy_gm2l1_align(" if direct else "asc_set_gm2l1_nz_para(8,"
        assert expected in kernel.get_kernel_source()
        out.fill_(float("nan"))
        kernel(x, nz, out)
        torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)
        runs.append(partial(kernel, x, nz, out))

    # Alternate order and compare median kernel times with L2 flushed.
    samples = [[], []]
    for i in (0, 1, 1, 0) * 2:
        ms = do_bench(runs[i], backend="msprof", device=x.device, _n_warmup=10, _n_repeat=50)
        samples[i].append(ms * 1000)
    before, after = map(median, samples)
    print(f"FP8 GEMM {M}x{N}x{K} | view + ND2NZ {before:.2f} us | NZ + ALIGN_V2 {after:.2f} us | latency {after / before - 1:+.2%}")

"""GM tensors annotated as NZ are already packed for the Cube."""

import pytest

import tilelang
import tilelang.testing
from tilelang import tvm
from tilelang.ascend import language as T
from tilelang.layout import make_ascend_nz_layout


def test_gm2l1_nz_whole_buffer():
    @T.prim_func
    def main(weight: T.Tensor((64, 128), "bfloat16")):
        with T.Kernel(1):
            tile = T.alloc_l1((64, 128), "bfloat16")
            T.annotate_layout({weight: make_ascend_nz_layout(weight)})
            T.copy(weight, tile)

    source = tilelang.lower(main, target="ascend").kernel_source
    assert "asc_copy_gm2l1_align(" in source
    assert ", 8, 2048, 0, 0," in source
    with pytest.raises(ValueError, match="PTO does not support prepacked NZ"):
        tilelang.lower(main, target="pto")


def test_gm2l1_nz_rejects_byte_backed_fp4_view():
    @T.prim_func
    def main(raw: T.Tensor((64, 64), "int8")):
        with T.Kernel(1):
            weight = T.view(raw, (64, 128), dtype="float4_e2m1fn")
            tile = T.alloc_l1((64, 64), "float4_e2m1fn")
            T.annotate_layout({weight: make_ascend_nz_layout(weight)})
            T.copy(weight[:, 64:], tile)

    with pytest.raises(ValueError, match="native FP4 storage"):
        tilelang.lower(main, target="ascend")


def test_gm2l1_nz_strided_codegen():
    @T.prim_func
    def main(weight: T.Tensor((36864, 512), "float8_e4m3fn")):
        with T.Kernel(2) as block:
            tile = T.alloc_l1((2, 512, 256), "float8_e4m3fn")
            T.annotate_layout({weight: make_ascend_nz_layout(weight)})
            with T.Cube():
                T.copy(weight[256:512, block * 256 : (block + 1) * 256], tile[block, 256:, :], l2_cache_ctrl="NOTALLOC_KEEP")

    with tvm.transform.PassContext(config={"tl.enable_auto_schedule": False}):
        source = tilelang.lower(main, target="ascend").kernel_source
    assert source.count("asc_copy_gm2l1_align(") == 1
    assert ", 8, 8192, 0, 0," in source
    assert "static_cast<asc_load_l2_cache_mode>(4), 1179648, 16384);" in source
    assert "asc_set_gm2l1_nz_para" not in source
    assert "asc_copy_gm2l1_nd2nz" not in source
    assert "asc_copy_gm2l1_dn2nz" not in source


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float8_e4m3fn"])
def test_gm2l1_nz_partial_write(dtype):
    import torch

    @T.prim_func
    def main(
        identity: T.Tensor((64, 64), dtype),
        weight: T.Tensor((96, 128), dtype),
        seed: T.Tensor((64, 64), dtype),
        output: T.Tensor((64, 64), "float32"),
    ):
        with T.Kernel(1):
            lhs = T.alloc_l1((64, 64), dtype)
            rhs = T.alloc_l1((64, 64), dtype)
            a = T.alloc_l0a((64, 64), dtype)
            b = T.alloc_l0b((64, 64), dtype)
            acc = T.alloc_l0c((64, 64), "float32")
            T.annotate_layout({weight: make_ascend_nz_layout(weight)})
            T.copy(identity, lhs)
            T.copy(seed, rhs)
            T.copy(weight[32:64, 32:96], rhs[16:48, :])
            T.copy(lhs, a)
            T.copy(rhs, b)
            T.gemm(a, b, acc, transpose_B=True, clear_accum=True)
            T.copy(acc, output)

    kernel = tilelang.compile(main, target="ascend", out_idx=-1, pass_configs={"tl.enable_auto_schedule": True})
    torch_dtype = getattr(torch, dtype)
    c0 = 32 // torch_dtype.itemsize
    weight = torch.randint(-8, 9, (96, 128)).float()
    packed = weight.reshape(96, -1, c0).transpose(0, 1).contiguous().reshape_as(weight)
    seed = torch.full((64, 64), -12.0)
    actual = kernel(*(x.to(torch_dtype).npu() for x in (torch.eye(64), packed, seed)))
    expected = seed.clone()
    expected[16:48] = weight[32:64, 32:96]
    torch.testing.assert_close(actual.cpu(), expected.T, atol=0, rtol=0)

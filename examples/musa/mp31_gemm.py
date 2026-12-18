"""Two-stage MP31 GEMM with an exactly representable CPU reference."""
import json
import os
from pathlib import Path

import tilelang
import tilelang.language as T
import torch
import torch_musa


@T.prim_func
def gemm(a: T.Tensor((64, 128), 'float16'), b: T.Tensor((64, 128), 'float16'), c: T.Tensor((64, 64), 'float32')):
    with T.Kernel(1, threads=128):
        x = T.alloc_shared((64, 32), 'float16')
        y = T.alloc_shared((64, 32), 'float16')
        acc = T.alloc_fragment((64, 64), 'float32')
        T.clear(acc)
        for k in T.Pipelined(4, num_stages=2):
            T.copy(a[0, 32 * k], x)
            T.copy(b[0, 32 * k], y)
            T.gemm(x, y, acc, transpose_B=True)
        T.copy(acc, c)


if __name__ == '__main__':
    seq = torch.arange(64 * 128).reshape(64, 128)
    a = (seq % 5 - 2).half()
    b = (seq % 7 - 3).half()
    expected = a.float() @ b.float().T
    kernel = tilelang.compile(gemm, target='musa', out_idx=[2])
    actual = kernel(a.to('musa'), b.to('musa')).cpu()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    if 'TLDBG_OUTPUT' in os.environ:
        (Path(os.environ['TLDBG_OUTPUT']) / 'reference.json').write_text(json.dumps({'passed': True}))

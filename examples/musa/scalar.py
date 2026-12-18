"""Single-block scalar observation on the current MUSA device."""
import tilelang
import tilelang.language as T
import torch
import torch_musa


def build():
    @T.prim_func
    def add(x: T.Tensor((128,), 'int32'), y: T.Tensor((128,), 'int32')):
        with T.Kernel(1, threads=128):
            lane = T.get_thread_binding(0)
            value = x[lane] + 7
            y[lane] = value
    return add


if __name__ == '__main__':
    kernel = tilelang.compile(build(), target='musa')
    for offset in (0, 100):
        x = torch.arange(128, dtype=torch.int32).to('musa') + offset
        y = torch.zeros_like(x)
        kernel(x, y)
        torch.testing.assert_close(y.cpu(), x.cpu() + 7)
    # The debugger reads this optional driver verdict for each launch process.
    import json
    import os
    from pathlib import Path
    if 'TLDBG_OUTPUT' in os.environ:
        (Path(os.environ['TLDBG_OUTPUT']) / 'reference.json').write_text(json.dumps({'passed': True}))

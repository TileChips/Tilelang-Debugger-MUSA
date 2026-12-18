"""Compare each observed accumulator lane and the full GEMM output on CPU."""
def reference(inputs, points):
    a, b = inputs
    expected = a.float() @ b.float().T
    samples = [dict(thread=0, visit=0, coordinates=[], ordinals=[], index=i, value=v)
               for i, v in enumerate(expected.flatten().tolist())]
    def exact(tensor):
        return dict(tensor=tensor, atol=0, rtol=0)
    acc = dict(schema=3, key='execution', dtype='float32', samples=samples, atol=0, rtol=0)
    return dict(points={'acc': acc}, arguments_after=[exact(a), exact(b)], outputs=[exact(expected)])

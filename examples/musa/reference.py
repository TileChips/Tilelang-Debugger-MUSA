"""CPU reference for the MUSA scalar example."""
def reference(inputs, points):
    x, _ = inputs
    expected = x + 7
    sample = dict(thread=3, visit=0, coordinates=[], ordinals=[], index=0, value=int(expected[3]))
    observation = dict(schema=3, key='execution', dtype='int32', samples=[sample], atol=0, rtol=0)
    after = [dict(tensor=v, atol=0, rtol=0) for v in (x, expected)]
    return dict(points={'sum': observation}, arguments_after=after, outputs=[])

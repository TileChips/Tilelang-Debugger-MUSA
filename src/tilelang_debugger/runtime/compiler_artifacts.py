"""Resolve device source names for current and older capture metadata."""


def device_source_name(settings):
    backend = settings.get('backend', 'cuda')
    expected = {'cuda': 'kernel.cu', 'musa': 'kernel.mu'}.get(backend)
    if expected is None or settings.get('device_source', expected) != expected:
        raise ValueError('device source filename and backend do not match')
    return expected

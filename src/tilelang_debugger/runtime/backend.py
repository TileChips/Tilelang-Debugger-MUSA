"""Runtime selection shared by schema-3 capture workers and example drivers."""
import os


def select_backend(device=None, *, torch=None):
    configured = os.environ.get('TLDBG_BACKEND', 'auto')
    if configured not in ('auto', 'cuda', 'musa'):
        raise ValueError(f'unsupported TLDBG_BACKEND: {configured}')
    if device not in (None, 'auto', 'cuda', 'musa'):
        raise ValueError(f'unsupported GPU backend: {device}')
    if device in ('cuda', 'musa') and configured not in ('auto', device):
        raise ValueError(f'driver requested {device}, capture requested {configured}')
    choice = device if device in ('cuda', 'musa') else configured
    if torch is None:
        import torch
    from . import musa
    if choice != 'cuda' and (choice == 'musa' or getattr(torch, 'musa', None) is not None):
        if musa.available(torch):
            return 'musa'
        if choice == 'musa':
            raise RuntimeError('MUSA was requested but no MUSA device is available')
    if getattr(torch.version, 'cuda', None) and torch.cuda.is_available():
        return 'cuda'
    if choice == 'cuda':
        raise RuntimeError('CUDA was requested but no CUDA device is available')
    if getattr(torch, 'musa', None) is None and musa.available(torch):
        return 'musa'
    raise RuntimeError('no available CUDA or MUSA device')

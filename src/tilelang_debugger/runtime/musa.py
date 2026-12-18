"""MUSA host-side setup for a schema-3 capture worker."""
import ctypes
import importlib
import os
from pathlib import Path
import shutil
import subprocess


def available(torch):
    api = getattr(torch, 'musa', None)
    if api is None:
        try:
            importlib.import_module('torch_musa')
        except ModuleNotFoundError as exc:
            if exc.name != 'torch_musa':
                raise
            return False
        api = torch.musa
    return api.is_available()


def environment(torch, tilelang):
    from ..instrument import digest
    if tilelang.__version__ != "0.1.12+musa.5":
        raise RuntimeError(f"MUSA capture requires tilelang_musa==0.1.12+musa.5, found {tilelang.__version__}")
    torch.manual_seed(1234)
    torch.musa.manual_seed_all(1234)
    torch.empty(1, device='musa')
    driver = ctypes.CDLL('libmusa.so.1')
    driver_version = ctypes.c_int()
    version_query = getattr(driver, 'muDriverGetVersion', None)
    driver_api = None
    if version_query is not None and version_query(ctypes.byref(driver_version)) == 0:
        driver_api = driver_version.value
    properties = torch.musa.get_device_properties(torch.musa.current_device())
    home = Path(os.environ.get('MUSA_HOME', '/usr/local/musa'))
    mcc = home / 'bin' / 'mcc'
    if not mcc.is_file():
        mcc = shutil.which('mcc')
    if not mcc:
        raise RuntimeError('MUSA compiler mcc not found in MUSA_HOME or PATH')
    version = subprocess.check_output([str(mcc), '--version'], text=True).strip()
    helper = importlib.import_module(tilelang.language.print.__module__)
    library = Path(tilelang._LIB_PATH).resolve()
    return dict(backend='musa', device=properties.name, arch=f'mp_{properties.major}{properties.minor}',
                driver_api_version=driver_api, torch=torch.__version__,
                tilelang=tilelang.__version__, tilelang_path=tilelang.__file__, mcc=str(mcc),
                mcc_version=version, cache_disabled=True, print_helper_sha256=digest(Path(helper.__file__).read_bytes()),
                tilelang_library=str(library), tilelang_library_sha256=digest(library.read_bytes()),
                packet_transport='device_buffer')

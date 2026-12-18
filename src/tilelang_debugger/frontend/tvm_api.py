"""Resolve the IR dialect supplied by the installed TileLang frontend."""
import importlib

from tilelang import tvm

tir = getattr(tvm, "tirx", None)
if tir is None:
    tir = tvm.tir
builder = importlib.import_module("tvm.script.ir_builder." + tir.__name__.rsplit(".", 1)[-1])
meta_var = builder.meta_var

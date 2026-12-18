"""Preserve existing object identities through eager frontend assignments."""


def reference(value):
    """Prevent binding an alias from naming the original Var/Buffer in place.

    Other expressions intentionally use normal frontend binding, preserving
    the single-evaluation behavior of the generated argument assignment.
    """
    from tilelang_debugger.frontend.tvm_api import tir as tirx
    from tilelang_debugger.frontend.tvm_api import meta_var
    return meta_var(value) if isinstance(value, (tirx.Var, tirx.Buffer)) else value

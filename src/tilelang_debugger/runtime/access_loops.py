"""Isolate logical access packets from vectorizable MUSA output loops."""
MARKER = 'tldbg_logical_access'


class _InlineOnly(Exception):
    """This loop requires the original inline observation."""


def separate(function, output_indices):
    from ..frontend.tvm_api import tir as ir
    from tilelang import tvm

    inputs = set()
    outputs = set()
    for i, arg in enumerate(function.params):
        if arg in function.buffer_map:
            target = outputs if i in output_indices else inputs
            target.add(function.buffer_map[arg].data)
    changed = False

    def marker(node):
        return isinstance(node, ir.AttrStmt) and node.attr_key == MARKER

    candidates = set()
    invariant = set(function.params)
    has_marker = False

    def inspect(node):
        nonlocal has_marker
        if marker(node):
            has_marker = True
        if isinstance(node, ir.For) and node.thread_binding is not None:
            if node.thread_binding.thread_tag.startswith('blockIdx.'):
                invariant.add(node.loop_var)
        if isinstance(node, ir.SBlock) and node.name_hint == 'tilelang_root':
            children = node.body.seq if isinstance(node.body, ir.SeqStmt) else [node.body]
            candidates.update(s for s in children if isinstance(s, ir.For))

    ir.stmt_functor.post_order_visit(function.body, inspect)
    if not has_marker:
        return function, False

    def pure(expr, logical):
        # Dependencies may read input tensors but not the fresh JIT outputs,
        # shared/local mutable state, opaque calls, or synchronization state.
        valid = True
        def check(node):
            nonlocal valid
            if (isinstance(node, ir.Call)
                    or isinstance(node, ir.BufferLoad) and node.buffer.data not in inputs
                    or isinstance(node, ir.Var) and node not in logical):
                valid = False
        ir.stmt_functor.post_order_visit(expr, check)
        return valid

    def variables(stmt):
        used = set()
        def collect(node):
            if isinstance(node, ir.Var):
                used.add(node)
        ir.stmt_functor.post_order_visit(stmt, collect)
        return used

    def seq(stmts):
        if not stmts:
            return None
        return stmts[0] if len(stmts) == 1 else ir.SeqStmt(stmts)

    def partition(stmt, logical, sites):
        # Return observer, original computation, and the observer's live-in
        # variables. Reject any unrecognized effect in the computation.
        if marker(stmt):
            sites.append(stmt)
            if len(sites) > 1:
                raise _InlineOnly
            return stmt.body, None, variables(stmt.body)
        if isinstance(stmt, ir.SeqStmt):
            probe, compute, live = [], [], set()
            for item in reversed(stmt.seq):
                if isinstance(item, ir.Bind):
                    if not pure(item.value, logical):
                        raise _InlineOnly
                    compute.append(item)
                    if item.var in live:
                        probe.append(item)
                        live.remove(item.var)
                        live.update(variables(item.value))
                else:
                    observation, original, deps = partition(item, logical, sites)
                    if observation is not None:
                        probe.append(observation)
                    if original is not None:
                        compute.append(original)
                    live.update(deps)
            return seq(probe[::-1]), seq(compute[::-1]), live
        if isinstance(stmt, ir.IfThenElse) and stmt.else_case is None and pure(stmt.condition, logical):
            observation, original, live = partition(stmt.then_case, logical, sites)
            if observation is not None:
                observation = ir.IfThenElse(stmt.condition, observation, None)
                live.update(variables(stmt.condition))
            if original is not None:
                original = ir.IfThenElse(stmt.condition, original, None)
            return observation, original, live
        if (isinstance(stmt, ir.BufferStore) and stmt.buffer.data in outputs
                and pure(stmt.value, logical) and all(pure(i, logical) for i in stmt.indices)
                and getattr(stmt, 'predicate', None) is None):
            return None, stmt, set()
        raise _InlineOnly

    def split(loop):
        nonlocal changed
        if not isinstance(loop, ir.For) or loop not in candidates or loop.kind != ir.ForKind.PARALLEL:
            return None
        logical = invariant.copy()
        nest = []
        body = loop
        while isinstance(body, ir.For) and body.kind == ir.ForKind.PARALLEL:
            if body.thread_binding is not None or len(body.annotations) or not pure(body.min, logical) or not pure(body.extent, logical):
                return None
            logical.add(body.loop_var)
            nest.append(body)
            body = body.body
        if len(nest) < 2:
            return None
        if not outputs:
            return None
        nodes = []
        ir.stmt_functor.post_order_visit(body, nodes.append)
        if not any(marker(n) for n in nodes) or not any(
                isinstance(n, ir.BufferStore) and n.buffer.data in outputs for n in nodes):
            return None
        # SSA bindings in this nest are lane-independent only if their own
        # expressions also pass pure(). An enclosing lane-local value never
        # enters this set, even if its dtype and name resemble a loop index.
        logical.update(n.var for n in nodes if isinstance(n, ir.Bind))
        try:
            probe, compute, _ = partition(body, logical, [])
        except _InlineOnly:
            return None
        if probe is None or compute is None:
            return None
        for node in reversed(nest):
            probe = ir.For(node.loop_var, node.min, node.extent, node.kind, probe)
            compute = ir.For(node.loop_var, node.min, node.extent, node.kind, compute)
        changed = True
        return ir.SeqStmt([probe, compute])

    body = ir.stmt_functor.ir_transform(function.body, split, None)
    # Ineligible sites retain the ordinary inline observation.
    body = ir.stmt_functor.ir_transform(body, None, lambda n: n.body if marker(n) else None)
    function = function.with_body(body)
    if changed:
        module = tvm.IRModule({'main': function})
        function = ir.transform.ConvertSSA()(module)['main']
    return function, changed


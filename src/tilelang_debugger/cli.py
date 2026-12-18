import argparse
import json
import os
import sys


def main():
    parser = argparse.ArgumentParser(description="TileLang source-selected GPU capture")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("driver")
    run.add_argument("--backend", choices=("auto", "cuda", "musa"), help="GPU backend for schema 3 (default: TLDBG_BACKEND or auto)")
    run.add_argument("--engine", choices=("source", "reviewed"), default="source", help="source: Python source instrumentation; reviewed: legacy fixed contracts")
    run.add_argument("--source", help="Kernel source file (relative to cwd); defaults to config source relative to config directory")
    run.add_argument("--monitor", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--timeout", type=int, default=240)
    run.add_argument("--sanitizer", choices=("racecheck", "synccheck"))
    run.add_argument('--layout', action='store_true', help='Save inferred shared/fragment layouts and native plots (schema 3)')
    run.add_argument('--ir-provenance', action='store_true', help='Link source tile operations to three IR checkpoints (schema 3)')
    budget = commands.add_parser('budget', help='Preflight a schema 3 monitor against saved launch shapes')
    budget.add_argument('--monitor', required=True)
    budget.add_argument('--profile', action='append', required=True, help='Matching capture directory; repeat to combine points')
    budget.add_argument('--output', required=True, help='New directory for the plan and allocated monitor')
    analyze = commands.add_parser("analyze", help="Compare saved capture with a CPU reference")
    analyze.add_argument("capture")
    analyze.add_argument("--reference")
    analyze.add_argument("--access-reference", help="Expected logical origins by launch and access point (JSON)")
    analyze.add_argument("--output", required=True)
    locate = commands.add_parser('locate', help='Locate anomalous elements in a saved global result tensor (schema 3)')
    locate.add_argument('capture')
    locate.add_argument('--launch', type=int, required=True)
    locate.add_argument('--target', help='output:N or parameter:N; indices are zero-based')
    locate.add_argument('--list-targets', action='store_true')
    locate.add_argument('--reference', help='Optional JSON tensor: shape, dtype, flat row-major values')
    locate.add_argument('--atol', type=float, default=0.0)
    locate.add_argument('--rtol', type=float, default=0.0)
    locate.add_argument('--output')
    report = commands.add_parser('report', help='Generate an offline HTML report from a schema 3 capture')
    report.add_argument('capture')
    report.add_argument('--analysis', help='Optional saved reference analysis directory')
    report.add_argument('--location', action='append', default=[], help='Saved locate result directory; repeat for multiple matrices/launches')
    report.add_argument('--output', required=True)
    report.add_argument('--near-zero', type=float, default=1e-8, help='Sensitive-operation denominator threshold')
    worker = commands.add_parser("_worker", help=argparse.SUPPRESS)
    worker.add_argument("folder")
    source_worker = commands.add_parser("_source_worker", help=argparse.SUPPRESS)
    source_worker.add_argument("folder")
    unified_worker = commands.add_parser('_unified_worker', help=argparse.SUPPRESS)
    unified_worker.add_argument('folder')
    argv = sys.argv[1:]
    separator = argv.index("--") if "--" in argv else len(argv)
    driver_args = argv[separator + 1:]
    args = parser.parse_args(argv[:separator])
    if args.command == 'run' and args.backend is not None:
        os.environ['TLDBG_BACKEND'] = args.backend
    if args.command == 'run' and args.engine == 'reviewed' and os.environ.get('TLDBG_BACKEND') == 'musa':
        parser.error('MUSA capture requires a schema 3 monitor and the source engine')
    if driver_args and (args.command != "run" or args.engine != "source"):
        parser.error("driver arguments after -- require run --engine source")
    if args.command == 'run' and args.layout and args.engine != 'source':
        parser.error('--layout requires run --engine source')
    if args.command == 'run' and args.ir_provenance and args.engine != 'source':
        parser.error('--ir-provenance requires run --engine source')
    if args.command == "_source_worker":
        from .source_capture import worker as source_worker_run
        source_worker_run(args.folder)
        return
    if args.command == '_unified_worker':
        from .runtime.unified_capture import worker as unified_worker_run
        unified_worker_run(args.folder)
        return
    if args.command == 'budget':
        from pathlib import Path
        from .budget import profile_plan
        path = Path(args.monitor)
        config = json.loads(path.read_text(encoding='utf-8'))
        if not os.path.isabs(config['source']) and not config['source'].startswith('/'):
            config['source'] = str((path.parent / config['source']).resolve())
        plan = profile_plan(config, args.profile)
        folder = Path(args.output)
        folder.mkdir(parents=True, exist_ok=False)
        (folder/'budget-plan.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
        if plan['fits']:
            (folder/'monitor.json').write_text(json.dumps(plan['monitor'], indent=2), encoding='utf-8')
        print(json.dumps({k:v for k,v in plan.items() if k != 'monitor'}, indent=2))
        if not plan['fits']:
            raise SystemExit(2)
        return
    if args.command == "analyze":
        if not args.reference and not args.access_reference:
            parser.error('analyze needs --reference or --access-reference')
        from .analysis import analyze as analyze_capture
        if args.access_reference:
            from .access_reference import analyze_with_access
            result = analyze_with_access(args.capture, args.reference, args.access_reference, args.output)
        else:
            result = analyze_capture(args.capture, args.reference, args.output)
        summary = dict(status=result["status"], matched=result["matched"], output=args.output)
        for check in result.get('access_comparisons', []):
            if check['differences']:
                summary['first_access_difference'] = {
                    k: check[k] for k in ('launch', 'point', 'source', 'line')
                } | check['differences'][0]
                break
        print(json.dumps(summary, ensure_ascii=False))
        if not result["matched"]:
            raise SystemExit(2)
        return
    if args.command == 'locate':
        from .output_analysis.run import locate as locate_output, list_targets
        if args.list_targets:
            if args.target or args.output or args.reference or args.atol or args.rtol:
                parser.error('--list-targets cannot be combined with diagnosis options')
            print(json.dumps(list_targets(args.capture, args.launch), ensure_ascii=False, indent=2))
            return
        if args.target is None or args.output is None:
            parser.error('locate requires --target and --output, or --list-targets')
        result = locate_output(args.capture, args.output, launch=args.launch, target=args.target,
                               reference=args.reference, atol=args.atol, rtol=args.rtol)
        print(json.dumps({k: result[k] for k in ('status', 'outcome', 'elements', 'anomalies')} | dict(output=args.output)))
        if result['anomalies']:
            raise SystemExit(2)
        return
    if args.command == 'report':
        from .reporting.render import generate
        result = generate(args.capture, args.output, args.analysis, args.near_zero, locations=args.location)
        print(json.dumps(result))
        return
    from . import capture
    if args.command == "_worker":
        capture.worker(args.folder)
    else:
        if args.engine == "source":
            from .source_capture import run as source_run
            result = source_run(args.driver, args.monitor, args.output, args.timeout, args.sanitizer, source_path=args.source, driver_args=driver_args, layout=args.layout, ir_provenance=args.ir_provenance)
        else:
            result = capture.run(args.driver, args.monitor, args.output, args.timeout, args.sanitizer, source_path=args.source)
        print(json.dumps(result, indent=2))
        if result.get('status') == 'partial':
            raise SystemExit(3)
        if result["numerical_status"] == "failed":
            raise SystemExit(2)

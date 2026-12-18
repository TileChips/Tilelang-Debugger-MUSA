"""Link verified schema-3 observations to a matching TileSight S5000 bundle."""
import argparse
import hashlib
import json
from pathlib import Path

from .runtime.unified_capture import read
from .runtime.unified_evidence import verify


def _producer(point, model):
    # Only resolve a unique producer in a straight-line program. The point
    # observes the buffer; its line need not be the line of the producer.
    items = model["program"]["items"]
    if (point["when"] != "after" or point.get("mode") == "access" or point.get("callee")
            or point.get("scopes") or any("loop" in x for x in items)):
        return None
    name = point["buffer"]
    spec = model["program"]["buffers"].get(name)
    if not spec or spec["shape"] != point["shape"]:
        return None
    writers = [x["op"] for x in items if x.get("output") == name or x.get("dst") == name]
    if len(writers) != 1:
        return None
    matches = [op for op in model["ops"] if op["path"].rsplit("/", 1)[-1] == writers[0]]
    if len(matches) == 1:
        return matches[0]
    return None


def link(capture, bundle):
    capture, bundle = Path(capture), Path(bundle)
    run = read(capture / "run.json")
    contracts = verify(capture, run["sanitizer"])
    evidence = read(bundle / "evidence.json")
    model = read(bundle / "report.json")
    if (evidence["schema"] != "tilesight-s5000-evidence/v1" or run["status"] != "passed"
            or model["status"] != "complete" or model["identity"]["arch"] != "S5000"
            or evidence["source_file_sha256"] != run["source_sha256"]
            or evidence["index"] != [op["path"] for op in model["ops"]]
            or evidence["kernel"]["source_sha256"] != model["identity"]["kernel_source_sha256"]
            or evidence["kernel"]["symbol"] != model["launch"]["symbol"]
            or evidence["kernel"]["grid"] != model["launch"]["device_grid"]
            or model["launch"]["warp_specialized"]):
        raise ValueError("incomplete, mismatched or unsupported TileSight bundle")
    key = evidence["kernel"]
    rows = []
    for contract in contracts:
        folder = capture / "baseline" / "compiles" / str(contract["compile"])
        if (read(folder / "compile.json").get("backend") != "musa"
                or hashlib.sha256((folder / "kernel.mu").read_bytes()).hexdigest() != key["source_sha256"]):
            raise ValueError("baseline build differs")
        for point in contract["points"]:
            if point["grid"] != key["grid"] or point["thread_extents"] != key["block"]:
                raise ValueError("launch geometry differs")
            op = _producer(point, model)
            rows.append(dict(launch=contract["launch"], point=point["id"], line=point["line"],
                             buffer=point["buffer"], block=point["block"],
                             association="unique_buffer_producer" if op else "unresolved",
                             path=op["path"] if op else None, modeled_latency_s=op["latency_s"] if op else None))
    if not rows:
        raise ValueError("no points to link")
    return dict(schema="debugger-tilesight/v1", run_id=run["run_id"], numerical_status=run["numerical_status"],
                kernel=key, source_file_sha256=run["source_sha256"], points=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = link(args.capture, args.bundle)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
    return 3 if any(not p["path"] for p in result["points"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())


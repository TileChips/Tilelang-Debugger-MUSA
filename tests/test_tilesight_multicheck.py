import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from tilelang_debugger.numerics import _save_reference
from tilelang_debugger.tilesight import _producer


@pytest.mark.parametrize("errors", [[2, 0], [0, 2], [0, 0], [1, 2, 0]])
def test_order_preserved(tmp_path, errors):
    path = tmp_path / "reference.json"
    for i, n in enumerate(errors):
        value = dict(passed=not n, elements=2, mismatches=n)
        _save_reference(path, value)
        if not i:
            assert json.loads(path.read_text()) == value
    result = json.loads(path.read_text())
    assert result["passed"] is (not any(errors))
    assert result["mismatches"] == sum(errors)
    assert [c["mismatches"] for c in result["checks"]] == errors
    result["failed_checks"] += 1
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError):
        _save_reference(path, value)


def test_concurrent_checks(tmp_path):
    path = tmp_path / "reference.json"
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda i: _save_reference(path, dict(passed=i != 0, elements=1,
                                                             mismatches=int(i == 0))), range(12)))
    result = json.loads(path.read_text())
    assert result["check_count"] == 12 and result["failed_checks"] == 1


def test_unique_producer():
    item = dict(op="copy", dst="x")
    model = dict(program=dict(items=[item], buffers=dict(x=dict(shape=[4]))), ops=[dict(path="main/copy")])
    point = dict(buffer="x", shape=[4], when="after")
    assert _producer(point, model) == model["ops"][0]
    for bad in [dict(point, when="before"), dict(point, mode="access"), dict(point, shape=[2])]:
        assert _producer(bad, model) is None
    model["program"]["items"].append(dict(op="other", output="x"))
    assert _producer(point, model) is None


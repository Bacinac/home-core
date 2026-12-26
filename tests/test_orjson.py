"""The json-backed `orjson`: the contract the installed libraries rely on."""

import dataclasses
import datetime as dt
import enum
import json
import uuid
from pathlib import Path
from typing import Any

import orjson
import pytest


def test_the_import_is_ours_and_the_compiled_one_is_not_locked():
    assert "src/orjson" in orjson.__file__
    root = next(p for p in Path(__file__).parents if (p / "uv.lock").exists())
    assert 'name = "orjson"' not in (root / "uv.lock").read_text()


@pytest.mark.parametrize(
    "data",
    [
        b'{"a":[1,2.5,null,true]}',
        bytearray(b'{"a":[1,2.5,null,true]}'),
        memoryview(b'{"a":[1,2.5,null,true]}'),
        '{"a":[1,2.5,null,true]}',
    ],
)
def test_loads_reads_every_input_type(data):
    assert orjson.loads(data) == {"a": [1, 2.5, None, True]}


@pytest.mark.parametrize("data", [b"", b"{nope", b"[1,]", b"NaN", b"[Infinity]", b"\xff", "<html>"])
def test_loads_refuses_what_is_not_json(data):
    with pytest.raises(orjson.JSONDecodeError) as caught:
        orjson.loads(data)
    assert isinstance(caught.value, json.JSONDecodeError)
    assert isinstance(caught.value, ValueError)


def test_loads_refuses_a_wrong_type():
    not_text: Any = 12
    with pytest.raises(orjson.JSONDecodeError):
        orjson.loads(not_text)


def test_dumps_is_compact_utf8_bytes():
    assert (
        orjson.dumps({"a": "č", "b": [1, 1.5, None, False]})
        == '{"a":"č","b":[1,1.5,null,false]}'.encode()
    )


def test_dumps_native_types():
    class Colour(enum.Enum):
        RED = "red"

    @dataclasses.dataclass
    class Point:
        x: int

    value = {
        "at": dt.datetime(2026, 12, 11, 13, 0, 5, 250, tzinfo=dt.UTC),
        "naive": dt.datetime(2026, 12, 11, 13, 0, 5),
        "day": dt.date(2026, 12, 11),
        "time": dt.time(13, 0, 5),
        "id": uuid.UUID(int=1),
        "colour": Colour.RED,
        "point": Point(3),
    }
    assert json.loads(orjson.dumps(value)) == {
        "at": "2026-12-11T13:00:05.000250+00:00",
        "naive": "2026-12-11T13:00:05",
        "day": "2026-12-11",
        "time": "13:00:05",
        "id": "00000000-0000-0000-0000-000000000001",
        "colour": "red",
        "point": {"x": 3},
    }
    options = orjson.OPT_UTC_Z | orjson.OPT_NAIVE_UTC | orjson.OPT_OMIT_MICROSECONDS
    assert json.loads(orjson.dumps(value, option=options))["at"] == "2026-12-11T13:00:05Z"
    assert json.loads(orjson.dumps(value, option=options))["naive"] == "2026-12-11T13:00:05Z"


def test_dumps_options():
    assert orjson.dumps({"b": 1, "a": 2}, option=orjson.OPT_SORT_KEYS) == b'{"a":2,"b":1}'
    assert orjson.dumps({"a": [1]}, option=orjson.OPT_INDENT_2) == b'{\n  "a": [\n    1\n  ]\n}'
    assert orjson.dumps([], option=orjson.OPT_APPEND_NEWLINE) == b"[]\n"
    keys = {1: "int", uuid.UUID(int=2): "uuid", dt.date(2026, 1, 2): "date"}
    assert json.loads(orjson.dumps(keys, option=orjson.OPT_NON_STR_KEYS)) == {
        "1": "int",
        "00000000-0000-0000-0000-000000000002": "uuid",
        "2026-01-02": "date",
    }


def test_dumps_default_is_called_for_an_unknown_type():
    assert orjson.dumps({"s": {3}}, default=lambda value: sorted(value)) == b'{"s":[3]}'


@pytest.mark.parametrize("value", [float("nan"), float("inf"), {1, 2}, object(), {object(): 1}])
def test_dumps_refuses_what_orjson_refuses(value):
    with pytest.raises(orjson.JSONEncodeError):
        orjson.dumps(value)


def test_an_option_that_is_not_implemented_is_refused_not_dropped():
    with pytest.raises(orjson.JSONEncodeError):
        orjson.dumps([1], option=orjson.OPT_SERIALIZE_NUMPY)

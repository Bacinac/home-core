"""The `orjson` interface on the standard library's `json`.

The libraries DIDA and BABA install (aiohomekit, pysmartthings, reolink-aio)
import `orjson` by name for nothing but `loads` and `dumps`. Each product
excludes the compiled orjson from every image (`exclude-dependencies` in its
root pyproject) and answers the import with a top-level `orjson` package of
its own that re-exports this module. It keeps orjson's contract where the
two differ: `dumps` returns bytes, non-finite floats and their literals are
refused, and an option this module does not implement raises instead of being
dropped.
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import enum
import json
import uuid
from collections.abc import Callable
from typing import Any

OPT_INDENT_2 = 1
OPT_NAIVE_UTC = 1 << 1
OPT_NON_STR_KEYS = 1 << 2
OPT_OMIT_MICROSECONDS = 1 << 3
OPT_SERIALIZE_NUMPY = 1 << 4
OPT_SORT_KEYS = 1 << 5
OPT_STRICT_INTEGER = 1 << 6
OPT_UTC_Z = 1 << 7
OPT_PASSTHROUGH_SUBCLASS = 1 << 8
OPT_PASSTHROUGH_DATETIME = 1 << 9
OPT_APPEND_NEWLINE = 1 << 10
OPT_PASSTHROUGH_DATACLASS = 1 << 11
OPT_SERIALIZE_DATACLASS = 0
OPT_SERIALIZE_UUID = 0

_IMPLEMENTED = (OPT_INDENT_2 | OPT_NAIVE_UTC | OPT_NON_STR_KEYS | OPT_OMIT_MICROSECONDS
                | OPT_SORT_KEYS | OPT_UTC_Z | OPT_APPEND_NEWLINE)


class JSONDecodeError(json.JSONDecodeError):
    pass


class JSONEncodeError(TypeError):
    pass


def _refuse_constant(name: str) -> Any:
    raise ValueError(f"{name} is not JSON")


def loads(data: bytes | bytearray | memoryview | str, /) -> Any:
    if isinstance(data, memoryview):
        data = bytes(data)
    if not isinstance(data, (bytes, bytearray, str)):
        raise JSONDecodeError("Input must be bytes, bytearray, memoryview, or str", "", 0)
    try:
        if not isinstance(data, str):
            data = data.decode("utf-8")
        return json.loads(data, parse_constant=_refuse_constant)
    except json.JSONDecodeError as ex:
        raise JSONDecodeError(ex.msg, ex.doc, ex.pos) from None
    except (UnicodeDecodeError, ValueError, RecursionError) as ex:
        raise JSONDecodeError(str(ex), "", 0) from None


def _time(value: _dt.datetime | _dt.time, option: int) -> str:
    if option & OPT_OMIT_MICROSECONDS:
        value = value.replace(microsecond=0)
    if isinstance(value, _dt.datetime):
        if value.tzinfo is None and option & OPT_NAIVE_UTC:
            value = value.replace(tzinfo=_dt.UTC)
        text = value.isoformat()
        if option & OPT_UTC_Z and text.endswith("+00:00"):
            text = text[:-6] + "Z"
        return text
    if value.tzinfo is not None:
        raise JSONEncodeError("datetime.time must not have tzinfo set")
    return value.isoformat()


def _native(value: Any, option: int, default: Callable[[Any], Any] | None) -> Any:
    if isinstance(value, (_dt.datetime, _dt.time)):
        return _time(value, option)
    if isinstance(value, _dt.date):
        return value.isoformat()
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, enum.Enum):
        return value.value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
    if default is not None:
        return default(value)
    raise JSONEncodeError(f"Type is not JSON serializable: {type(value).__name__}")


def _key(key: Any, option: int) -> Any:
    if isinstance(key, enum.Enum):
        return _key(key.value, option)
    if key is None or isinstance(key, (str, int, float, bool)):
        return key
    if isinstance(key, (_dt.datetime, _dt.time)):
        return _time(key, option)
    if isinstance(key, _dt.date):
        return key.isoformat()
    if isinstance(key, uuid.UUID):
        return str(key)
    raise JSONEncodeError("Dict key must a type serializable with OPT_NON_STR_KEYS")


def _with_plain_keys(value: Any, option: int, default: Callable[[Any], Any] | None) -> Any:
    """`json` turns only str, int, float, bool and None keys into text; the
    other key types orjson accepts are converted here, before encoding."""
    if isinstance(value, dict):
        return {_key(k, option): _with_plain_keys(v, option, default) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_with_plain_keys(v, option, default) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return _with_plain_keys(_native(value, option, default), option, default)


def dumps(obj: Any, /, default: Callable[[Any], Any] | None = None,
          option: int | None = None) -> bytes:
    option = option or 0
    if option & ~_IMPLEMENTED:
        raise JSONEncodeError(f"option {option & ~_IMPLEMENTED:#x} is not implemented "
                              "by the json-backed orjson")
    if option & OPT_NON_STR_KEYS:
        obj = _with_plain_keys(obj, option, default)
    try:
        text = json.dumps(
            obj,
            default=lambda value: _native(value, option, default),
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=bool(option & OPT_SORT_KEYS),
            indent=2 if option & OPT_INDENT_2 else None,
            separators=None if option & OPT_INDENT_2 else (",", ":"),
        )
    except JSONEncodeError:
        raise
    except (TypeError, ValueError, RecursionError) as ex:
        raise JSONEncodeError(str(ex)) from ex
    if option & OPT_APPEND_NEWLINE:
        text += "\n"
    return text.encode("utf-8")

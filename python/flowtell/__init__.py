"""Flowtell: online cross-venue order-flow toxicity with marked Hawkes processes."""

from pathlib import Path

from ._core import MARKET_EVENT_SCHEMA_VERSION, __version__, validate_events
from .config import EngineConfig
from .engine import Engine, RunResult
from .ftev import FtevWriter, open_ftev, read_header, recover_ftev, write_ftev
from .schema import (
    MARKET_EVENT_DTYPE,
    SIGNAL_DTYPE,
    EngineStatus,
    EventCheck,
    EventKind,
    Flags,
    Side,
    SignalFlags,
    StatusCode,
    TsResolution,
    book_top,
    decimal_to_e8,
    heartbeat,
    make_flags,
    status,
    trade,
)


def native_replay_path() -> Path:
    """Path of the native `flowtell-replay` executable shipped in the wheel."""
    return Path(__file__).resolve().parent / "bin" / "flowtell-replay"


__all__ = [
    "__version__",
    "MARKET_EVENT_SCHEMA_VERSION",
    "MARKET_EVENT_DTYPE",
    "SIGNAL_DTYPE",
    "Engine",
    "EngineConfig",
    "EngineStatus",
    "EventCheck",
    "EventKind",
    "Flags",
    "FtevWriter",
    "RunResult",
    "Side",
    "SignalFlags",
    "StatusCode",
    "TsResolution",
    "book_top",
    "decimal_to_e8",
    "heartbeat",
    "make_flags",
    "native_replay_path",
    "open_ftev",
    "read_header",
    "recover_ftev",
    "status",
    "trade",
    "validate_events",
    "write_ftev",
]

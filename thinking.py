"""Optional agy conversation DB sidechannel for live thinking/reasoning deltas.

Read-only, short-lived SQLite connections. Capture the step boundary BEFORE
submitting a request; never infer a turn boundary from the first poll after
submission.

Adapted from neerazz/hermes-antigravity-oauth (MIT) and extended for persistent
multi-conversation homes so baseline capture stays O(1) regardless of how many
conversation databases accumulate on disk.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import sqlite3
from pathlib import Path

logger = logging.getLogger(__name__)
MAX_PAYLOAD = 2 * 1024 * 1024
MAX_FIELDS = 8192
MAX_STEPS = 256
_SMALL_DIR_SNAPSHOT_LIMIT = 16
_CONVERSATION_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,128}")
_TRUTHY = frozenset({"1", "true", "yes", "on"})


def is_thinking_disabled() -> bool:
    for var in ("HERMES_ANTIGRAVITY_DISABLE_THINKING", "ANTIGRAVITY_DISABLE_THINKING"):
        val = os.environ.get(var, "").strip().lower()
        if val in _TRUTHY:
            return True
    return False


def _varint(data: bytes, pos: int) -> tuple[int, int]:
    value = 0
    for shift in range(0, 70, 7):
        if pos >= len(data):
            raise ValueError("truncated varint")
        byte = data[pos]
        pos += 1
        if shift == 63 and byte > 1:
            raise ValueError("overflow varint")
        value |= (byte & 127) << shift
        if byte < 128:
            return value, pos
    raise ValueError("overflow varint")


def _fields(data: bytes):
    pos = 0
    count = 0
    while pos < len(data):
        count += 1
        if count > MAX_FIELDS:
            raise ValueError("field limit")
        tag, pos = _varint(data, pos)
        field, wire = tag >> 3, tag & 7
        if not 0 < field < (1 << 29):
            raise ValueError("invalid field")
        if wire == 0:
            value, pos = _varint(data, pos)
        elif wire in (1, 2, 5):
            if wire == 2:
                size, pos = _varint(data, pos)
            else:
                size = 8 if wire == 1 else 4
            end = pos + size
            if end > len(data):
                raise ValueError("truncated field")
            value = data[pos:end]
            pos = end
        else:
            raise ValueError("unsupported wire")
        yield field, wire, value


def decode_thinking(payload: bytes) -> str:
    """Decode only planner field 20 -> RawThinking 16 (preferred) / Thinking 3."""
    if not isinstance(payload, bytes) or len(payload) > MAX_PAYLOAD:
        raise ValueError("payload limit/type")
    text = raw = ""
    for field, wire, value in _fields(payload):
        if field != 20:
            continue
        if wire != 2 or not isinstance(value, bytes):
            raise ValueError("planner wire")
        for inner, inner_wire, inner_value in _fields(value):
            if inner not in (3, 16):
                continue
            if inner_wire != 2 or not isinstance(inner_value, bytes):
                raise ValueError("thinking wire")
            decoded = inner_value.decode("utf-8", errors="strict")
            if inner == 16:
                raw = decoded
            else:
                text = decoded
    return raw or text


def _connect(path: Path):
    return contextlib.closing(
        sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True, timeout=0.05)
    )


def _read_max_idx(path: Path) -> int:
    with _connect(path) as connection:
        row = connection.execute("SELECT MAX(idx) FROM steps").fetchone()
    return int(row[0]) if row and row[0] is not None else -1


class ThinkingReader:
    """One request's snapshot and append-only reasoning deltas; no held handles.

    Replacement/shrink cannot retract already-rendered OpenAI deltas. Suppress
    that step for the rest of the request instead of replaying a replacement or
    duplicating history. Other steps can continue. No thinking text is logged.
    """

    def __init__(self, gemini_dir: Path | str | None):
        self.directory = Path(gemini_dir) / "conversations" if gemini_dir else None
        self.baselines: dict[str, int] = {}
        self._unbaselined_existing: set[str] = set()
        self.seen: dict[tuple[str, int], str] = {}
        self.suppressed: set[tuple[str, int]] = set()
        self.diagnostics: set[str] = set()
        self.closed = False

    def _diagnose(self, kind: str) -> None:
        if kind not in self.diagnostics and len(self.diagnostics) < 4:
            self.diagnostics.add(kind)
            logger.debug("Antigravity optional thinking unavailable/update suppressed (%s)", kind)

    @classmethod
    def before_request(
        cls,
        gemini_dir: Path | str | None,
        *,
        conversation_id: str | None = None,
    ) -> "ThinkingReader":
        reader = cls(gemini_dir)
        if reader.directory is None or is_thinking_disabled():
            reader.closed = True
            return reader
        try:
            if conversation_id and _CONVERSATION_ID_RE.fullmatch(conversation_id):
                # Known resumed conversation: snapshot only this single DB (O(1)).
                db_path = reader.directory / f"{conversation_id}.db"
                if db_path.is_file():
                    reader.baselines[conversation_id] = _read_max_idx(db_path)
                else:
                    reader.baselines[conversation_id] = -1
                return reader

            if not reader.directory.is_dir():
                return reader

            paths = list(reader.directory.glob("*.db"))
            if len(paths) <= _SMALL_DIR_SNAPSHOT_LIMIT:
                for path in paths:
                    reader.baselines[path.stem] = _read_max_idx(path)
            else:
                # Persistent home with many conversations: avoid opening every DB.
                # New conversations created after this point will not be in this set
                # and start cleanly from baseline -1; pre-existing ones without an
                # explicit conversation_id are skipped so prior-turn thinking never leaks.
                reader._unbaselined_existing = {path.stem for path in paths}
        except (OSError, sqlite3.Error, ValueError):
            # A failed baseline must NOT later turn an existing DB into a new
            # conversation and expose previous-turn reasoning.
            reader.closed = True
            reader._diagnose("baseline")
        return reader

    def close(self) -> None:
        self.closed = True
        self.seen.clear()
        self.suppressed.clear()

    def poll(self, conversation_id: str | None) -> list[str]:
        if (
            self.closed
            or self.directory is None
            or not isinstance(conversation_id, str)
            or not _CONVERSATION_ID_RE.fullmatch(conversation_id)
        ):
            return []
        if conversation_id in self._unbaselined_existing:
            self._diagnose("unbaselined-existing")
            return []
        path = self.directory / f"{conversation_id}.db"
        if not path.is_file():
            return []
        try:
            with _connect(path) as connection:
                # Bound allocation before retrieving arbitrary blobs. Query
                # only current-turn planner steps, in their stable order.
                rows = connection.execute(
                    "SELECT idx, CASE WHEN length(step_payload)<=? THEN step_payload ELSE NULL END "
                    "FROM steps WHERE step_type=15 AND idx>? ORDER BY idx LIMIT ?",
                    (MAX_PAYLOAD, self.baselines.get(conversation_id, -1), MAX_STEPS + 1),
                ).fetchall()
            if len(rows) > MAX_STEPS:
                self._diagnose("step limit")
                self.close()
                return []
        except (OSError, sqlite3.Error):
            self._diagnose("read/schema")
            return []
        deltas: list[str] = []
        for idx, payload in rows:
            key = (conversation_id, idx)
            if key in self.suppressed:
                continue
            if payload is None:
                self._diagnose("payload/schema")
                continue
            try:
                text = decode_thinking(payload)
            except (ValueError, UnicodeError):
                self._diagnose("payload/schema")
                continue
            previous = self.seen.get(key, "")
            if not text.startswith(previous):
                self.suppressed.add(key)
                self._diagnose("replacement")
                continue
            self.seen[key] = text
            if len(text) > len(previous):
                deltas.append(text[len(previous):])
        return deltas

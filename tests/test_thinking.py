"""Tests for live thinking streaming (SQLite sidechannel + native passthrough) and 420/429 detection."""

from __future__ import annotations

import io
import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from process import _check_early_quota_error
from stream import AntigravityStream, collect_stream_completion
from thinking import ThinkingReader, decode_thinking


def _encode_varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _encode_len_field(field_num: int, data: bytes) -> bytes:
    tag = (field_num << 3) | 2
    return _encode_varint(tag) + _encode_varint(len(data)) + data


def _make_planner_payload(*, thinking: str = "", raw_thinking: str = "") -> bytes:
    inner = b""
    if thinking:
        inner += _encode_len_field(3, thinking.encode("utf-8"))
    if raw_thinking:
        inner += _encode_len_field(16, raw_thinking.encode("utf-8"))
    return _encode_len_field(20, inner)


def _create_conv_db(path: Path, steps: list[tuple[int, int, bytes]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS steps (idx integer, step_type integer NOT NULL DEFAULT 0, step_payload blob)"
        )
        for idx, step_type, payload in steps:
            conn.execute(
                "INSERT INTO steps (idx, step_type, step_payload) VALUES (?, ?, ?)",
                (idx, step_type, payload),
            )
        conn.commit()
    finally:
        conn.close()


def test_decode_thinking_prefers_raw_thinking():
    payload = _make_planner_payload(thinking="summary", raw_thinking="full raw thought")
    assert decode_thinking(payload) == "full raw thought"


def test_decode_thinking_falls_back_to_thinking_field_3():
    payload = _make_planner_payload(thinking="only field 3")
    assert decode_thinking(payload) == "only field 3"


def test_thinking_reader_resumed_conversation_ignores_prior_turns(tmp_path: Path):
    conv_dir = tmp_path / "conversations"
    db_path = conv_dir / "conv-resume.db"
    _create_conv_db(
        db_path,
        [
            (1, 15, _make_planner_payload(raw_thinking="old turn thought")),
            (2, 14, b""),
        ],
    )
    reader = ThinkingReader.before_request(tmp_path, conversation_id="conv-resume")
    assert reader.poll("conv-resume") == []

    # New step written during the current turn
    _create_conv_db(
        db_path,
        [(3, 15, _make_planner_payload(raw_thinking="part 1 "))],
    )
    assert reader.poll("conv-resume") == ["part 1 "]
    assert reader.poll("conv-resume") == []

    # Same step grows append-only
    conn = sqlite3.connect(db_path)
    conn.execute(
        "UPDATE steps SET step_payload=? WHERE idx=3",
        (_make_planner_payload(raw_thinking="part 1 part 2"),),
    )
    conn.commit()
    conn.close()
    assert reader.poll("conv-resume") == ["part 2"]


def test_thinking_reader_scales_past_128_persistent_conversations(tmp_path: Path):
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir(parents=True)
    # Create 150 pre-existing conversation DB files (more than neerazz's 128 cap)
    for i in range(150):
        (conv_dir / f"existing-{i}.db").write_bytes(b"")

    # 1) Resumed conversation with explicit conversation_id snapshots only its own DB
    target_db = conv_dir / "existing-42.db"
    _create_conv_db(target_db, [(5, 15, _make_planner_payload(raw_thinking="old"))])
    reader_resume = ThinkingReader.before_request(tmp_path, conversation_id="existing-42")
    assert not reader_resume.closed
    assert reader_resume.poll("existing-42") == []
    _create_conv_db(target_db, [(6, 15, _make_planner_payload(raw_thinking="new thought"))])
    assert reader_resume.poll("existing-42") == ["new thought"]

    # 2) Fresh conversation (no conversation_id) does not open 150 DBs, streams new DB cleanly,
    #    and refuses to leak prior thinking from pre-existing unbaselined DBs
    reader_fresh = ThinkingReader.before_request(tmp_path)
    assert not reader_fresh.closed
    assert reader_fresh.poll("existing-42") == []  # suppressed, never leaks

    new_db = conv_dir / "brand-new-uuid.db"
    _create_conv_db(new_db, [(1, 15, _make_planner_payload(raw_thinking="fresh thinking"))])
    assert reader_fresh.poll("brand-new-uuid") == ["fresh thinking"]


def test_thinking_reader_disabled_via_env(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HERMES_ANTIGRAVITY_DISABLE_THINKING", "1")
    reader = ThinkingReader.before_request(tmp_path, conversation_id="abc")
    assert reader.closed
    assert reader.poll("abc") == []


class _FakeProc:
    def __init__(self, stdout, poll_val=None):
        self.stdout = stdout
        self._poll_val = poll_val
        self.pid = None
        self.returncode = 0

    def poll(self):
        return self._poll_val

    def wait(self, timeout=None):
        return 0


def test_stream_emits_live_thinking_while_stdout_is_silent(tmp_path: Path):
    conv_id = "live-conv-1"
    db_path = tmp_path / "conversations" / f"{conv_id}.db"
    reader = ThinkingReader.before_request(tmp_path)

    # Simulate agy emitting init, then thinking silently for ~250ms, then text + result
    r_fd, w_fd = os.pipe()
    r_file = os.fdopen(r_fd, "r", encoding="utf-8")
    w_file = os.fdopen(w_fd, "w", encoding="utf-8")

    def _fake_agy():
        w_file.write(json.dumps({"event": "init", "conversation_id": conv_id}) + "\n")
        w_file.flush()
        time.sleep(0.05)
        _create_conv_db(db_path, [(1, 15, _make_planner_payload(raw_thinking="Thinking step 1..."))])
        time.sleep(0.25)
        w_file.write(
            json.dumps({"event": "step_update", "step_update": {"text_delta": "Final answer"}}) + "\n"
        )
        w_file.write(
            json.dumps({"event": "result", "result": {"status": "SUCCESS", "usage": {"input_tokens": 10, "output_tokens": 5}}}) + "\n"
        )
        w_file.flush()
        w_file.close()

    writer_thread = threading.Thread(target=_fake_agy, daemon=True)
    writer_thread.start()

    proc = _FakeProc(r_file, poll_val=None)
    client = SimpleNamespace(_isolated_gemini_dir=None, _cancelled=False, _terminate_process=lambda p: None, _active_processes=set(), _lock=threading.RLock())
    stream = AntigravityStream(
        proc=proc,
        client=client,
        model="gemini-4-neon-medium",
        timeout=5.0,
        is_worker=False,
        thinking_reader=reader,
    )
    chunks = list(stream)
    writer_thread.join(timeout=2.0)
    r_file.close()

    reasoning_chunks = [c.choices[0].delta.reasoning_content for c in chunks if c.choices and c.choices[0].delta.reasoning_content]
    content_chunks = [c.choices[0].delta.content for c in chunks if c.choices and c.choices[0].delta.content]
    assert reasoning_chunks == ["Thinking step 1..."]
    assert content_chunks == ["Final answer"]
    # Visible reply_content_parts (for persist.py fingerprinting) must exclude reasoning
    assert stream.reply_content_parts == ["Final answer"]


def test_native_thinking_delta_closes_db_sidechannel(tmp_path: Path):
    reader = ThinkingReader.before_request(tmp_path)
    lines = [
        json.dumps({"event": "init", "conversation_id": "c1"}) + "\n",
        json.dumps({"event": "step_update", "step_update": {"thinking_delta": "native thought"}}) + "\n",
        json.dumps({"event": "step_update", "step_update": {"text_delta": "ok"}}) + "\n",
        json.dumps({"event": "result", "result": {"status": "SUCCESS"}}) + "\n",
    ]
    proc = _FakeProc(io.StringIO("".join(lines)), poll_val=0)
    client = SimpleNamespace(_isolated_gemini_dir=None, _cancelled=False, _terminate_process=lambda p: None, _active_processes=set(), _lock=threading.RLock())
    stream = AntigravityStream(
        proc=proc,
        client=client,
        model="gemini-4-neon-medium",
        timeout=5.0,
        is_worker=False,
        thinking_reader=reader,
    )
    completion = collect_stream_completion(stream)
    assert reader.closed
    assert completion.choices[0].message.reasoning_content == "native thought"
    assert completion.choices[0].message.content == "ok"


def test_early_quota_error_detects_420_and_429(tmp_path: Path):
    log_dir = tmp_path / "log"
    log_dir.mkdir()
    log_file = log_dir / "cli-1234.log"

    log_file.write_text("2026-12-04 ERROR HTTP 420 Enhance Your Calm: rate limited\n", encoding="utf-8")
    err = _check_early_quota_error(tmp_path, min_mtime=time.time() - 5.0)
    assert err is not None and "420" in err

    log_file.write_text("2026-12-04 ERROR HTTP 429 Too Many Requests\n", encoding="utf-8")
    err = _check_early_quota_error(tmp_path, min_mtime=time.time() - 5.0)
    assert err is not None and "429" in err


def test_hallucinated_tool_result_aborts_turn_early_and_preserves_valid_calls():
    call_json = json.dumps({
        "id": "call_1",
        "type": "function",
        "function": {"name": "terminal", "arguments": "{\"command\": \"echo hi\"}"},
    })
    r_fd, w_fd = os.pipe()
    r_file = os.fdopen(r_fd, "r", encoding="utf-8")
    w_file = os.fdopen(w_fd, "w", encoding="utf-8")

    # Simulate agy emitting a valid tool call and then hallucinating a fake Tool Result
    # while keeping stdout open (as if still generating 100KB of fake results).
    def _fake_runaway():
        w_file.write(json.dumps({"event": "init", "conversation_id": "c-runaway"}) + "\n")
        w_file.write(json.dumps({"event": "step_update", "step_update": {"text_delta": f"<tool_call>{call_json}</tool_call>\n\n"}}) + "\n")
        w_file.write(json.dumps({"event": "step_update", "step_update": {"text_delta": "Tool Result (call_1): fake output..."}}) + "\n")
        w_file.flush()
        # Stay open briefly; stream must abort immediately without waiting for EOF.
        time.sleep(2.0)
        try:
            w_file.close()
        except OSError:
            pass

    t = threading.Thread(target=_fake_runaway, daemon=True)
    t.start()

    terminated = []
    committed = []
    history_updated = []
    proc = _FakeProc(r_file, poll_val=None)
    client = SimpleNamespace(
        _isolated_gemini_dir=None,
        _cancelled=False,
        _worker_proc=proc,
        _terminate_process=lambda p: terminated.append(p),
        _terminate_worker=lambda: terminated.append(proc),
        _note_worker_activity=lambda p: None,
        _set_worker_conversation_id=lambda cid: None,
        _on_worker_turn_success=lambda *a: committed.append(a),
        _update_worker_history=lambda m: history_updated.append(m),
        _active_processes=set(),
        _lock=threading.RLock(),
    )
    stream = AntigravityStream(
        proc=proc,
        client=client,
        model="gemini-4-neon-medium",
        timeout=5.0,
        tools=[{"type": "function", "function": {"name": "terminal"}}],
        is_worker=True,
    )
    t0 = time.monotonic()
    completion = collect_stream_completion(stream)
    elapsed = time.monotonic() - t0
    r_file.close()

    assert elapsed < 1.5, f"Expected immediate early-abort, took {elapsed:.2f}s"
    assert completion.choices[0].finish_reason == "tool_calls"
    assert len(completion.choices[0].message.tool_calls) == 1
    assert completion.choices[0].message.tool_calls[0].function.name == "terminal"
    # Worker must be terminated and NOT committed/advanced so the hallucinated tail never enters history
    assert terminated, "Expected worker process to be terminated on early-abort"
    assert not committed, "Aborted turn must not commit persistent state"
    assert not history_updated, "Aborted turn must not update worker history"


def test_parallel_tool_calls_with_whitespace_do_not_trigger_early_abort():
    c1 = json.dumps({"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}})
    c2 = json.dumps({"id": "call_2", "type": "function", "function": {"name": "read_file", "arguments": "{}"}})
    lines = [
        json.dumps({"event": "init", "conversation_id": "c-par"}) + "\n",
        json.dumps({"event": "step_update", "step_update": {"text_delta": f"<tool_call>{c1}</tool_call>\n\n<tool_call>{c2}</tool_call>\n"}}) + "\n",
        json.dumps({"event": "result", "result": {"status": "SUCCESS"}}) + "\n",
    ]
    proc = _FakeProc(io.StringIO("".join(lines)), poll_val=0)
    client = SimpleNamespace(_isolated_gemini_dir=None, _cancelled=False, _terminate_process=lambda p: None, _active_processes=set(), _lock=threading.RLock())
    stream = AntigravityStream(
        proc=proc,
        client=client,
        model="gemini-4-neon-medium",
        timeout=5.0,
        tools=[{"type": "function", "function": {"name": "read_file"}}],
        is_worker=False,
    )
    completion = collect_stream_completion(stream)
    assert completion.choices[0].finish_reason == "tool_calls"
    assert len(completion.choices[0].message.tool_calls) == 2


def test_trailing_prose_after_tool_calls_keeps_the_turn_alive():
    # 400 chars of ordinary trailing prose after a valid tool call is dropped
    # (the tool calls are what matters), but must not abort the turn and
    # invalidate the persistent conversation: only a fake Tool Result or
    # multi-kilobyte rambling justifies that.
    call_json = json.dumps({
        "id": "call_1",
        "type": "function",
        "function": {"name": "terminal", "arguments": "{\"command\": \"echo hi\"}"},
    })
    prose = "Next I will inspect the file and then run the test suite. " * 8
    lines = [
        json.dumps({"event": "init", "conversation_id": "c-prose"}) + "\n",
        json.dumps({"event": "step_update", "step_update": {
            "text_delta": f"<tool_call>{call_json}</tool_call>\n\n{prose}"}}) + "\n",
        json.dumps({"event": "result", "result": {
            "status": "SUCCESS",
            "usage": {"input_tokens": 80, "output_tokens": 50, "total_tokens": 130}}}) + "\n",
    ]
    proc = _FakeProc(io.StringIO("".join(lines)), poll_val=0)
    committed = []
    terminated = []
    client = SimpleNamespace(
        _isolated_gemini_dir=None,
        _cancelled=False,
        _worker_proc=proc,
        _terminate_process=lambda p: terminated.append(p),
        _terminate_worker=lambda: terminated.append(proc),
        _note_worker_activity=lambda p: None,
        _set_worker_conversation_id=lambda cid: None,
        _on_worker_turn_success=lambda *a: committed.append(a),
        _update_worker_history=lambda m: None,
        _active_processes=set(),
        _lock=threading.RLock(),
    )
    stream = AntigravityStream(
        proc=proc,
        client=client,
        model="gemini-4-neon-medium",
        timeout=5.0,
        tools=[{"type": "function", "function": {"name": "terminal"}}],
        is_worker=True,
    )
    completion = collect_stream_completion(stream)
    assert completion.choices[0].finish_reason == "tool_calls"
    assert len(completion.choices[0].message.tool_calls) == 1
    assert committed, "the turn must commit the persistent conversation"
    assert not terminated


def test_hallucination_tail_threshold_is_multi_kilobyte():
    from stream import _is_hallucinated_tool_tail

    assert not _is_hallucinated_tool_tail("x" * 400)
    assert not _is_hallucinated_tool_tail("x" * 4095)
    assert _is_hallucinated_tool_tail("x" * 4096)
    assert _is_hallucinated_tool_tail("Tool Result (call_1): fake output")
    assert _is_hallucinated_tool_tail("", total_chars=5000) is False
    assert _is_hallucinated_tool_tail("x", total_chars=5000)


def test_thinking_flushes_before_first_text_and_closes_to_prevent_interleaving(tmp_path: Path):
    conv_id = "flush-conv"
    db_path = tmp_path / "conversations" / f"{conv_id}.db"
    reader = ThinkingReader.before_request(tmp_path)
    # Pre-populate DB immediately (simulating thinking finishing within <100ms before text_delta)
    _create_conv_db(db_path, [(1, 15, _make_planner_payload(raw_thinking="Fast thought"))])

    lines = [
        json.dumps({"event": "init", "conversation_id": conv_id}) + "\n",
        json.dumps({"event": "step_update", "step_update": {"text_delta": "Hello"}}) + "\n",
        json.dumps({"event": "result", "result": {"status": "SUCCESS"}}) + "\n",
    ]
    proc = _FakeProc(io.StringIO("".join(lines)), poll_val=0)
    client = SimpleNamespace(_isolated_gemini_dir=None, _cancelled=False, _terminate_process=lambda p: None, _active_processes=set(), _lock=threading.RLock())
    stream = AntigravityStream(
        proc=proc,
        client=client,
        model="gemini-4-neon-medium",
        timeout=5.0,
        is_worker=False,
        thinking_reader=reader,
    )
    chunks = list(stream)
    kinds = []
    for c in chunks:
        for ch in c.choices:
            if ch.delta.reasoning_content:
                kinds.append(("reason", ch.delta.reasoning_content))
            if ch.delta.content:
                kinds.append(("content", ch.delta.content))
    assert kinds == [("reason", "Fast thought"), ("content", "Hello")]
    assert reader.closed


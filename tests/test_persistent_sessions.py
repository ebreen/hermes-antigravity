"""Persistent agy conversations through AntigravityClient (session.py).

A scripted fake agy stands in for the CLI: it answers the init handshake on
the first stdin write, acknowledges context-only parts with ACK, answers real
turns with per-step usage, and records every message it received.
"""

import json
import os
import queue
import sys
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

plugin_dir = Path(__file__).resolve().parent.parent
if str(plugin_dir) not in sys.path:
    sys.path.insert(0, str(plugin_dir))

import models  # noqa: E402
import persist  # noqa: E402
import session  # noqa: E402
import stream as stream_mod  # noqa: E402
from client import AntigravityClient  # noqa: E402
from persist import PersistStore, scope_key  # noqa: E402

MODEL = "gemini-3.8-flash-high"
SCOPE = "session-abc"
TOOLS = [{"type": "function", "function": {"name": "terminal", "parameters": {"type": "object"}}}]


class _Stdin:
    def __init__(self, proc):
        self.proc = proc

    def write(self, data):
        for line in data.splitlines():
            if line.strip():
                self.proc.on_message(json.loads(line)["message"]["content"])

    def flush(self):
        pass

    def close(self):
        pass


class _Stdout:
    def __init__(self):
        self.lines = queue.Queue()

    def readline(self):
        try:
            return self.lines.get(timeout=0.05)
        except queue.Empty:
            return ""

    def close(self):
        pass


class FakeAgy:
    """One fake agy process. ``world`` holds shared conversation state."""

    def __init__(self, world, cmd):
        self.world = world
        self.cmd = cmd
        self.pid = 4242
        self.returncode = None
        self.stdin = _Stdin(self)
        self.stdout = _Stdout()
        self.stderr = None
        self.received = []
        self.cumulative = {}
        self.first = True
        resume = cmd[cmd.index("--conversation") + 1] if "--conversation" in cmd else None
        if resume is not None and resume in world.conversations and not world.lose_conversations:
            self.conversation = resume
        else:
            self.conversation = str(uuid.uuid4())
            world.conversations[self.conversation] = []
            conv_dir = world.gemini_dir / "conversations"
            conv_dir.mkdir(parents=True, exist_ok=True)
            (conv_dir / f"{self.conversation}.db").write_text("db")
        world.procs.append(self)

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        return self.returncode or 0

    def kill(self):
        self.returncode = -9

    terminate = kill

    def _emit(self, event):
        self.stdout.lines.put(json.dumps(event) + "\n")

    def on_message(self, content):
        self.received.append(content)
        self.world.conversations[self.conversation].append(content)
        if self.first:
            self.first = False
            self._emit({"event": "init", "conversation_id": self.conversation,
                        "init": {"model": "m"}})
        seed = content.startswith("[CONTEXT ONLY")
        if seed:
            reply = self.world.seed_reply
            if self.world.seed_tool:
                self._emit({"event": "step_update", "step_update": {
                    "conversation_id": self.conversation, "step_type": "tool", "tool": "run_command"}})
        else:
            reply = self.world.next_reply()
        n = len(self.world.conversations[self.conversation])
        usage = {"input_tokens": 100 * n, "output_tokens": 7, "cache_read_tokens": 1000 * n}
        if self.world.real_usage and not seed:
            usage = dict(self.world.real_usage)
        # A list is one turn that runs several model steps, one text each.
        steps = reply if isinstance(reply, list) else [reply]
        reply = "".join(steps)
        for text in steps:
            step = {"conversation_id": self.conversation, "step_type": "agent_response",
                    "text_delta": text}
            if not self.world.no_step_usage:
                step["usage"] = usage
            self._emit({"event": "step_update", "step_update": step})
        # result.usage accumulates over the process lifetime, as agy's does.
        for field, value in usage.items():
            self.cumulative[field] = self.cumulative.get(field, 0) + value
        self._emit({"event": "result", "result": {
            "conversation_id": self.conversation,
            "status": self.world.seed_status if seed else "SUCCESS", "response": reply,
            "usage": dict(self.cumulative)}})


class World:
    def __init__(self, gemini_dir):
        self.gemini_dir = gemini_dir
        self.conversations = {}
        self.procs = []
        self.replies = []
        self.seed_reply = "ACK"
        self.seed_status = "SUCCESS"
        self.seed_tool = False
        self.lose_conversations = False
        self.no_step_usage = False
        # Step usage for real (non-seed) turns, to give agy's conversation a
        # chosen size; None keeps the per-message default.
        self.real_usage = None

    def next_reply(self):
        return self.replies.pop(0) if self.replies else f"reply {len(self.procs)}"

    @property
    def workers(self):
        """agy conversation processes (not ``agy models`` catalog lookups)."""
        return [p for p in self.procs if "stream-json" in p.cmd]

    def popen(self, cmd, **kwargs):
        return FakeAgy(self, cmd)


def _hermes_redacts():
    try:
        from agent.redact import redact_sensitive_text
    except Exception:
        return False
    return redact_sensitive_text("`ROMA_API_KEY=...` x") == "`ROMA_API_KEY=*** x"


def _hermes_splits_batches():
    try:
        from agent.tool_call_batches import expand_local_tool_batches  # noqa: F401
        from agent.transports.types import ToolCall  # noqa: F401
    except Exception:
        return False
    return True


def _fake_setup_home(cwd):
    home = Path(cwd) / "home"
    gemini = home / ".gemini" / "antigravity-cli"
    gemini.mkdir(parents=True, exist_ok=True)
    return home, gemini


class PersistentSessionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name) / "persist"
        self.store = PersistStore(root)
        self.world = World(self.store.gemini_dir)
        patches = [
            patch.dict(os.environ, {"ANTIGRAVITY_PERSIST_DIR": str(root),
                                    "ANTIGRAVITY_WORKER_IDLE_SECONDS": "0"}),
            patch("client.is_authenticated", return_value=True),
            patch("client.resolve_agy_command", return_value="agy"),
            patch("process.resolve_real_token_path", return_value=None),
            patch("process._link_macos_keychains"),
            patch("process.setup_isolated_home", side_effect=_fake_setup_home),
            patch("session.sync_isolated_token"),
            patch("session.start_stderr_drainer"),
            patch("session.register_tracked_process"),
            patch("session.terminate_process", side_effect=lambda p: p.kill()),
            patch("session.subprocess.Popen", side_effect=self.world.popen),
            # A fresh model catalog: no test spawns ``agy models`` (through
            # the patched Popen) depending on which test filled the cache.
            patch.object(models, "_catalog_cache", (float("inf"), {})),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(session._REGISTRY.clear)
        self.key = scope_key(SCOPE)

    def _client(self):
        cwd = tempfile.TemporaryDirectory(prefix="hermes_agy_test_")
        self.addCleanup(cwd.cleanup)
        with patch("client.setup_isolated_home", side_effect=_fake_setup_home):
            client = AntigravityClient(cwd=cwd.name)
        self.addCleanup(client.close)
        return client

    def _create(self, client, messages, *, origin="assistant_tool", scope=SCOPE, stream=False,
                tools=TOOLS, model=MODEL, effort=None):
        kwargs = {"model": model, "messages": messages, "tools": tools, "stream": stream}
        if effort:
            kwargs["reasoning_effort"] = effort
        if scope is not None:
            kwargs["_agy_cache_scope"] = scope
            kwargs["_agy_write_origin"] = origin
        return client.chat.completions.create(**kwargs)

    def _record(self):
        return self.store.load(self.key)

    @staticmethod
    def _reply(completion):
        msg = completion.choices[0].message
        out = {"role": "assistant", "content": msg.content}
        if msg.tool_calls:
            out["tool_calls"] = [{"id": tc.id, "type": "function",
                                  "function": {"name": tc.function.name,
                                               "arguments": tc.function.arguments}}
                                 for tc in msg.tool_calls]
        return out

    def _two_turns(self, client):
        m1 = [{"role": "system", "content": "sys"}, {"role": "user", "content": "first question"}]
        c1 = self._create(client, m1)
        m2 = m1 + [self._reply(c1), {"role": "user", "content": "second question"}]
        c2 = self._create(client, m2)
        return m2, c2

    # -- resume and refresh ------------------------------------------------
    def test_first_turn_refreshes_then_resume_sends_only_new_messages(self):
        client = self._client()
        m2, c2 = self._two_turns(client)
        self.assertEqual(len(self.world.procs), 1, "second turn reuses the live worker")
        received = self.world.procs[0].received
        self.assertEqual(len(received), 2)
        self.assertIn("second question", received[1])
        self.assertNotIn("first question", received[1])
        self.assertNotIn("reply 1", received[1], "the last reply is not re-sent")
        record = self._record()
        self.assertEqual(record["agy_conversation_id"], self.world.procs[0].conversation)
        self.assertEqual(record["last_reply_fp"], persist.reply_fingerprint(self._reply(c2)))
        self.assertFalse(record["needs_refresh"])
        self.assertEqual(os.stat(self.store.record_path(self.key)).st_mode & 0o777, 0o600)

    def test_recreated_client_resumes_after_worker_exit_with_conversation_flag(self):
        client = self._client()
        m1 = [{"role": "user", "content": "plant the fact"}]
        c1 = self._create(client, m1)
        self.world.procs[0].kill()  # process gone (idle reap, crash, restart)
        session._REGISTRY.clear()
        m2 = m1 + [self._reply(c1), {"role": "user", "content": "recall it"}]
        c2 = self._create(self._client(), m2)
        self.assertEqual(len(self.world.procs), 2)
        second = self.world.procs[1]
        self.assertIn("--conversation", second.cmd)
        self.assertEqual(second.conversation, self.world.procs[0].conversation)
        self.assertEqual(len(second.received), 1)
        self.assertIn("recall it", second.received[0])
        usage = c2.usage
        # Hermes is told the size of its own request; agy's conversation size
        # (this step's context, which includes the planted turn, not a
        # per-process counter) stays in the record for the refresh decision.
        self.assertEqual((usage.prompt_tokens, usage.completion_tokens),
                         (persist.hermes_request_tokens(m2, TOOLS, None), 7))
        self.assertEqual(self._record()["agy_size_tokens"], 200 + 2000)

    def test_turns_log_refresh_then_resume_with_cache_hit_and_gap(self):
        client = self._client()
        with self.assertLogs(level="INFO") as logs:
            self._two_turns(client)
        lines = [r.getMessage() for r in logs.records
                 if r.getMessage().startswith("Antigravity turn cache:")]
        self.assertEqual(len(lines), 2)
        fields = [dict(p.split("=", 1) for p in line.split(": ", 1)[1].split()) for line in lines]
        self.assertEqual([f["kind"] for f in fields], ["refresh", "resume"])
        self.assertEqual({f["conv"] for f in fields}, {f"persist:{self.key}"[:20]})
        # The fake agy's second message: input 200, cache reads 2000.
        self.assertEqual((fields[1]["input"], fields[1]["cache_read"], fields[1]["hit"]),
                         ("200", "2000", "90.9%"))
        self.assertTrue(fields[1]["gap"].endswith("s"))

    def test_resume_in_a_new_process_takes_the_gap_from_the_record(self):
        client = self._client()
        m1 = [{"role": "user", "content": "plant"}]
        c1 = self._create(client, m1)
        record = self._record()
        assert record is not None
        record["updated_at"] -= 95.0  # the previous turn ended 95s ago
        self.store.save(record)
        self.world.procs[0].kill()
        session._REGISTRY.clear()
        stream_mod._TURN_ENDS.clear()  # as in a fresh Hermes process
        m2 = m1 + [self._reply(c1), {"role": "user", "content": "recall"}]
        with self.assertLogs(level="INFO") as logs:
            self._create(self._client(), m2)
        line = [r.getMessage() for r in logs.records
                if r.getMessage().startswith("Antigravity turn cache:")][-1]
        self.assertIn("kind=resume", line)
        gap = float(line.split("gap=", 1)[1].split("s", 1)[0])
        self.assertGreaterEqual(gap, 95.0)
        self.assertLess(gap, 120.0)

    def test_resume_rejected_when_conversation_not_found_refreshes(self):
        client = self._client()
        m1 = [{"role": "user", "content": "plant"}]
        c1 = self._create(client, m1)
        old = self.world.procs[0].conversation
        self.world.procs[0].kill()
        session._REGISTRY.clear()
        self.world.lose_conversations = True  # agy opens a different conversation
        m2 = m1 + [self._reply(c1), {"role": "user", "content": "recall"}]
        self._create(self._client(), m2)
        refreshed = self.world.procs[-1]
        self.assertNotIn("--conversation", refreshed.cmd)
        self.assertIn("plant", refreshed.received[0], "refresh re-sends the history")
        record = self._record()
        self.assertEqual(record["agy_conversation_id"], refreshed.conversation)
        conv_dir = self.store.gemini_dir / "conversations"
        self.assertFalse((conv_dir / f"{old}.db").exists(), "old conversation deleted after commit")
        self.assertFalse((conv_dir / f"{self.world.procs[1].conversation}.db").exists(),
                         "the wrongly opened conversation is discarded")

    def test_each_record_trigger_forces_a_refresh(self):
        triggers = {
            "model changed": lambda r: r.update(model="other"),
            "tools changed": lambda r: r.update(tools_hash="x"),
            "size": lambda r: r.update(agy_size_tokens=persist.REFRESH_SIZE_TOKENS + 1),
            "needs refresh": lambda r: r.update(needs_refresh=True),
            "fingerprint": lambda r: r.update(last_reply_fp="0" * 64, last_reply_stored_fp="0" * 64),
        }
        for name, mutate in triggers.items():
            with self.subTest(name):
                session._REGISTRY.clear()
                self.world.procs.clear()
                client = self._client()
                m1 = [{"role": "user", "content": f"q-{name}"}]
                c1 = self._create(client, m1)
                record = self._record()
                mutate(record)
                self.store.save(record)
                m2 = m1 + [self._reply(c1), {"role": "user", "content": "next"}]
                self._create(client, m2)
                self.assertEqual(len(self.world.procs), 2)
                self.assertNotIn("--conversation", self.world.procs[1].cmd)
                self.assertIn(f"q-{name}", self.world.procs[1].received[0])

    # -- the reply as Hermes stores it -------------------------------------
    # Hermes rewrites a reply before it enters its history; the next request
    # carries that version. Observed live (Chief, 2026-11-21): each of these
    # refreshed a healthy conversation with "fingerprint mismatch".

    def _resume_after(self, reply_steps, stored_from_reply):
        client = self._client()
        self.world.replies = [reply_steps]
        m1 = [{"role": "system", "content": "sys"}, {"role": "user", "content": "first question"}]
        c1 = self._create(client, m1)
        stored = stored_from_reply(self._reply(c1))
        m2 = m1 + [stored, {"role": "tool", "tool_call_id": "call_2", "content": "tool output"}
                   if stored.get("tool_calls") else {"role": "user", "content": "second question"}]
        with self.assertLogs(level="INFO") as logs:
            self._create(client, m2)
        return c1, logs.output

    def _assert_resumed(self, logs):
        self.assertEqual([line for line in logs if "Refreshing persistent agy" in line], [])
        self.assertTrue([line for line in logs if "Antigravity turn cache: kind=resume" in line], logs)
        self.assertEqual(len(self.world.workers), 1, "the live worker is reused")
        self.assertEqual(len(self.world.workers[0].received), 2, "only the new messages are sent")

    def test_resume_after_two_step_turn_whose_repeated_call_hermes_dropped(self):
        # agy's second model step re-emits the first step's call (same id);
        # Hermes keeps one ("Removed duplicate tool call: web_extract").
        frame = ('<tool_call>{"id": "call_2", "type": "function", "function": {"name": "terminal",'
                 ' "arguments": "{\\"command\\": \\"ls\\"}"}}</tool_call>')

        def hermes_dedupe(reply):
            return dict(reply, tool_calls=reply["tool_calls"][:1])

        c1, logs = self._resume_after([frame, frame], hermes_dedupe)
        self.assertEqual(len(c1.choices[0].message.tool_calls), 2, "the fork streams both calls")
        self._assert_resumed(logs)

    @unittest.skipUnless(_hermes_redacts(), "Hermes' redaction is not importable")
    def test_resume_after_reply_hermes_redacted(self):
        # Delivered as 1,047 characters, stored as 1,046: Hermes masked the
        # placeholder value and the closing backtick.
        text = "Put `ROMA_API_KEY=...` in the profile's `.env`."

        def hermes_redact(reply):
            return dict(reply, content="Put `ROMA_API_KEY=*** in the profile's `.env`.")

        _c1, logs = self._resume_after(text, hermes_redact)
        self._assert_resumed(logs)

    def _resume_after_split_batch(self, first, second):
        # agy streams one tool_call batch; Hermes stores one call per entry, the
        # second under a child id it derives (Chief's state.db rows 33059, 33114).
        entries = [{"name": "mcp__roma__list_agents", "arguments": {}},
                   {"name": "mcp__roma__manage_triggers", "arguments": {"action": "list"}}]
        arguments = json.dumps(json.dumps({"calls": entries}))
        frame = (f'<tool_call>{{"id": "{first}", "type": "function", "function": '
                 f'{{"name": "tool_call", "arguments": {arguments}}}}}</tool_call>')

        def hermes_split(reply):
            return dict(reply, tool_calls=[
                {"id": cid, "call_id": cid, "type": "function",
                 "function": {"name": "tool_call", "arguments": json.dumps({"calls": [entry]})}}
                for cid, entry in zip((first, second), entries)])

        c1, logs = self._resume_after(frame, hermes_split)
        self.assertEqual(len(c1.choices[0].message.tool_calls), 1, "the fork streams one batch")
        self._assert_resumed(logs)

    @unittest.skipUnless(_hermes_splits_batches(), "Hermes' batch splitting is not importable")
    def test_resume_after_tool_call_batch_hermes_split_0245(self):
        self._resume_after_split_batch("call_51", "call_ea496249b67e")

    @unittest.skipUnless(_hermes_splits_batches(), "Hermes' batch splitting is not importable")
    def test_resume_after_tool_call_batch_hermes_split_0249(self):
        self._resume_after_split_batch("call_56", "call_28504e7be997")

    def test_edited_reply_still_refreshes(self):
        _c1, logs = self._resume_after("The answer is 42.",
                                       lambda reply: dict(reply, content="The answer is 41."))
        self.assertTrue([line for line in logs if "fingerprint mismatch" in line], logs)
        self.assertEqual(len(self.world.workers), 2)

    def test_request_sent_again_after_hermes_dropped_the_reply_refreshes(self):
        # Chief 18:17 and News 08:17-08:20 (2026-11-21): the model wrote tool
        # arguments Hermes could not repair, so Hermes discarded the reply and
        # sent the same request again. agy's conversation holds that reply.
        # (The fork now repairs unescaped JSON strings, so this uses a
        # structural error neither the fork nor Hermes can repair.)
        bad = r"""{"code": "print(1)", "path": }"""
        frame = "<tool_call>" + json.dumps({"id": "call_9", "type": "function", "function": {
            "name": "execute_code", "arguments": bad}}) + "</tool_call>"
        client = self._client()
        self.world.replies = [frame]
        m1 = [{"role": "system", "content": "sys"}, {"role": "user", "content": "first question"},
              {"role": "assistant", "content": "First answer."}, {"role": "user", "content": "go on"}]
        c1 = self._create(client, m1)
        self.assertEqual(c1.choices[0].message.tool_calls[0].function.arguments, bad)
        with self.assertLogs(level="INFO") as logs:
            self._create(client, [dict(m) for m in m1])
        refreshes = [line for line in logs.output if "Refreshing persistent agy" in line]
        self.assertEqual(len(refreshes), 1, logs.output)
        self.assertTrue(refreshes[0].endswith("last reply not kept (same request re-sent)"), refreshes)
        self.assertEqual(len(self.world.workers), 2)
        self.assertNotIn("--conversation", self.world.workers[1].cmd)
        self.assertIn("first question", self.world.workers[1].received[0], "the rebuild re-sends the history")

    def test_resume_after_reply_whose_quote_escapes_the_fork_repaired(self):
        # News 08:17 (2026-11-21): a shell '\'' idiom unescaped in the JSON
        # arguments. The fork delivers repaired arguments, Hermes stores them
        # as delivered (they parse), and the next turn resumes.
        bad = (r"""{"command": "python3 /tmp/curator.py render-native --input-json"""
               r""" '{\"why\":\"Caveat: this is Berkopec'\''s report.\"}'"}""")
        frame = "<tool_call>" + json.dumps({"id": "call_2", "type": "function", "function": {
            "name": "terminal", "arguments": bad}}) + "</tool_call>"

        def hermes_stores(reply):
            # Hermes repairs arguments only when json.loads fails
            # (chat_completion_helpers._assemble_tool_calls); "{}" drops the reply.
            try:
                from agent.message_sanitization import _repair_tool_call_arguments
            except ImportError:
                return reply

            def stored(arguments, name):
                try:
                    json.loads(arguments)
                    return arguments
                except ValueError:
                    return _repair_tool_call_arguments(arguments, name)
            calls = [dict(c, function=dict(c["function"], arguments=stored(
                c["function"]["arguments"], c["function"]["name"]))) for c in reply["tool_calls"]]
            return dict(reply, tool_calls=calls)

        with self.assertLogs("prompt", level="INFO") as repairs:
            c1, logs = self._resume_after(frame, hermes_stores)
        delivered = c1.choices[0].message.tool_calls[0].function.arguments
        self.assertEqual(json.loads(delivered)["command"],
                         "python3 /tmp/curator.py render-native --input-json"
                         " '{\"why\":\"Caveat: this is Berkopec'\\''s report.\"}'")
        self.assertEqual(hermes_stores(self._reply(c1)), self._reply(c1), "Hermes keeps the repair as is")
        self.assertEqual(len([m for m in repairs.output if "Repaired invalid JSON escapes" in m]), 1,
                         repairs.output)
        self._assert_resumed(logs)

    def test_effort_change_respawns_with_conversation_not_refresh(self):
        client = self._client()
        m1 = [{"role": "user", "content": "q"}]
        c1 = self._create(client, m1, model="gemini-3.8-flash", effort="low")
        m2 = m1 + [self._reply(c1), {"role": "user", "content": "deeper"}]
        self._create(client, m2, model="gemini-3.8-flash", effort="high")
        self.assertEqual(len(self.world.procs), 2)
        self.assertIn("--conversation", self.world.procs[1].cmd)

    # -- classification ------------------------------------------------------
    def test_side_calls_run_as_one_shots_and_leave_the_record(self):
        client = self._client()
        m2, c2 = self._two_turns(client)
        before = self._record()
        worker = self.world.procs[0]
        oneshots = []

        def fake_oneshot(**kw):
            oneshots.append(kw)
            return "oneshot-result"

        side = m2 + [self._reply(c2), {"role": "user", "content": "review this"}]
        with patch.object(AntigravityClient, "_run_oneshot_completion", side_effect=fake_oneshot), \
                patch.object(AntigravityClient, "_get_or_spawn_worker",
                             side_effect=AssertionError("per-client worker must not be used")):
            other = self._client()
            other._worker_lock.acquire()  # force the existing path's one-shot branch
            for origin, scope in (("background_review", SCOPE), ("side_question", SCOPE),
                                  ("assistant_tool", None)):
                self.assertEqual(self._create(other, side, origin=origin, scope=scope),
                                 "oneshot-result")
            other._worker_lock.release()
        self.assertEqual(len(oneshots), 3)
        self.assertEqual(self._record(), before)
        self.assertEqual(len(worker.received), 2, "persistent worker untouched")

    # -- packing, seeds and the byte guard ---------------------------------
    def test_large_refresh_sends_seeds_internally_and_streams_only_the_answer(self):
        client = self._client()
        history = [{"role": "system", "content": "SYS"}]
        for i in range(120):
            history += [{"role": "user", "content": f"u{i} " + "é" * 1500},
                        {"role": "assistant", "content": f"a{i} " + "é" * 1500}]
        history.append({"role": "user", "content": "FINAL ASK"})
        self.world.replies = ["the real answer"]
        chunks = list(self._create(client, history, stream=True))
        text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
        self.assertEqual(text, "the real answer")
        self.assertNotIn("ACK", text)
        proc = self.world.procs[0]
        n = len(proc.received)
        self.assertGreater(n, 2, "a ~720 KB history grows into several seeds")
        for k, payload in enumerate(proc.received, start=1):
            self.assertLess(persist.utf8_len(payload), persist.MAX_STDIN_BYTES)
            if k < n:
                self.assertTrue(payload.startswith(f"[CONTEXT ONLY - PART {k} OF {n}"))
        self.assertIn("FINAL ASK", proc.received[-1])
        joined = "".join(proc.received)
        self.assertIn("u0 ", joined)
        self.assertIn("a119 ", joined)
        record = self._record()
        self.assertGreater(record["seed_tokens_total"], 0)
        # agy's size is the real turn's step usage only (n-th message on this
        # conversation); Hermes is told the size of its own request.
        usage = [c for c in chunks if getattr(c, "usage", None)][-1].usage
        self.assertEqual(record["agy_size_tokens"], 100 * n + 1000 * n)
        self.assertEqual(usage.prompt_tokens, persist.hermes_request_tokens(history, TOOLS, None))
        self.assertEqual(usage.completion_tokens, 7)

    def test_each_seed_and_the_real_turn_get_the_full_timeout(self):
        client = self._client()
        history = []
        for i in range(120):
            history += [{"role": "user", "content": f"u{i} " + "x" * 3000},
                        {"role": "assistant", "content": f"a{i} " + "x" * 3000}]
        history.append({"role": "user", "content": "FINAL"})
        clock = [1000.0]
        consumed = []
        original = session.PersistentTurn.consume_seed

        def slow_seed(turn, pending, deadline):
            consumed.append(deadline - clock[0])
            original(turn, pending, deadline)
            clock[0] += 50.0  # each ACK takes 50s of a 60s timeout

        with patch("session.time.monotonic", side_effect=lambda: clock[0]), \
                patch.object(session.PersistentTurn, "consume_seed", slow_seed):
            client.chat.completions.create(model=MODEL, messages=history, tools=TOOLS, timeout=60,
                                           _agy_cache_scope=SCOPE, _agy_write_origin="assistant_tool")
        self.assertGreater(len(consumed), 1)
        self.assertTrue(all(budget == 60.0 for budget in consumed), consumed)
        self.assertFalse(self._record()["needs_refresh"])

    def test_seed_advances_usage_baseline_for_result_usage_fallback(self):
        client = self._client()
        self.world.no_step_usage = True
        history = []
        for i in range(120):
            history += [{"role": "user", "content": f"u{i} " + "x" * 3000},
                        {"role": "assistant", "content": f"a{i} " + "x" * 3000}]
        history.append({"role": "user", "content": "FINAL"})
        with self.assertLogs("stream", level="INFO") as logs:
            completion = self._create(client, history)
        n = len(self.world.procs[0].received)
        self.assertGreater(n, 2)
        # result.usage after the turn is cumulative over every seed and the
        # turn; only the real turn's increment is measured.
        line = [m for m in logs.output if "Antigravity turn cache:" in m][-1]
        self.assertIn(f"input={100 * n} cache_read={1000 * n} ", line)
        self.assertEqual(completion.usage.completion_tokens, 7)

    @staticmethod
    def _seeded_history():
        history = [{"role": "system", "content": "SYS"}]
        for i in range(120):
            history += [{"role": "user", "content": f"u{i} " + "x" * 3000},
                        {"role": "assistant", "content": f"a{i} " + "x" * 3000}]
        history.append({"role": "user", "content": "FINAL"})
        return history

    def test_any_successful_seed_reply_is_accepted_whatever_its_text(self):
        client = self._client()
        self.world.seed_reply = "Acknowledged. I will follow the operating contract and wait."
        self.world.replies = ["the answer"]
        completion = self._create(client, self._seeded_history())
        self.assertEqual(completion.choices[0].message.content, "the answer")
        proc = self.world.workers[0]
        self.assertEqual(len(self.world.workers), 1)
        self.assertGreater(len(proc.received), 2)
        self.assertEqual(self._record().get("seed_failures"), 0)

    def test_rejected_seed_falls_back_to_one_packed_message(self):
        # Only a native-tool rejection counts towards single-message rebuilds;
        # a failed status is transient.
        for name, setup, counted in (("native tool", lambda w: setattr(w, "seed_tool", True), 1),
                                     ("status", lambda w: setattr(w, "seed_status", "ERROR"), 0)):
            with self.subTest(name):
                session._REGISTRY.clear()
                self.world.procs.clear()
                self.world.seed_tool, self.world.seed_status = False, "SUCCESS"
                setup(self.world)
                self.world.replies = ["the answer"]
                self.store.record_path(self.key).unlink(missing_ok=True)
                client = self._client()
                with self.assertLogs("session", level="WARNING") as logs:
                    completion = self._create(client, self._seeded_history())
                self.assertEqual(completion.choices[0].message.content, "the answer")
                first, second = self.world.workers
                self.assertEqual(first.returncode, -9)
                self.assertEqual(len(first.received), 1, "the real turn never reached the seeded run")
                conv_dir = self.store.gemini_dir / "conversations"
                self.assertFalse((conv_dir / f"{first.conversation}.db").exists())
                self.assertEqual(len(second.received), 1)
                self.assertFalse(second.received[0].startswith("[CONTEXT ONLY"))
                self.assertIn("FINAL", second.received[0])
                self.assertIn("earlier messages omitted]", second.received[0])
                self.assertLess(persist.utf8_len(second.received[0]), persist.MAX_STDIN_BYTES)
                record = self._record()
                self.assertEqual(record["agy_conversation_id"], second.conversation)
                self.assertEqual(record["seed_failures"], counted)
                self.assertEqual(record["seed_tokens_total"], 0, "the discarded seeds are not counted")
                text = "\n".join(logs.output)
                self.assertIn("rebuilding as a single message", text)
                self.assertNotIn("Acknowledged", text)

    def test_repeated_seed_failures_skip_seeds_on_later_refreshes(self):
        client = self._client()
        self._create(client, [{"role": "user", "content": "q"}])
        record = self._record()
        record.update(seed_failures=session.SEED_FAILURE_LIMIT, needs_refresh=True,
                      seed_failure_at=time.time())
        self.store.save(record)
        self._create(client, self._seeded_history())
        refreshed = self.world.procs[-1]
        self.assertEqual(len(refreshed.received), 1)
        self.assertFalse(refreshed.received[0].startswith("[CONTEXT ONLY"))

    def test_seed_error_messages_carry_no_model_text(self):
        failure = persist.ack_failure(saw_result=True, status="SUCCESS", error="", native_tool=False)
        self.assertIsNone(failure)
        failure = persist.ack_failure(saw_result=True, status="FAILED: secret model words " * 5,
                                      error="", native_tool=False)
        assert failure is not None
        self.assertLess(len(failure), 60)
        self.assertEqual(persist.ack_failure(saw_result=True, status="SUCCESS", error="boom: model text",
                                             native_tool=False), "agy reported an error")

    def test_oversized_resume_delta_is_split_with_request_last(self):
        client = self._client()
        m1 = [{"role": "user", "content": "start"}]
        c1 = self._create(client, m1)
        delta_source = m1 + [self._reply(c1),
                             {"role": "user", "content": "paste big " + "日" * 70000},
                             {"role": "user", "content": "THE QUESTION"}]
        self._create(client, delta_source)
        received = self.world.procs[0].received[1:]
        self.assertGreater(len(received), 1)
        for payload in received[:-1]:
            self.assertTrue(payload.startswith("[CONTEXT ONLY"))
            self.assertLess(persist.utf8_len(payload), persist.MAX_STDIN_BYTES)
        self.assertIn("THE QUESTION", received[-1])
        self.assertLess(persist.utf8_len(received[-1]), persist.MAX_STDIN_BYTES)

    # -- failure, cancel, locking ------------------------------------------
    def test_failed_turn_marks_needs_refresh_and_releases_lock(self):
        client = self._client()
        m1 = [{"role": "user", "content": "q"}]
        c1 = self._create(client, m1)
        proc = self.world.procs[0]
        original = proc.on_message

        def die(content):
            proc.received.append(content)
            proc.returncode = 1

        proc.on_message = die
        m2 = m1 + [self._reply(c1), {"role": "user", "content": "boom"}]
        with self.assertRaises(RuntimeError):
            self._create(client, m2)
        proc.on_message = original
        self.assertTrue(self._record()["needs_refresh"])
        lock = persist.ConversationLock(self.store.lock_path(self.key))
        self.assertTrue(lock.acquire(0))
        lock.release()

    def test_cancel_mid_stream_marks_needs_refresh(self):
        client = self._client()
        m1 = [{"role": "user", "content": "q"}]
        c1 = self._create(client, m1)
        m2 = m1 + [self._reply(c1), {"role": "user", "content": "long task"}]
        stream = self._create(client, m2, stream=True)
        client.cancel()
        with self.assertRaises(RuntimeError):
            list(stream)
        self.assertTrue(self._record()["needs_refresh"])

    def test_lock_timeout_falls_back_to_one_shot_and_leaves_record(self):
        client = self._client()
        self._create(client, [{"role": "user", "content": "q"}])
        before = self._record()
        holder = persist.ConversationLock(self.store.lock_path(self.key))
        self.assertTrue(holder.acquire(0))
        try:
            with patch.object(persist, "LOCK_TIMEOUT_SECONDS", 0.1), \
                    patch.object(AntigravityClient, "_run_oneshot_completion",
                                 return_value="oneshot") as oneshot:
                self.assertEqual(self._create(client, [{"role": "user", "content": "other"}]),
                                 "oneshot")
            oneshot.assert_called_once()
        finally:
            holder.release()
        self.assertEqual(self._record(), before)

    def test_concurrent_turns_on_one_conversation_serialize(self):
        client_a, client_b = self._client(), self._client()
        m1 = [{"role": "user", "content": "q"}]
        stream_a = self._create(client_a, m1, stream=True)
        results = []

        def second():
            results.append(self._create(client_b, m1))

        t = threading.Thread(target=second)
        t.start()
        t.join(0.5)
        self.assertTrue(t.is_alive(), "second turn waits for the first turn's lock")
        list(stream_a)
        t.join(10)
        self.assertFalse(t.is_alive())
        self.assertEqual(len(results), 1)


    # -- refresh triggers added after review --------------------------------
    def _next_turn(self, client, m1, c1, *, system=None, prior_user=None):
        m2 = m1 + [self._reply(c1), {"role": "user", "content": "next"}]
        if system is not None:
            m2[0] = {"role": "system", "content": system}
        if prior_user is not None:
            m2[len(m1) - 1] = {"role": "user", "content": prior_user}
        self._create(client, m2)
        return self.world.procs[-1]

    def test_system_prompt_change_refreshes_but_model_and_provider_lines_do_not(self):
        base = "Rules v1\nModel: gemini-3.8-flash\nProvider: antigravity\n"
        cases = (
            ("model line", base.replace("gemini-3.8-flash", "gemini-3.1-pro"), True, {}),
            ("instructions", base.replace("v1", "v2"), False, {}),
            ("instructions, check off", base.replace("v1", "v2"), True,
             {"ANTIGRAVITY_REFRESH_ON_SYSTEM_CHANGE": "0"}),
        )
        for name, new_system, resumes, env in cases:
            with self.subTest(name), patch.dict(os.environ, env):
                session._REGISTRY.clear()
                self.world.procs.clear()
                self.store.record_path(self.key).unlink(missing_ok=True)
                client = self._client()
                m1 = [{"role": "system", "content": base}, {"role": "user", "content": "q"}]
                c1 = self._create(client, m1)
                last = self._next_turn(client, m1, c1, system=new_system)
                if resumes:
                    self.assertEqual(len(self.world.procs), 1)
                    self.assertNotIn("Rules", last.received[-1])
                else:
                    self.assertEqual(len(self.world.procs), 2)
                    self.assertIn("Rules v2", last.received[0])

    def test_undo_to_an_identical_reply_after_a_different_request_refreshes(self):
        client = self._client()
        self.world.replies = ["Done.", "Done."]
        m1 = [{"role": "user", "content": "rename the file"}]
        c1 = self._create(client, m1)
        # /undo, then a different request that happened to get the same reply.
        last = self._next_turn(client, m1, c1, prior_user="delete the file")
        workers = [p for p in self.world.procs if "stream-json" in p.cmd]
        self.assertEqual(len(workers), 2, "a fresh conversation, not a resume")
        self.assertNotIn("--conversation", last.cmd)
        self.assertIn("delete the file", last.received[0])

    def test_claude_routes_do_not_persist(self):
        self.assertFalse(persist.is_persistent_request(SCOPE, "assistant_tool", "claude-sonnet-4-6"))
        self.assertTrue(persist.is_persistent_request(SCOPE, "assistant_tool", MODEL))
        client = self._client()
        with patch.object(AntigravityClient, "_run_oneshot_completion", return_value="per-client"), \
                patch.object(AntigravityClient, "_get_or_spawn_worker",
                             side_effect=RuntimeError("per-client path")):
            with self.assertRaises(RuntimeError):
                self._create(client, [{"role": "user", "content": "q"}], model="claude-sonnet-4-6")
        self.assertIsNone(self._record())
        self.assertEqual(self.world.procs, [])

    def test_live_worker_is_reused_only_with_the_records_commit_token(self):
        client = self._client()
        m1 = [{"role": "user", "content": "q"}]
        c1 = self._create(client, m1)
        record = self._record()
        self.assertTrue(record["commit_token"])
        # Another Hermes process advanced the conversation: same id, new token.
        record["commit_token"] = "f" * 16
        self.store.save(record)
        self._next_turn(client, m1, c1)
        self.assertEqual(len(self.world.procs), 2)
        self.assertEqual(self.world.procs[0].returncode, -9, "the stale worker is replaced")
        self.assertIn("--conversation", self.world.procs[1].cmd, "and the conversation resumed")
        self.assertEqual(self._record()["commit_token"], session._registered(
            (str(self.store.root), self.key)).commit_token)

    def test_abandoned_stream_releases_the_lock(self):
        client = self._client()
        with patch.dict(os.environ, {"ANTIGRAVITY_PERSIST_ABANDON_SECONDS": "0.2"}):
            # Never read and never closed, but still referenced (as from a
            # reference cycle the collector has not reached yet).
            stream = self._create(client, [{"role": "user", "content": "q"}], stream=True)
            lock = persist.ConversationLock(self.store.lock_path(self.key))
            self.assertFalse(lock.acquire(0), "the live turn holds the lock")
            lock = persist.ConversationLock(self.store.lock_path(self.key))
            deadline = time.monotonic() + 5
            acquired = False
            while time.monotonic() < deadline and not acquired:
                acquired = lock.acquire(0)
                time.sleep(0.05)
            self.assertTrue(acquired, "the abandoned turn released its lock")
            lock.release()
        self.assertEqual(self.world.workers[0].returncode, -9)
        del stream
        record = self._record()
        self.assertTrue(record is None or record["needs_refresh"])

    def test_steady_reader_is_not_abandoned(self):
        client = self._client()
        with patch.dict(os.environ, {"ANTIGRAVITY_PERSIST_ABANDON_SECONDS": "0.3"}):
            chunks = []
            for chunk in self._create(client, [{"role": "user", "content": "q"}], stream=True):
                chunks.append(chunk)
                time.sleep(0.1)
        self.assertTrue(chunks)
        self.assertFalse(self._record()["needs_refresh"])

    def test_rejected_resume_gets_a_fresh_deadline_for_the_refresh(self):
        client = self._client()
        m1 = [{"role": "user", "content": "plant"}]
        c1 = self._create(client, m1)
        self.world.procs[0].kill()
        session._REGISTRY.clear()
        self.world.lose_conversations = True
        clock = [1000.0]
        budgets = []
        original = session.PersistentTurn.write

        def slow_write(turn, payload, deadline):
            budgets.append(deadline - clock[0])
            try:
                return original(turn, payload, deadline)
            finally:
                clock[0] += 55.0  # the rejected handshake used most of a 60s budget

        m2 = m1 + [self._reply(c1), {"role": "user", "content": "recall"}]
        with patch("session.time.monotonic", side_effect=lambda: clock[0]), \
                patch.object(session.PersistentTurn, "write", slow_write):
            client.chat.completions.create(model=MODEL, messages=m2, tools=TOOLS, timeout=60,
                                           _agy_cache_scope=SCOPE, _agy_write_origin="assistant_tool")
        self.assertEqual(budgets, [60.0, 60.0])

    def test_close_after_the_finish_chunk_keeps_the_worker(self):
        client = self._client()
        m1 = [{"role": "user", "content": "q"}]
        stream = self._create(client, m1, stream=True)
        reply = ""
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                reply += chunk.choices[0].delta.content
            if chunk.choices and chunk.choices[0].finish_reason:
                break
        stream.close()
        self.assertIsNone(self.world.procs[0].returncode)
        self.assertFalse(self._record()["needs_refresh"])
        m2 = m1 + [{"role": "assistant", "content": reply}, {"role": "user", "content": "next"}]
        self._create(client, m2)
        self.assertEqual(len(self.world.procs), 1, "the next turn reuses the worker")

    def test_unusable_state_directory_falls_back_to_one_shot(self):
        client = self._client()
        with patch.object(PersistStore, "ensure", side_effect=PermissionError("read-only")), \
                patch.object(AntigravityClient, "_run_oneshot_completion",
                             return_value="oneshot") as oneshot, \
                self.assertLogs("session", level="WARNING"):
            self.assertEqual(self._create(client, [{"role": "user", "content": "q"}]), "oneshot")
        oneshot.assert_called_once()

    def test_handshake_auth_contention_retries_once(self):
        client = self._client()

        class _Drainer:
            def get_tail(self):
                return "E1120 error getting token source: not logged into antigravity"

        proc = type("P", (), {"_stderr_drainer": _Drainer()})()
        failure = RuntimeError("Antigravity worker exited during init")
        failure.agy_proc = proc  # type: ignore[attr-defined]
        calls = []

        def fake_run(*args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                raise failure
            return "stream"

        with patch("client.run_persistent_turn", side_effect=fake_run), \
                self.assertLogs("client", level="WARNING"):
            self.assertEqual(self._create(client, [{"role": "user", "content": "q"}], stream=True),
                             "stream")
        self.assertEqual(len(calls), 2)
        with patch("client.run_persistent_turn", side_effect=RuntimeError("other")):
            with self.assertRaisesRegex(RuntimeError, "other"):
                self._create(client, [{"role": "user", "content": "q"}], stream=True)

    # -- Hermes-side size (review B2) ----------------------------------------
    def _agy_size(self, tokens):
        self.world.real_usage = {"input_tokens": 1_000, "output_tokens": 7,
                                 "cache_read_tokens": tokens - 1_000}

    def test_hermes_compaction_sees_its_own_size_and_agy_keeps_its_conversation(self):
        """The reviewer's h525_probe_compaction scenario, through Hermes' own breaker.

        Neon compacts at 15% of 1M. Hermes' history crosses it, Hermes
        compacts, and agy's live conversation (160K, then 170K) is left as it
        is: the next turn resumes it, and what Hermes is told is the size of
        its own compacted request, so the compaction counts as effective.
        """
        try:
            from agent.context_compressor import ContextCompressor
        except Exception as exc:  # pragma: no cover - outside a Hermes checkout
            self.skipTest(f"Hermes ContextCompressor unavailable: {exc}")

        def compressor():
            with patch("agent.context_compressor.get_model_context_length", return_value=1_000_000):
                return ContextCompressor(model="gemini-4-neon", threshold_percent=0.15, quiet_mode=True)

        cc = compressor()
        threshold = cc.threshold_tokens
        self.assertTrue(140_000 <= threshold <= 160_000, threshold)  # ~15% of a 1M window
        system = {"role": "system", "content": "SOUL...\nModel: gemini-4-neon\nProvider: antigravity"}
        m1 = [system]
        for i in range(45):  # ~4K estimated tokens per exchange
            m1 += [{"role": "user", "content": f"question {i} " + "w " * 8000},
                   {"role": "assistant", "content": f"answer {i}"}]
        m1.append({"role": "user", "content": "plant the fact"})
        client = self._client()
        self._agy_size(160_000)
        c1 = self._create(client, m1)
        self.assertGreaterEqual(c1.usage.prompt_tokens, threshold, "Hermes' own history is over its trigger")
        cc.update_from_response({"prompt_tokens": c1.usage.prompt_tokens,
                                 "completion_tokens": c1.usage.completion_tokens})
        self.assertTrue(cc.should_compress())

        # Hermes compacts: system prompt, its handoff summary, the protected
        # tail. The system prompt bytes are unchanged, as Hermes rebuilds them.
        summary = {"role": "user", "content": "[CONTEXT COMPACTION — REFERENCE ONLY] Earlier turns were "
                   "compacted ...\n--- END OF CONTEXT SUMMARY — respond to the message below, not the "
                   "summary above ---"}
        m2 = [system, summary, *m1[-3:], self._reply(c1), {"role": "user", "content": "next question"}]
        cc.record_completed_compaction()
        self._agy_size(170_000)
        c2 = self._create(client, m2)

        worker = self.world.workers[0]
        self.assertEqual(len(self.world.workers), 1, "no refresh on compaction: the live worker resumes")
        self.assertIn("next question", worker.received[-1])
        self.assertNotIn("question 0 ", worker.received[-1])
        self.assertEqual(self._record()["agy_size_tokens"], 170_000, "agy's size stays internal")
        self.assertLess(c2.usage.prompt_tokens, threshold)
        self.assertEqual(c2.usage.prompt_tokens, persist.hermes_request_tokens(m2, TOOLS, None))
        self.assertLessEqual(c2.usage.prompt_tokens_details.cached_tokens, c2.usage.prompt_tokens)
        cc.update_from_response({"prompt_tokens": c2.usage.prompt_tokens,
                                 "completion_tokens": c2.usage.completion_tokens})
        self.assertEqual(cc._ineffective_compression_count, 0, "the compaction counts as effective")
        self.assertFalse(cc.should_compress())

        # What agy's size would have done in Hermes' place (the old report).
        old = compressor()
        old.record_completed_compaction()
        old.update_from_response({"prompt_tokens": self._record()["agy_size_tokens"]})
        self.assertEqual(old._ineffective_compression_count, 1)

    def test_refresh_at_the_size_threshold_rebuilds_compacted_history_in_full(self):
        client = self._client()
        system = {"role": "system", "content": "SYS"}
        summary = {"role": "user", "content": "[CONTEXT COMPACTION — REFERENCE ONLY] SUMMARY-FACT"}
        m1 = [system, summary, {"role": "assistant", "content": "ok"}]
        for i in range(30):
            m1 += [{"role": "user", "content": f"note {i} " + "z " * 4000},
                   {"role": "assistant", "content": f"seen {i}"}]
        m1.append({"role": "user", "content": "q"})
        self._agy_size(persist.REFRESH_SIZE_TOKENS + 1)
        c1 = self._create(client, m1)
        self.assertLess(c1.usage.prompt_tokens, persist.REFRESH_MAX_TOKENS)
        self.world.real_usage = None
        m2 = m1 + [self._reply(c1), {"role": "user", "content": "next"}]
        self._create(client, m2)
        fresh = self.world.workers[-1]
        self.assertEqual(len(self.world.workers), 2)
        self.assertNotIn("--conversation", fresh.cmd)
        joined = "\n".join(fresh.received)
        self.assertIn("SUMMARY-FACT", joined)
        self.assertIn("note 0 ", joined, "Hermes' compacted history fits the rebuild whole")
        self.assertNotIn("earlier messages omitted", joined)

    # -- seed failures (review S2) -----------------------------------------
    def test_accepted_seeds_reset_the_failure_count(self):
        client = self._client()
        self._create(client, [{"role": "user", "content": "q"}])
        record = self._record()
        record.update(seed_failures=1, seed_failure_at=time.time(), needs_refresh=True)
        self.store.save(record)
        self._create(client, self._seeded_history())
        self.assertGreater(len(self.world.workers[-1].received), 1, "a seeded rebuild")
        record = self._record()
        self.assertEqual(record["seed_failures"], 0)
        self.assertIsNone(record["seed_failure_at"])

    def test_single_message_rebuilds_lapse_after_the_ttl(self):
        client = self._client()
        self._create(client, [{"role": "user", "content": "q"}])
        record = self._record()
        record.update(seed_failures=session.SEED_FAILURE_LIMIT, needs_refresh=True,
                      seed_failure_at=time.time() - session.SEED_FAILURE_TTL_SECONDS - 60)
        self.store.save(record)
        self._create(client, self._seeded_history())
        refreshed = self.world.workers[-1]
        self.assertGreater(len(refreshed.received), 1)
        self.assertTrue(refreshed.received[0].startswith("[CONTEXT ONLY"))
        self.assertEqual(self._record()["seed_failures"], 0)

    def test_single_message_rebuilds_of_a_legacy_record_have_lapsed(self):
        # Final review S2 nit: a record without seed_failure_at must not fall
        # back to updated_at, which every commit refreshes (it never lapsed).
        now = time.time()
        legacy = {"seed_failures": session.SEED_FAILURE_LIMIT, "updated_at": now}
        self.assertFalse(session._single_message_rebuilds(legacy, now=now))
        recent = dict(legacy, seed_failure_at=now - 60)
        self.assertTrue(session._single_message_rebuilds(recent, now=now))

    def test_a_failed_size_estimate_logs_a_warning(self):
        client = self._client()
        with patch.object(persist, "hermes_request_tokens", side_effect=ValueError("boom")), \
                self.assertLogs("session", level="WARNING") as logs:
            self._create(client, [{"role": "user", "content": "q"}])
        self.assertTrue(any("Could not estimate the Hermes request size" in line for line in logs.output))

    def test_failing_housekeeping_does_not_fail_the_turn(self):
        client = self._client()
        with patch.object(PersistStore, "gc", side_effect=OSError("disk full")), \
                self.assertLogs("session", level="WARNING") as logs:
            completion = self._create(client, [{"role": "user", "content": "q"}])
        self.assertTrue(completion.choices[0].message.content)
        self.assertFalse(self._record()["needs_refresh"])
        self.assertIn("cleanup failed", "\n".join(logs.output))


class KwargsForwardingTests(unittest.TestCase):
    def test_scope_and_origin_forwarded_only_with_a_scope(self):
        from providers import get_provider_profile
        from tools.skill_provenance import reset_current_write_origin, set_current_write_origin

        profile = get_provider_profile("antigravity-subscription-directsdk")
        token = set_current_write_origin("assistant_tool")
        try:
            _, top = profile.build_api_kwargs_extras(model=MODEL, cache_scope_id="scope-1", session_id="s")
            self.assertEqual(top["_agy_cache_scope"], "scope-1")
            self.assertEqual(top["_agy_write_origin"], "assistant_tool")
            _, top = profile.build_api_kwargs_extras(model=MODEL, session_id=None, cache_scope_id=None)
            self.assertNotIn("_agy_cache_scope", top)
        finally:
            reset_current_write_origin(token)
        token = set_current_write_origin("background_review")
        try:
            _, top = profile.build_api_kwargs_extras(model=MODEL, cache_scope_id="scope-1")
            self.assertEqual(top["_agy_write_origin"], "background_review")
        finally:
            reset_current_write_origin(token)

    def test_private_kwargs_never_reach_the_per_client_path(self):
        self.assertTrue(persist.is_persistent_request("s", "assistant_tool"))
        for scope, origin in (("s", "background_review"), ("s", "side_question"), ("", "assistant_tool"),
                              (None, "assistant_tool"), ("s", "foreground")):
            self.assertFalse(persist.is_persistent_request(scope, origin))

    def test_sibling_subagent_scopes_are_narrowed_to_each_session(self):
        # Hermes gives every child of a parent the same sibling scope
        # (sub_<hash>). Sharing it made siblings share one persistent agy
        # conversation: 269 lock timeouts and 258 fingerprint-mismatch
        # refreshes in one 2.5-hour window of the Dec 22 log.
        from providers import get_provider_profile
        from tools.skill_provenance import reset_current_write_origin, set_current_write_origin

        profile = get_provider_profile("antigravity-subscription-directsdk")
        token = set_current_write_origin("assistant_tool")
        try:
            _, first = profile.build_api_kwargs_extras(
                model=MODEL, cache_scope_id="sub_abc123", session_id="20261222_235716_8b4da4")
            _, second = profile.build_api_kwargs_extras(
                model=MODEL, cache_scope_id="sub_abc123", session_id="20261222_235716_344296")
            self.assertEqual(first["_agy_cache_scope"], "sub_abc123:20261222_235716_8b4da4")
            self.assertEqual(second["_agy_cache_scope"], "sub_abc123:20261222_235716_344296")
            self.assertNotEqual(first["_agy_cache_scope"], second["_agy_cache_scope"])
            # The parent's own scope (and a fork scope) is left alone.
            _, parent = profile.build_api_kwargs_extras(
                model=MODEL, cache_scope_id="20261222_222224_b7c840", session_id="20261222_222224_b7c840")
            self.assertEqual(parent["_agy_cache_scope"], "20261222_222224_b7c840")
            _, fork = profile.build_api_kwargs_extras(
                model=MODEL, cache_scope_id="20261222_222224_b7c840::tag", session_id="20261222_222224_b7c840")
            self.assertEqual(fork["_agy_cache_scope"], "20261222_222224_b7c840::tag")
            # A sibling scope with no session id keeps the old shared key.
            _, anon = profile.build_api_kwargs_extras(model=MODEL, cache_scope_id="sub_abc123")
            self.assertEqual(anon["_agy_cache_scope"], "sub_abc123")
        finally:
            reset_current_write_origin(token)


if __name__ == "__main__":
    unittest.main()

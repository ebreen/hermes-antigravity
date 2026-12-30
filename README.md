# Antigravity Subscription DirectSDK Provider for Hermes Agent

<p align="center">
  <img src="assets/banner.jpg" alt="Antigravity Subscription DirectSDK Banner" width="100%" />
</p>

[![Hermes Agent Plugin](https://img.shields.io/badge/Hermes%20Agent-Plugin-purple.svg)](https://hermes-agent.nousresearch.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Tested with Hermes](https://img.shields.io/badge/Hermes-v0.21%2B-green.svg)](https://github.com/nousresearch/hermes-agent)

Hermes Agent model provider that routes inference through an active Google Antigravity account using the local `agy` binary — combining **persistent 1M-context multi-turn conversations**, **live thinking/reasoning streaming**, **true `xhigh` effort support**, and **early 420/429 quota protection**.

> [!WARNING]
> **Google Antigravity Terms of Service (Dec 1, 2026 — Clause 6(b)):** Google's updated Terms of Service allow invoking unmodified `agy` as a tool/subagent or via ACP, but Clause 6(b) still prohibits repurposing the Antigravity harness as a raw inference backend for an external agent loop. Use this plugin at your own discretion on personal accounts, and avoid hammering rate limits.

## What This Fork Combines

Built on [soyelmismo/hermes-antigravity-subscription](https://github.com/soyelmismo/hermes-antigravity-subscription) (MIT), combining:

- **Persistent 1M-context sessions & chunked history seeding** from [JackALaing/hermes-antigravity-persist](https://github.com/JackALaing/hermes-antigravity-persist) — keeps one long-lived `agy` conversation per Hermes chat in `$HERMES_HOME/antigravity-persist`, sends only incremental deltas after turn 1 (~70–88% prompt cache hit rate), and splits history rebuilds into `<180 KB` parts.
- **Live thinking/reasoning streaming** adapted from [neerazz/hermes-antigravity-oauth](https://github.com/neerazz/hermes-antigravity-oauth) — polls `agy`'s local SQLite conversation DB read-only every 100 ms while `agy` is thinking, decodes `RawThinking`/`Thinking` protobuf steps, and yields real OpenAI `reasoning_content` deltas to Hermes. This keeps Hermes's stream monitor alive (no more 60 s `waiting for the first stream chunk` silences during long reasoning turns). Extended with **O(1) baseline capture** so persistent homes with hundreds of conversation DBs never hit a file-count cap and never leak prior-turn thinking. Automatically yields to native `thinking_delta` if `agy` adds it to stdout. Disable with `HERMES_ANTIGRAVITY_DISABLE_THINKING=1`.
- **True `xhigh` effort support** (`gemini-4-neon-xhigh`, `gemini-4-hydrogen-xhigh`) while falling back to `high` on models without `xhigh`.
- **Early 420/429 & quota watchdog** — aborts immediately on `RESOURCE_EXHAUSTED`, HTTP 420, HTTP 429, `Too Many Requests`, or credit-cap log lines instead of letting `agy` burn internal retry loops.
- **Default-agent invocation** — does not pass `--agent <custom>`, avoiding `agy 1.5.17+`'s 4× Gemini quota billing issue ([antigravity-cli#1890](https://github.com/google-antigravity/antigravity-cli/issues/1890)).

## Quick Install

```bash
git clone https://github.com/ebreen/hermes-antigravity.git ~/.hermes/plugins/antigravity-subscription-directsdk
```

If you are upgrading an existing `~/.hermes/plugins/antigravity-subscription-directsdk` install, back it up first, swap in this repo, and restart Hermes / `hermes-gateway`. Existing persistent conversations in `$HERMES_HOME/antigravity-persist` continue seamlessly.

---

## How It Works

- **Token streaming**: Reads stdout chunks from `agy --output-format stream-json` and yields standard completion deltas. On Hermes versions that support `ProviderProfile.supports_streaming`, the profile opts in, so Hermes consumes these deltas as they arrive instead of waiting for the assembled response. Older Hermes versions keep the non-streaming path.
- **Stream timeouts**: Streaming calls use the read budget of the `httpx.Timeout` Hermes passes (for `agy://local`, normally `HERMES_API_TIMEOUT`, 1800 s) as the turn deadline. Scalar timeouts are unchanged; with no timeout the 300 s default applies. A turn that ends without agy's `result` event reports why reading stopped (`stream deadline` or `stdout closed`), the elapsed time, and the age of the last stdout line.
- **Tool call routing**: The model emits `<tool_call>` tags in text. The plugin parses these into OpenAI function call deltas, so Hermes executes tools on the host instead of `agy`. A literal `</tool_call>` inside a JSON argument does not end the frame, multiple calls in one turn get unique indices and ids, and a stream that ends inside an unfinished block fails the turn instead of returning the raw block as assistant text. Arguments (or a whole frame body) that are not valid JSON only because the model wrote source code unescaped inside a JSON string are repaired so they decode to exactly the text the model wrote: invalid backslash escapes (`\d`, `\s`, `\'`, `\q`), shell quote idioms (`'\''`, `'"'"'`), raw quotes that cannot close the string and raw control characters are escaped for JSON. The repair is kept only if the result parses, valid arguments are never touched, and each repair is logged at INFO; anything else reaches Hermes unchanged.
- **Early quota detection**: While waiting for the first content event, a log watcher aborts the turn on `RESOURCE_EXHAUSTED`/429 or credit-cap lines written during that turn. Log mtimes are compared in wall-clock time; `init` alone does not disarm the watcher, the first non-init event does.
- **Tool execution guard**: `agy` registers local system tools by default. This plugin runs `agy` in headless mode without permissions skip flags. If `agy` attempts to execute an internal tool step, the stream closes and terminates the child process.
- **Thinking effort mapping**: Maps Hermes reasoning effort settings (`low`, `medium`, `high`) to backend model variants (`gemini-3.8-flash-low`, `gemini-3.8-flash-high`).
- **Subagent concurrency**: Each completion turn runs in its own process group (`start_new_session=True`). Multiple Hermes subagents can request completions concurrently without shared state.
- **Windows console suppression**: On Windows, every console-subsystem child (`agy`, `cmdkey`, `taskkill`, and `agy models`) is spawned with `CREATE_NO_WINDOW`, so a GUI-hosted Hermes without a console of its own gets no visible console window per call. `AGY_CLI_DISABLE_AUTO_UPDATE=true` is set in the child environment so `agy`'s background updater cannot open one either.
- **Filesystem isolation**: Subprocesses run in an isolated, private temporary working directory per client and slash commands are disabled. Local `GEMINI.md` and `AGENTS.md` project files are not read.
- **Tool output pruning**: Old tool results (diffs, directory trees, test output) dominate wire payload in long sessions. The prompt builder keeps the last 8 tool results intact and caps older tool outputs at 300 characters. A 20k character safety limit with head/tail preservation guards individual tool calls. In a 336-message session, this cut wire payload from 600 KB to 180 KB (70% reduction).
- **Error classification and recovery**: `classify_api_error` detects `agy` PubSub stalls (`subscriber fell behind updates, stalled for 5s`), trajectory limits, and empty SUCCESS status (returning `context_overflow` with `should_compress: True`). It classifies credit balance exhaustion and billing caps as `billing` for immediate failover, and maps account verification and Terms of Service notices to `auth_permanent` to surface resolution links without retry loops.

---

## Models

| Model | Suffix | LLM Context | Plugin Declared | Supported Efforts |
| :--- | :--- | :--- | :--- | :--- |
| `gemini-3.8-flash` | `-low`, `-medium`, `-high` | 1M tokens | 239k tokens | `low`, `medium`, `high` |
| `gemini-3.7-flash` | `-low`, `-medium`, `-high` | 1M tokens | 239k tokens | `low`, `medium`, `high` |
| `gemini-3.6-flash` | `-low`, `-medium`, `-high` | 1M tokens | 239k tokens | `low`, `medium`, `high` |
| `gemini-3.1-pro` | `-low`, `-high` | 2M tokens | 239k tokens | `low`, `high` |
| `gpt-oss-120b` | `-medium` only | 128k tokens | 128k tokens | `medium` |
| `claude-sonnet-4-6` | None | 200k tokens | 239k tokens | None (agy rejects `--effort`) |
| `claude-opus-4-6-thinking` | None | 200k tokens | 239k tokens | None (agy rejects `--effort`) |

**Dynamic discovery per account.** Available models and supported reasoning efforts are discovered dynamically from `agy models`. The picker reflects the exact models available on the user's account and subscription tier (including preview models or custom models configured in `agy` settings). A model that agy lists by bare name takes no `--effort`. A requested effort that the model lacks maps to the nearest supported one, the stronger on a tie (`medium` on `gemini-3.1-pro` becomes `high`). The result is cached for one hour; `models.py` provides an emergency fallback when `agy models` fails. Hermes' own `xhigh` and `max` map to `high`. An `-xhigh` variant that `agy models` reports (an incorrect duplicate of the real effort variants, issue #47 in `soyelmismo/hermes-antigravity-subscription`) folds into its base model's `high` entry and is never listed as a separate bare-name model.

> **Claude Model Aliases**: Requests for `claude-sonnet-5-5` or `claude-opus-5-5` resolve dynamically if present in the user's `agy models` catalog; if the account lacks them, they gracefully fall back to `claude-sonnet-4-6` and `claude-opus-4-6-thinking`.

> **Trajectory Persistence & Context Length**: Multi-turn sessions persist across worker restarts via `agy --conversation <id>`, sending only incremental deltas on each turn. This bypasses `agy`'s single-turn 100,000-token prompt trimmer. The plugin declares 239,000 tokens to Hermes (configurable via `HERMES_ANTIGRAVITY_CONTEXT_LENGTH` or `ANTIGRAVITY_CONTEXT_LENGTH`), ensuring Hermes auto-compaction triggers safely below `agy`'s internal checkpoint threshold (239,616 tokens / 256k - 16k output tokens) and preserves sovereign context control. Conversation databases are strictly isolated inside the worker's private temp directory and automatically purged on session resets (`/new`).

> **Persistent main-agent conversations**: main-agent turns on Gemini routes (a prompt-cache scope and the `assistant_tool` write origin) keep one agy conversation per Hermes conversation in a per-profile persistent home that is never purged, so gateway restarts and recreated clients resume it with `--conversation` and send only the messages after the last reply. A record per conversation holds the agy conversation id, fingerprints of the last reply and of the request it answered, a hash of the system prompt (without its `Model:` and `Provider:` lines), the model, the tools hash, the conversation size and a commit token. The last reply matches either as agy streamed it or as Hermes stored it: repeated tool calls (same name and arguments, which agy emits when a turn runs a second model step) count once, as Hermes keeps one, and the stored version applies Hermes' own steps in its order: blank tool arguments become `{}`, a `tool_call` batch of local tools is split into one call per entry, `delegate_task` calls past Hermes' concurrency limit are dropped, then repeated calls; its text is the reply after Hermes' reasoning stripping and secret redaction. If Hermes' helpers cannot be imported, the log shows one warning and such replies refresh the conversation instead of resuming it. Any mismatch (no record, model, tools or system-prompt change, over 360,000 tokens, a different last assistant message or request, a failed resume, an earlier failed turn) starts a fresh agy conversation seeded from the history in as many messages as it needs: context-only parts, each answered internally and never shown, then a final part carrying the latest request and its whole active tool loop. When Hermes re-sends the request whose reply it did not keep (it retries a tool call whose arguments it cannot parse or repair without storing that reply), the log gives the reason as "last reply not kept (same request re-sent)" instead of "fingerprint mismatch"; that turn still refreshes, because agy's conversation holds the discarded reply. Any successful reply to a context-only part that runs no native tool is accepted, whatever its text; if one is rejected anyway, the turn restarts from a single packed message instead of failing. After two parts rejected for running a native tool (other rejections are transient and not counted), that conversation's rebuilds use a single message; a rebuild whose parts are all accepted resets the count, and the single-message mode lapses seven days after the last counted rejection. A rebuild is capped at an estimated 200,000 tokens, well below the refresh threshold. The system prompt, any compaction summary or preserved objective (Hermes' `[CONTEXT COMPACTION` handoff, LCM-X summary blocks) and the active tool loop are always kept; only ordinary history beyond the cap is dropped, oldest first, behind an omission marker and with a warning in the log. When the latest request and its tool loop still exceed one message with every old tool result stubbed, the older steps of the loop are carried by the context-only parts before the final part (the newest entries and the request stay in the final part), the same way an oversized resume delta is split; one-shot prompts have no parts and still refuse. A single packed message that cannot hold every summary keeps the newest summary pieces, cuts the next one to the room left (marked `[summary truncated to fit]`) and gives ordinary history only what summaries leave. Old tool output is cut to a stub as in the one-message prompt, and more of it when a long active tool loop would not otherwise fit. Claude routes stay on the per-client path, because agy checkpoints Claude conversations at about 239,616 tokens, below the refresh threshold. Background review, side questions and auxiliary calls keep the one-shot path; a one-shot that has to omit history logs a warning. Delegated agents run as main agents of their own Hermes conversations, so each child gets its own persistent record and conversation, keyed by its own scope and removed by the same 14-day idle collection. Hermes gives every sibling subagent one shared `sub_<hash>` cache scope; the plugin narrows that scope to the child's own session id (`sub_<hash>:<session_id>`) before it becomes the conversation key, so siblings never share one agy conversation (which made each turn wait 30 s on the other's lock and then fall back to a one-shot, and each child's history invalidate the other's fingerprints). For persistent turns the plugin reports to Hermes, as `prompt_tokens`, the estimated size of Hermes' own request (what sending its whole history fresh would cost), not agy's accumulated conversation; agy's size stays in the record and drives the refresh. Hermes therefore compacts its own history on its own measure, counting tool output in full as Hermes and LCM-X do. A compaction normally does refresh the agy conversation too: Hermes rebuilds its system prompt at every compaction (reloading memory from disk), so the next turn starts a fresh agy conversation from the compacted history with "system prompt changed" (unless `ANTIGRAVITY_REFRESH_ON_SYSTEM_CHANGE=0`). Between compactions Hermes replays the stored system prompt verbatim, so turns resume; a compaction that leaves the system prompt byte-identical keeps agy's detailed conversation until the 360,000-token refresh, which then also rebuilds from the compacted history. Hermes' compaction threshold must therefore stay below the rebuild cap (`ANTIGRAVITY_REFRESH_MAX_TOKENS`, 200,000 by default), for example 15% of the 1,000,000-token window (150,000), so a rebuild keeps all of it; set it per provider with `compression.model_thresholds: {"antigravity-subscription-directsdk:gemini": 0.15}` so other providers keep their own threshold. The refresh threshold is independent of it. Every stdin write stays under agy's 180,000-byte limit, so Gemini routes declare a 1,000,000-token window instead of the old 75,000-token single-turn cap. `/new` starts a new record. A conversation's database, `brain/` transcript directory and annotations are deleted when its record is replaced or after 14 days idle; agy logs over 3 days old, implicit-context and crash files over 14 days old, and conversations, transcripts and lock files that no record names and nobody touched for a day are collected on refresh. A persistent turn whose stream nobody reads for `ANTIGRAVITY_PERSIST_ABANDON_SECONDS` is stopped and its conversation lock released.
>
> **Rollback**: the fork reports version `1.0.29+persist.5`. To roll back, reinstall upstream `1.0.29` (or set the model back to a Claude route or a non-scope caller) and restart the gateway; the per-client path is unchanged. Set Hermes' declared context back to 239,000 tokens if you raised it for this fork. The persistent state stays behind in `$HERMES_HOME/antigravity-persist` (records, locks and the persistent agy home with its conversation databases and transcripts); remove it after the rollback if you do not plan to return. It holds conversation content, so delete it rather than leave it in a synced folder. Its `home/Library/Keychains` entry is a symlink to your real keychain directory: unlink it before removing the directory tree.

### Prompt recovery and delivery diagnostics

Tool-result turns restate the latest real user request in both full prompts and
worker deltas. Empty-response recovery nudges remain in the transcript, but do not
replace that request as the active objective. The provider recognizes the exact
known core nudge when private message markers have been stripped by the transport.
A new real user message still supersedes the previous objective.

Output-token-limit errors are retryable server errors without context compression.
Trajectory/context exhaustion continues to request compression.

The delivery warning from `delivery.py` is a heuristic, not a delivery guarantee.
It compares only fresh-context full sends on the same model/effort route. Worker
deltas and concurrent oneshots are excluded because their character counts cannot
be compared with whole-context usage. Cached input counts toward the diagnostic,
without changing the usage reported to Hermes. Missing usage does not erase the
previous valid sample. Set `ANTIGRAVITY_DISABLE_DELIVERY_WATCH=1` to disable it.

Blind spots: the first request, stable-size truncation, and normal incremental tool
loops. Changes in text density can still cause false positives. This warning does
not prevent or repair the upstream tail truncation tracked in
[issue 29](https://github.com/soyelmismo/hermes-antigravity-subscription/issues/29).
Split large single-shot inputs or use a provider that delivers them intact.

Every completed turn logs one INFO line, `Antigravity turn cache:`, with how it
was sent (`resume`, `refresh`, `one-shot`, `worker-delta`, `worker-full`), the
first model step's `input` and `cache_read` tokens, the hit rate
`cache_read / (input + cache_read)` (agy's `input_tokens` excludes cache reads),
the seconds since the conversation's previous turn ended (`gap`, from the
persistent record across processes, `n/a` when unknown), and the step count with
whole-turn totals when a turn has several steps. Context-only refresh parts log
their own totals in the restore line.
Reasoning text in `stream-json` remains blocked upstream: `agy` exposes no flag for it
([issue 31](https://github.com/soyelmismo/hermes-antigravity-subscription/issues/31)).

### Model Compatibility

`agy` embeds its own system prompt ("you are Antigravity, you have `run_command`, `view_file`, ...") before the plugin's preamble. Some models obey `agy`'s prompt over the plugin's `<tool_call>` protocol and invoke native tools, which headless mode soft-denies. The plugin detects this and terminates the stream, but the turn is lost.

| Model | `<tool_call>` Protocol | Notes |
| :--- | :--- | :--- |
| `gemini-3.8-flash` | Follows | Tested with full toolset (~40 tools) |
| `gemini-3.7-flash` | Follows | Tested with full toolset |
| `gemini-3.6-flash` | Ignores | Goes native even with a single tool schema |
| `gemini-3.1-pro` | Follows | Tested with full toolset |
| `claude-opus-4-6-thinking` | Follows | Tested with full toolset |
| `claude-sonnet-4-6` | Partial | Works with moderate toolsets (tested up to 10 tools); refuses or flips to native with large toolsets (~40 tools) |
| `gpt-oss-120b` | Follows | Tested with full toolset |

Models that ignore the protocol attempt `agy`'s native `RunCommand`/`WriteToFile` steps. The plugin neutralizes these (stream watcher kills the process), but every tool-using turn fails. This is an upstream `agy` limitation: the persona prompt is embedded in the closed binary with no configuration surface to suppress it.

---

## Environment passed to `agy`

Hermes often runs with gateway and dashboard secrets in its environment (`SLACK_BOT_TOKEN`, `TELEGRAM_BOT_TOKEN`, `*_API_KEY`, ...). `agy` is a closed-source binary and does not need any of them, so by default the child environment is the parent environment **minus credential-looking variables**: names containing `TOKEN`, `SECRET`, `PASSWORD`, `API_KEY`, `ACCESS_KEY`, `PRIVATE_KEY`, `CREDENTIAL(S)`, `AUTH`, `WEBHOOK`, `DSN` or `COOKIE`, and database/broker URLs (`DATABASE_URL`, `REDIS_URL`, `MONGO_URI`, ...). `SSH_AUTH_SOCK`, proxy and certificate variables are kept.

This default is a **name heuristic**: it cannot know what an arbitrarily named variable holds. For a guarantee of exactly what `agy` sees, use strict mode.

| Variable | Effect |
| :--- | :--- |
| `ANTIGRAVITY_ENV_PASSTHROUGH` | Comma-separated names to keep even if they look like credentials. |
| `ANTIGRAVITY_ENV_STRICT` | `1`, `true`, `yes` or `on`: pass only the baseline below plus `ANTIGRAVITY_ENV_ALLOWLIST` and `ANTIGRAVITY_ENV_PASSTHROUGH`. |
| `ANTIGRAVITY_ENV_ALLOWLIST` | Comma-separated names to add in strict mode. |

Strict baseline: `PATH`, `LANG`, `LANGUAGE`, `LC_*`, `TZ`, `TERM`, `TMPDIR`/`TEMP`/`TMP`, `HTTP_PROXY`, `HTTPS_PROXY`, `NO_PROXY` (and their lowercase spellings on POSIX), `SSL_CERT_FILE`, `SSL_CERT_DIR`, `SSH_AUTH_SOCK`, `DBUS_SESSION_BUS_ADDRESS` and `XDG_RUNTIME_DIR` (Linux keyring sign-in), `SYSTEMROOT`, `WINDIR`, `COMSPEC`, `PATHEXT` (Windows), `AGY_CLI_DISABLE_AUTO_UPDATE` and `AGY_CLI_MODEL_API_MAX_RETRIES`. Names are matched case-insensitively on Windows.

---

## Security Model

```
┌─────────────────────────────────────────────────────────────┐
│                        Hermes Agent                         │
│  - Prompts and system instructions                          │
│  - Tool definitions and approvals                           │
│  - Host execution                                           │
└──────────────┬───────────────────────────────▲──────────────┘
               │ Prompt + tool schemas         │ Text with <tool_call> tags
               │                               │ parsed into completion chunks
┌──────────────▼───────────────────────────────┴──────────────┐
│       Antigravity Subscription DirectSDK Plugin             │
│                                                             │
│  1. Preamble tells the model to emit tool tags in text.     │
│  2. Omits --dangerously-skip-permissions to deny agy tools. │
│  3. Stream watcher kills agy if it emits a tool step.       │
│  4. Runs in private temp dir to ignore rules files.         │
└──────────────────────────────┬──────────────────────────────┘
                               │ Stdin / stdout (NDJSON pipes)
┌──────────────────────────────▼──────────────────────────────┐
│               Local `agy` CLI binary (Go)                   │
└─────────────────────────────────────────────────────────────┘
```

## Multimodal media

Image, video and audio attachments are embedded natively: the plugin materializes each attachment (local path, `file://` URI or remote URL) to a cache file and references it in the prompt as `[Image](/abs/path)`, which `agy` reads through its native `read_file` tool and uploads to Google as real pixels. No transcription, no auxiliary descriptions.

Hardening of the materialization path (`prompt.py`):

- Remote downloads only from publicly fetchable hosts: loopback, private, link-local, reserved, multicast and metadata addresses are refused, re-validating every redirect hop.
- Downloads stream to a `.part` file with a hard cap (25 MB) and are renamed into the cache only after passing the cap.
- Only `image/*`, `video/*` and `audio/*` content types are accepted; local paths and `file://` URIs must carry a known media extension. Rejected media is dropped fail-closed, never degraded to a raw reference.
- The cache lives under Hermes' own home (`get_hermes_home()/cache/agy_media`) and files are deleted when the session closes.

`agy` reads `settings.json` permissions only at spawn. When a turn references media the live worker's permission set does not cover, the plugin writes exact `read_file(<path>)` rules and respawns the worker with `--conversation`, preserving the agy conversation (verified end to end: red image on turn 1, worker respawn, blue image on turn 2, both read natively). Only the request that owns the worker turn may recycle it: a concurrent oneshot merges its rules into `settings.json` for its own spawn without terminating the active worker, already-authorized media skips the rewrite, and a settings failure releases the turn without discarding a healthy conversation.

The plugin also declares vision capability to Hermes' image router (`agent/models_dev` canonical schema): `gemini-*` and `claude-*` model ids (any effort suffix, aliases resolved, future families included) advertise `supports_vision`, so with `agent.vision_capability_first: true` user-attached images attach natively to the plugin's models and the configured `auxiliary.vision` describer stays reserved for text-only models. The declaration is prefix-based and does not depend on the agy model catalog being warm.

## Ephemeral sessions and cleanup

Every client runs `agy` with an isolated `HOME` inside a temp dir (`hermes_agy_*`); the user's real `~/.gemini` sessions, conversation index and brain are never touched. Cleanup layers:

1. `close()` kills the worker and removes the temp dir plus any materialized media files.
2. A Linux `/proc` sweep on client init (`reap_orphaned_plugin_workers`) terminates leftover plugin workers whose owning temp dir was already deleted — a Hermes process that dies without `close()` would otherwise leave an orphaned worker (PPID 1) holding a conversation open on the account; a 17-hour orphan was observed tangling other sessions' turns (2026-11-11).
3. Leftover temp dirs under Hermes' scratch are pruned by the normal 24h idle sweep.

Hermes Stop calls the client's `cancel()` hook to terminate its worker and concurrent
oneshots. Cancellation rejects buffered output and prevents automatic retries of the
stopped request. It retires that request client: Hermes poisons its request slot and
uses a fresh client for the next turn, sending the current transcript once without
resuming the stopped agy conversation. Workspace and media deletion remain the
responsibility of the owner's later `close()`. Inside an asyncio event loop, process
cleanup runs on a dedicated daemon thread.

Footprint is ~14 MB per live session (conversation DBs and logs). Nothing persists on disk after close, and nothing is created server-side beyond the account's normal conversations.

Multiple agy sessions on one account contend for the shared OAuth token: whoever refreshed last wins, and the loser logs "You are not logged into Antigravity" / "error getting token source" and produces no result. On keyring-only hosts, a transient keyring timeout (e.g. `Keyring SaveToken timed out after 5s`) also makes `agy` write `cache/*-keyring-unavailable` inside the isolated home and skip the keyring for 60 minutes, causing every spawn to abort with `authentication required` / `authentication failed or timed out`. The plugin re-syncs the isolated token (or clears stale `*-keyring-unavailable` markers when no file-based token exists) before every spawn and retries a turn once when these auth-failure signatures appear. Concurrent cascades are serialized server-side by subscription capacity: a second simultaneous session can surface a 503 "No capacity available" until the first turn finishes.

---

## Requirements

1. **Antigravity CLI**:
   `agy` must be installed and authenticated on the system.
   ```bash
   agy --version
   ```
2. **Hermes Agent**:
   Version `0.21.0` or higher.
   ```bash
   hermes --version
   ```

> **Optional: Linux keyring detection.**
> On Linux with a D-Bus session, `agy` keeps its session in the freedesktop
> Secret Service instead of a token file (credentials `service`/`gemini` +
> `username`/`antigravity`, the go-keyring convention). Detection uses
> `secret-tool`, falling back to `python3` with `secretstorage` when the CLI is
> absent or cannot answer (missing, spawn failure, timeout or non-zero exit).
> `secret-tool` prints the credential on its own stdout, so the plugin closes
> that stream and reads only the attribute lines on stderr; the scripted
> fallback reads attributes and labels and never asks for the secret. Either way
> the plugin never receives the stored secret. Installing `secret-tool` is not
> strictly neutral: the CLI path answers on the exact attribute pair, while the
> scripted path additionally matches a credential whose go-keyring label embeds
> "antigravity". Headless systems without a D-Bus session keep using the token-file
> path, so nothing extra is required there.
> ```bash
> command -v secret-tool   # optional: faster than the python3 fallback
> ```
> Install it with `libsecret-tools` (Debian/Ubuntu) or `libsecret` (Fedora/Arch).

> **SSH session variables.**
> `agy` switches to file-based token storage when it detects `SSH_CONNECTION`,
> `SSH_CLIENT`, or `SSH_TTY`. When no token file exists (credential lives in the
> OS keyring), the plugin strips these variables from the child environment so
> `agy` uses keyring authentication instead of failing. `SSH_AUTH_SOCK` is
> preserved. When a token file exists, the environment is unchanged.

> **macOS keychain.** On macOS `agy` keeps its session in the login keychain
> (a generic password with service `gemini` and account `antigravity`).
> Detection runs `/usr/bin/security find-generic-password` without `-g` or
> `-w`, which prints only the item's attributes, so the plugin never receives
> the secret and no keychain prompt appears. The keychain is found through
> `$HOME/Library/Keychains`, so the plugin links that directory into the
> isolated HOME it gives `agy`; otherwise the child `agy` would ask you to log
> in again. Nothing extra is required. Setting `ANTIGRAVITY_CONFIG_DIR` turns
> both off and keeps the token-file path.

---

## Configuration

### Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `HERMES_ANTIGRAVITY_CONTEXT_LENGTH` | `239000` | Override the declared context window (tokens). Also checks `ANTIGRAVITY_CONTEXT_LENGTH`. Hermes triggers auto-compression based on this value (e.g. at 75% threshold, ~179k tokens). |
| `ANTIGRAVITY_COMMAND` | `agy` | Path to the `agy` binary. Also checks `AGY_CLI_PATH` and `ANTIGRAVITY_CLI_PATH`. |
| `ANTIGRAVITY_ARGS` | (none) | Extra arguments to pass to the `agy` subprocess. |
| `ANTIGRAVITY_CONFIG_DIR` | (none) | Override the config directory, bypassing keyring and token-file detection. |
| `ANTIGRAVITY_DEBUG_PROMPT_DIR` | (none) | Directory to dump outgoing prompts sent to `agy` for offline diagnosis. |
| `ANTIGRAVITY_PERSIST_DIR` | `$HERMES_HOME/antigravity-persist` | State directory for persistent main-agent conversations: the persistent agy home, per-conversation records (0600) and lock files. |
| `ANTIGRAVITY_REFRESH_SIZE_TOKENS` | `360000` | Size of the persistent agy conversation (last step's input plus cache read) above which the next turn starts a fresh conversation rebuilt from the Hermes history. Independent of Hermes' compaction threshold, which must instead stay below `ANTIGRAVITY_REFRESH_MAX_TOKENS` (persistent turns report Hermes' own request size to Hermes). |
| `ANTIGRAVITY_REFRESH_MAX_TOKENS` | `200000` | Estimated-token cap on one refresh rebuild (every context-only part plus the final part). History beyond it is dropped oldest first with a warning. Clamped to 75% of `ANTIGRAVITY_REFRESH_SIZE_TOKENS` so a rebuild never lands next to the refresh threshold. |
| `ANTIGRAVITY_REFRESH_ON_SYSTEM_CHANGE` | `1` | Start a fresh persistent conversation when the system prompt changes (ignoring its `Model:` and `Provider:` lines), so newly deployed instructions take effect. `0` keeps resuming with the instructions the conversation was seeded with. |
| `ANTIGRAVITY_PERSIST_ABANDON_SECONDS` | `180` | Stop a persistent turn whose stream nobody has read for this long and release its conversation lock, so later turns do not wait for garbage collection. A consumer blocked inside a read is never counted as idle. `0` or a negative value disables it. |
| `ANTIGRAVITY_WORKER_IDLE_SECONDS` | `900` | Terminate the persistent `agy` worker after this many seconds without a finished turn. The next turn starts a fresh worker with the full prompt. `0` or a negative value disables the bound. |
| `ANTIGRAVITY_WORKER_ABANDON_SECONDS` | one idle window | Terminate a worker that stays silent **and** burns no CPU for this long while its turn still holds the worker lock — the state an abandoned stream leaves behind, because its `finally` runs only when the reference cycle is collected. Silence alone is not enough: a live turn can be quiet for minutes while it reasons, and callers may set a read deadline longer than the grace, so the check also requires under `1` CPU-second of progress since the worker last spoke (Linux only, `/proc/<pid>/stat`; where CPU time cannot be read the worker is left alone). The default is one idle window floored at one read deadline plus a minute (`360`); an explicit value is honoured verbatim. `0` or a negative value disables the check and restores the old re-arm-forever behaviour. |
| `ANTIGRAVITY_PROXY` | (none) | Proxy URL (e.g. `http://127.0.0.1:8080` or `socks5h://127.0.0.1:1080`) agy's subprocess should use. Sets `HTTP(S)_PROXY` and `ALL_PROXY` (both casings) and adds loopback to `NO_PROXY`. Unset means agy inherits the parent process's proxy environment unchanged. |
| `ANTIGRAVITY_ENV_PASSTHROUGH` | (none) | Comma-separated variable names to preserve in the child environment even if they match secret heuristics. |
| `ANTIGRAVITY_ENV_STRICT` | `false` | When enabled (`1`, `true`), only passes variables from `ANTIGRAVITY_ENV_ALLOWLIST` plus a minimal runtime baseline. |
| `ANTIGRAVITY_ENV_ALLOWLIST` | (none) | Additional variables to pass through when `ANTIGRAVITY_ENV_STRICT` is active. |

---

## Installation

Install through the Hermes plugin manager:

```bash
hermes plugins install https://github.com/soyelmismo/hermes-antigravity-subscription
hermes plugins enable antigravity-subscription-directsdk
```

Or clone into the local plugins folder:

```bash
git clone https://github.com/soyelmismo/hermes-antigravity-subscription.git \
  ~/.hermes/plugins/antigravity-subscription-directsdk

hermes plugins enable antigravity-subscription-directsdk
```

> **Keeping this fork installed**: the fork's version `1.0.29+persist.5` sorts below any later upstream release, so an unpinned install from the upstream URL would be replaced by a plugin update. Install the fork pinned to an exact commit, which Hermes' update check reports as pinned and never moves on its own:
>
> ```bash
> hermes plugins install <fork-git-url> --ref <40-character-commit-sha> --force
> hermes plugins check-updates   # lists it as "pinned @ <sha>"
> ```
>
> A copy placed straight into the plugins folder has no install provenance and is never auto-updated either. Moving the pin later takes an explicit reinstall with a new `--ref`.

> **Directory naming tip**: Hermes Agent discovers plugins by scanning directories in `~/.hermes/plugins/` alphabetically. If you keep backup copies (such as `antigravity-subscription-directsdk.backup`), place them outside `~/.hermes/plugins/` so a later-sorting directory does not override the active plugin.

---

## Usage

### Interactive model picker

Open the model picker inside Hermes:

```text
/model
```

Select **Antigravity Subscription DirectSDK**, then pick a model and effort level.

### Command line flag

```bash
hermes --provider antigravity-subscription-directsdk --model gemini-3.8-flash
```

### Configuration file

Add to `~/.hermes/config.yaml`:

```yaml
agent:
  provider: antigravity-subscription-directsdk
  model: gemini-3.8-flash
  reasoning_effort: high
```

### Subscription Quota & Usage Tracking

The provider profile implements `fetch_account_usage()`, exposing subscription quota limits to Hermes `/usage`, the TUI status bar, and the desktop app via `AccountUsageSnapshot`.

Note: Custom plugin tools and slash commands are not available for `kind: model-provider` plugins because Hermes core skips calling `register(ctx)` for model providers (`hermes_cli/plugins_discovery.py:286`, `hermes_cli/plugin_validate.py:253-258`). All quota visibility is provided through the native `fetch_account_usage()` interface.

Quota queries execute `agy -p "/usage" --output-format json` under an isolated HOME environment without consuming any model tokens or inference turns. Results are cached thread-safely for 60 seconds. Refreshes use single-flight execution so concurrent callers share a single subprocess. An unforced query failure serves the stale cache. Distinct quota groups reported by `agy` (such as Gemini 4 Argon on paid plans alongside pooled Gemini Models) retain distinct labels in `/usage`.

---

## Tests

Run the test suite:

```bash
PYTHONPATH=/usr/local/lib/hermes-agent:. pytest
```

The suite is hermetic. `conftest.py` isolates two host facts that would
otherwise decide which copy of the plugin answers `get_provider_profile()`:

- `$HERMES_HOME/plugins/` may hold another copy of this plugin, for example on a
  development box where the plugin is installed. Hermes discovers it on the
  first lookup and re-registers it under the same name, so field differences
  between the two copies fail assertions that pass on a clean checkout.
- The repository root is itself a Python package, because the plugin entry
  point is `__init__.py`. pytest imports it while collecting and the test
  modules import it again under their own names. Each import runs
  `register_provider()` and the registry is last-writer-wins, so which copy
  answers depends on collection order.

`HERMES_HOME` is pointed at an empty throwaway directory for the first case,
and the source tree's profile is re-registered before every test for the
second.

---

## License

MIT

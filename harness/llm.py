"""OpenRouter chat client with tool-calling + accurate per-call USD cost.

OpenRouter is OpenAI-API-compatible. We request usage accounting so each call
returns its real USD cost; if a model/route omits it we fall back to the model's
token pricing from /api/v1/models. A MockClient lets the harness be tested
end-to-end with no API key.
"""
from __future__ import annotations

import json
import os
import pathlib
import time

import httpx

BASE = "https://openrouter.ai/api/v1"


def _load_dotenv():
    """Load KEY=VALUE lines from .env (harness/ then repo root) into the
    environment without overriding already-set vars. No dependency required."""
    here = pathlib.Path(__file__).resolve()
    for base in (here.parent, here.parent.parent):
        p = base / ".env"
        if not p.is_file():
            continue
        for line in p.read_text().splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
                v = v[1:-1]
            os.environ.setdefault(k.strip(), v)


_load_dotenv()


class OpenRouterClient:
    def __init__(self, model, api_key=None, timeout=600, max_retries=4, provider=None,
                 max_tokens=24000):
        self.model = model
        self.key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not self.key:
            raise RuntimeError("OPENROUTER_API_KEY not set (export it or pass api_key=).")
        self.timeout = timeout
        self.max_retries = max_retries
        self.provider = provider  # pin OpenRouter inference provider (e.g. "DeepSeek")
        # Default per-turn output cap. Reasoning models (e.g. nemotron-3-ultra) emit
        # ALL completion tokens as reasoning and, with no cap, generate unboundedly
        # past the HTTP timeout -> every turn times out and the worker stalls with an
        # empty trace. A generous explicit cap lets them reason-then-act in one turn
        # (verified: ~26 reasoning tokens then a proper tool_call) while bounding the
        # worst case. Callers can still override per-call via chat(max_tokens=...).
        self.max_tokens = max_tokens
        self._price = None  # (prompt_per_tok, completion_per_tok) fallback
        self._client = httpx.Client(timeout=timeout)

    def _headers(self):
        return {"Authorization": f"Bearer {self.key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://localhost/neurogolf",
                "X-Title": "NeuroGolf Harness"}

    def _pricing(self):
        if self._price is not None:
            return self._price
        self._price = (0.0, 0.0)
        try:
            r = self._client.get(f"{BASE}/models", headers=self._headers())
            for m in r.json().get("data", []):
                if m.get("id") == self.model:
                    p = m.get("pricing", {})
                    self._price = (float(p.get("prompt", 0)), float(p.get("completion", 0)))
                    break
        except Exception:  # noqa: BLE001
            pass
        return self._price

    def _cost(self, usage):
        if not usage:
            return 0.0
        if usage.get("cost") is not None:
            return float(usage["cost"])
        pp, cp = self._pricing()
        return usage.get("prompt_tokens", 0) * pp + usage.get("completion_tokens", 0) * cp

    def chat(self, messages, tools=None, temperature=0.3, max_tokens=None,
             on_progress=None, logger=None):
        """Return {'message': {...}, 'cost': float_usd, 'usage': {...}}.

        max_tokens=None lets the model use its full output budget (no cap).
        on_progress/logger are accepted for API parity with the MiniMax client;
        this non-streaming OpenRouter client ignores them.
        """
        body = {"model": self.model, "messages": messages,
                "temperature": temperature, "usage": {"include": True}}
        mt = max_tokens if max_tokens is not None else self.max_tokens
        if mt is not None:
            body["max_tokens"] = mt
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        if self.provider:
            # Pin a specific OpenRouter inference provider (no fallback) -> cheapest route.
            # data_collection:"allow" permits providers that may log/train on prompts (e.g.
            # first-party DeepSeek), which is the cheapest tier and fine for this project.
            body["provider"] = {"order": [self.provider], "allow_fallbacks": False,
                                "data_collection": "allow"}
        last = None
        for attempt in range(self.max_retries):
            try:
                r = self._client.post(f"{BASE}/chat/completions",
                                      headers=self._headers(), json=body)
                if r.status_code in (429, 500, 502, 503, 520, 524):
                    last = f"HTTP {r.status_code}: {r.text[:200]}"
                    time.sleep(2 ** attempt)
                    continue
                r.raise_for_status()
                try:
                    data = r.json()
                except ValueError:
                    # Malformed / non-JSON body (e.g. SSE chunks or a gateway
                    # error page). Treat as transient and retry rather than
                    # letting it abort the whole task.
                    last = f"non-JSON body: {r.text[:200]!r}"
                    time.sleep(2 ** attempt)
                    continue
                if "error" in data:
                    raise RuntimeError(f"OpenRouter error: {data['error']}")
                try:
                    msg = data["choices"][0]["message"]
                except (KeyError, IndexError, TypeError):
                    last = f"unexpected response shape: {str(data)[:200]}"
                    time.sleep(2 ** attempt)
                    continue
                usage = data.get("usage", {})
                return {"message": msg, "cost": self._cost(usage), "usage": usage}
            except httpx.HTTPError as e:
                last = str(e)
                time.sleep(2 ** attempt)
        raise RuntimeError(f"OpenRouter call failed after {self.max_retries} retries: {last}")


class MiniMaxClient:
    """Direct MiniMax endpoint (OpenAI-compatible). Used for M3 via --minimax.

    Differences from OpenRouter: own base URL + MINIMAX_KEY, `max_completion_tokens`
    instead of `max_tokens`, an adaptive `thinking` toggle (M3 is a reasoning
    model), reasoning returned in `reasoning_content`/`reasoning_details` (we
    normalize `reasoning_content` -> `reasoning` so the monitor/trace pick it up),
    and token-based cost (MiniMax doesn't return a per-call USD figure)."""
    BASE = "https://api.minimax.io/v1"
    # Token Plan quota endpoint (5-hour + weekly rolling windows). Returns each
    # model's remaining quota and the absolute window end_time, so on a 429 we can
    # sleep exactly until the window refreshes instead of guessing.
    REMAINS_URL = "https://www.minimax.io/v1/token_plan/remains"
    RATE_BUFFER = 20         # extra seconds slept past the reset so the window has rolled
    MAX_SLEEP = 6 * 3600     # cap a single wait; a weekly-cap reset (days away) exceeds this -> give up
    MAX_RATE_CYCLES = 4      # how many 429-sleep-retry cycles before giving up on a call
    # Subscription key draws from the Token Plan -> no per-call USD billing, so we
    # report cost 0 (the USD budget never throttles M3). Flip SUBSCRIPTION=False
    # to fall back to pay-as-you-go pricing for cost tracking.
    SUBSCRIPTION = True
    PRICE_IN = 0.30 / 1e6
    PRICE_OUT = 1.20 / 1e6

    # NOTE: we used to cap per-turn output at MAX_OUT=32768 to bound generation
    # time. That was a mistake: M3's adaptive thinking routinely exceeds it, so
    # turns got truncated MID-REASONING -- the cut-off response carried no
    # tool_calls, the agent loop's empty-reply guard saw two such turns in a row
    # and ended the run, and _force_handoff then wrote an "unsolved" synthesis.
    # i.e. a token cap masqueraded as "the model gave up" (see task005). Streaming
    # already keeps the connection alive (each chunk resets the read timeout), so
    # there is no timeout reason to cap. We now leave output UNCAPPED unless an
    # explicit max_tokens is passed.
    #
    # SEPARATE mechanism (do NOT confuse with the MAX_OUT mistake): a mid-turn
    # REASONING interrupt. M3 sometimes spirals -- 150K+ chars of circular
    # "Hmm/Wait/Actually" in one turn, never acting (it even derived the correct
    # rule for task058 then talked itself out of it). If a turn streams more than
    # REASON_CAP_CHARS of pure thinking/content WITHOUT having started ANY tool
    # call, we abort the stream and return what we have, flagged `interrupted`.
    # Crucially this only fires BEFORE the first tool-call delta, so it can never
    # truncate a tool call (the bug that killed MAX_OUT). The agent loop then
    # injects a "stop reasoning, act now" nudge and continues -- it is NOT counted
    # as an empty reply. 0 disables. (~4 chars/token.)
    # TUNED DOWN 2026-06-06 (384000->128000, ~32K tokens): for these tasks BREADTH of
    # verified experiments beats DEPTH of one reasoning chain -- M3 would spiral 20+ min
    # on a single turn (task377: 40K tokens, never acting) under the old 96K cap. 32K tokens
    # (Richard's call) is ample for a thorough round of analysis; past that, the model should
    # TEST an idea (check_rule/quick_test) rather than keep deducing. It's a SOFT interrupt
    # (nudge + continue, fires only before the first tool call), so the model can resume
    # thinking next turn -- it just can't marathon-reason without ever testing. Raise if it
    # starts acting on half-baked ideas; lower if spirals persist.
    REASON_CAP_CHARS = 128000

    def __init__(self, model="MiniMax-M3", api_key=None, timeout=300, max_retries=4):
        self.model = model
        self.key = api_key or os.environ.get("MINIMAX_KEY")
        if not self.key:
            raise RuntimeError("MINIMAX_KEY not set (put it in .env or export it).")
        self.timeout = timeout
        self.max_retries = max_retries
        self._client = httpx.Client(timeout=timeout)

    def _headers(self):
        return {"Authorization": f"Bearer {self.key}",
                "Content-Type": "application/json"}

    def _cost(self, usage):
        if self.SUBSCRIPTION or not usage:
            return 0.0  # subscription billing: not paying per call
        return (usage.get("prompt_tokens", 0) * self.PRICE_IN +
                usage.get("completion_tokens", 0) * self.PRICE_OUT)

    def chat(self, messages, tools=None, temperature=0.3, max_tokens=None,
             on_progress=None, logger=None):
        """STREAMING chat. M3's adaptive thinking can run for many minutes; a
        non-streaming POST would block until the whole generation lands and trip
        the read-timeout mid-flight. Streaming keeps the connection alive (each
        chunk resets the read timeout) and matches how fast clients (OpenCode)
        call it. We reassemble the deltas into one OpenAI-style message, and call
        on_progress(info) as tokens arrive so the logs/monitor update live.

        On a 429 (Token Plan quota exhausted) we capture the response headers and
        the exact window-reset time, log them via `logger` (-> trace.jsonl), then
        SLEEP until the quota window refreshes and retry -- so a batch that hits
        the cap mid-run pauses and resumes rather than failing the tasks. 5xx /
        network errors keep the short exponential backoff."""
        body = {"model": self.model, "messages": messages, "temperature": temperature,
                "thinking": {"type": "adaptive"}, "stream": True,
                "stream_options": {"include_usage": True}}
        if max_tokens is not None:          # uncapped by default (see class note)
            body["max_completion_tokens"] = max_tokens
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        last = None
        transient = 0           # 5xx/network retry counter (short backoff)
        rate_cycles = 0         # 429 sleep-until-reset counter
        while True:
            try:
                msg, usage, err, interrupted = self._stream_once(body, on_progress)
            except httpx.HTTPError as e:
                err, msg, usage, interrupted = str(e), None, None, False
            if not err:
                return {"message": msg, "cost": self._cost(usage), "usage": usage,
                        "interrupted": interrupted}
            if isinstance(err, dict) and err.get("http") == 429:
                rate_cycles += 1
                wait, info = self._rate_limit_wait(err)
                info["cycle"] = rate_cycles
                if logger:
                    try: logger({"turn": None, **info})   # durable -> trace.jsonl
                    except Exception: pass                # noqa: BLE001
                if wait is None or wait > self.MAX_SLEEP or rate_cycles > self.MAX_RATE_CYCLES:
                    last = f"rate limited (429); wait={wait} exceeds cap/unknown -> giving up"
                    break
                self._sleep_until_reset(wait, info, on_progress)
                continue
            last = err
            transient += 1
            if transient >= self.max_retries:
                break
            time.sleep(2 ** transient)
        raise RuntimeError(f"MiniMax call failed: {last}")

    def _quota_status(self):
        """GET the Token Plan remains endpoint; return the 'general' model entry
        (current_interval_remaining_percent, end_time, weekly_*), or None."""
        try:
            r = self._client.get(self.REMAINS_URL, headers=self._headers())
            for m in (r.json().get("model_remains") or []):
                if m.get("model_name") == "general":
                    return m
        except Exception:       # noqa: BLE001
            return None
        return None

    def _rate_limit_wait(self, err):
        """Decide how long to sleep after a 429. Prefer the exact window reset from
        the quota endpoint (interval, or weekly if that's the exhausted one); fall
        back to a Retry-After header. Returns (wait_seconds_or_None, info_dict)."""
        headers = err.get("headers", {}) or {}
        retry_after = headers.get("retry-after")
        q = self._quota_status()
        wait, reset_ms, src = None, None, None
        if q:
            wpct = q.get("current_weekly_remaining_percent")
            if wpct is not None and wpct <= 0:          # weekly cap is the binding one
                reset_ms, src = q.get("weekly_end_time"), "weekly"
            else:                                       # 5-hour interval cap
                reset_ms, src = q.get("end_time"), "interval"
            if reset_ms:
                wait = max(0.0, reset_ms / 1000.0 - time.time()) + self.RATE_BUFFER
        if wait is None and retry_after is not None:
            try: wait = float(retry_after) + self.RATE_BUFFER
            except ValueError: wait = None
        info = {"rate_limited": True, "http": 429, "source": src,
                "wait_s": round(wait, 1) if wait is not None else None,
                "reset_at": (reset_ms / 1000.0) if reset_ms else None,
                "interval_pct": q.get("current_interval_remaining_percent") if q else None,
                "weekly_pct": q.get("current_weekly_remaining_percent") if q else None,
                "retry_after": retry_after, "headers": dict(headers),
                "body": err.get("body")}
        return wait, info

    def _sleep_until_reset(self, wait, info, on_progress):
        """Sleep `wait` seconds in chunks, emitting a heartbeat each chunk so the
        monitor shows 'rate_limited, ~Ns to reset' instead of looking hung."""
        end = time.time() + wait
        while True:
            remaining = end - time.time()
            if remaining <= 0:
                break
            if on_progress:
                try:
                    on_progress({"phase": "rate_limited", "chars": 0,
                                 "tail": f"429 quota ({info.get('source')}): sleeping "
                                         f"~{int(remaining)}s until reset"})
                except Exception:       # noqa: BLE001
                    pass
            time.sleep(min(30.0, remaining))

    def _stream_once(self, body, on_progress=None):
        """One streaming attempt. Returns (message, usage, error_or_None, interrupted).
        Calls on_progress({phase, chars, tail, tools}) as deltas arrive.
        `interrupted` is True iff we cut the stream for over-reasoning (see
        REASON_CAP_CHARS) -- the message then has content/reasoning but no tool call."""
        content, reasoning = [], []
        tcs = {}            # index -> {id,type,function:{name,arguments}}
        usage = {}
        nchars = [0]
        interrupted = False

        def progress(phase, tail):
            if not on_progress:
                return
            try:
                on_progress({"phase": phase, "chars": nchars[0], "tail": tail[-200:],
                             "tools": [s["function"]["name"] for s in tcs.values()
                                       if s["function"]["name"]]})
            except Exception:  # noqa: BLE001
                pass

        with self._client.stream("POST", f"{self.BASE}/chat/completions",
                                 headers=self._headers(), json=body) as r:
            if r.status_code == 429:        # quota / rate limit: surface headers
                r.read()
                return None, {}, {"http": 429, "headers": dict(r.headers),
                                  "body": r.text[:500]}, False
            if r.status_code in (500, 502, 503, 520, 524):
                r.read()
                return None, {}, f"HTTP {r.status_code}: {r.text[:200]}", False
            r.raise_for_status()
            for line in r.iter_lines():
                line = line.strip()
                if not line:
                    continue
                if line.startswith("data:"):
                    line = line[5:].strip()
                if line == "[DONE]":
                    break
                try:
                    chunk = json.loads(line)
                except ValueError:
                    continue
                if chunk.get("usage"):
                    usage = chunk["usage"]
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                if delta.get("content"):
                    content.append(delta["content"])
                    nchars[0] += len(delta["content"])
                    progress("content", delta["content"])
                rc = delta.get("reasoning_content") or delta.get("reasoning")
                if rc:
                    reasoning.append(rc)
                    nchars[0] += len(rc)
                    progress("thinking", rc)
                for tc in delta.get("tool_calls") or []:
                    idx = tc.get("index", 0)
                    slot = tcs.setdefault(idx, {"id": None, "type": "function",
                                                "function": {"name": "", "arguments": ""}})
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["function"]["name"] = fn["name"]
                        progress("tool", fn["name"])
                    if fn.get("arguments"):
                        slot["function"]["arguments"] += fn["arguments"]
                # Over-reasoning interrupt: only BEFORE any tool call has begun, so
                # an in-progress tool call is never truncated.
                if (not tcs and self.REASON_CAP_CHARS
                        and nchars[0] > self.REASON_CAP_CHARS):
                    interrupted = True
                    progress("interrupted", "[reasoning interrupted by harness]")
                    break
        msg = {"role": "assistant", "content": ("".join(content) or None)}
        if reasoning:
            msg["reasoning"] = "".join(reasoning)
        if tcs:
            msg["tool_calls"] = [tcs[i] for i in sorted(tcs)]
        if interrupted and not usage:       # stream cut early -> estimate tokens (~4 chars/tok)
            usage = {"prompt_tokens": 0, "completion_tokens": nchars[0] // 4}
        return msg, usage, None, interrupted


def make_client(model, provider=None):
    """Route a model identifier to the right client. 'minimax:NAME' (or 'minimax')
    -> direct MiniMax endpoint; anything else -> OpenRouter. `provider` pins the
    OpenRouter inference provider (ignored for MiniMax, which has its own endpoint)."""
    if model == "minimax" or model.startswith("minimax:"):
        name = model.split(":", 1)[1] if ":" in model else "MiniMax-M3"
        return MiniMaxClient(name or "MiniMax-M3")
    return OpenRouterClient(model, provider=provider)


class MockClient:
    """Scripted client for offline tests. `script` is a list of assistant
    messages (each may contain tool_calls). Each call returns the next one and
    a fixed cost, so the agent loop / budget / tools can be exercised w/o network."""
    def __init__(self, model, script, cost_per_call=0.01):
        self.model = model
        self.script = list(script)
        self.cost_per_call = cost_per_call
        self.i = 0

    def chat(self, messages, tools=None, **kw):
        if self.i >= len(self.script):
            msg = {"role": "assistant", "content": "(mock exhausted)"}
        else:
            msg = self.script[self.i]
        self.i += 1
        return {"message": msg, "cost": self.cost_per_call,
                "usage": {"prompt_tokens": 100, "completion_tokens": 50}}


def tool_call(name, args, call_id=None):
    """Helper to build an assistant tool-call message (used by tests)."""
    return {"role": "assistant", "content": None, "tool_calls": [{
        "id": call_id or f"call_{name}", "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)}}]}

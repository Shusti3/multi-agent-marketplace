"""Model gate: the only way the lab on the VM reaches a paid model. Fail-closed by design.

Every model call from the lab goes through this process on 127.0.0.1:8787. It does four jobs:

1. Signs Bedrock calls with the VM's IAM role (SigV4), so no Bedrock key exists anywhere, and holds
   the keys of the other providers (Gemini, Azure) itself, so the lab process never sees a real key.
2. Allows only models listed in the allowlist file, each with its price, its output-token cap, its
   allowed reasoning settings and its rate. Anything else is refused before it costs a cent.
3. Spends only what an operator armed. A paid call needs an arm file (`bc-arm`, or `bc-run --max-usd`)
   with a dollar budget and an expiry. Before each call it reserves the worst case
   (input estimate + output cap at the listed price); the call is refused if the reservation would
   cross the armed budget, the daily cap or the total cap. The actual cost replaces the reservation
   when the answer arrives; an answer without usage, or a lost connection, is charged the worst case.
4. Paces each model (requests per minute, concurrent calls) for every run on the VM at once.

Refusals are HTTP 403 (the lab client does not retry 400/401/403/404), so a stopped gate ends calls
at once instead of retrying. Refusal reasons are explicit in the body and in the usage log.

Routes (OpenAI or Anthropic wire format, unchanged from what bcmvp/core/llm.py sends):
  POST /openai/v1/chat/completions  -> Bedrock  https://bedrock-runtime.<region>.amazonaws.com/openai/v1/chat/completions
  POST /anthropic/v1/messages       -> Bedrock  InvokeModel (Claude); BC_ANTHROPIC_MODE=messages: /anthropic/v1/messages
  POST /gemini/chat/completions     -> https://generativelanguage.googleapis.com/v1beta/openai/chat/completions (GEMINI_API_KEY)
  POST /azure/chat/completions      -> $AZURE_OPENAI_BASE_URL/chat/completions (AZURE_OPENAI_API_KEY)
  GET  /health, GET /spend

Allowlist (BC_MODELS_FILE, YAML; required, the gate does not start without it): see models.allow.yaml.
  region: us-east-1                      # must equal AWS_REGION
  caps: {daily_usd: 25, total_usd: 100}  # hard caps across all runs (state in BC_SPEND_STATE)
  models:
    - id: us.anthropic.claude-sonnet-5-5   # exact id sent by the lab (`model:` in its config)
      route: anthropic                     # openai | anthropic | gemini | azure
      price_in: 3.0                        # USD per 1M input tokens (> 0, required)
      price_out: 15.0                      # USD per 1M output tokens (> 0, required)
      max_output_tokens: 1000              # requests asking for more (or for no cap) are refused
      reasoning: [none, low]               # allowed reasoning_effort values ("thinking" allows Claude thinking)
      rpm: 50                              # requests per minute for this model, all runs together
      concurrency: 8

State files:
  BC_ARM_FILE     (default /run/bearclaw/arm.json)   {"budget_usd": 20, "expires": <unix>, "label": "...", "armed_at": <unix>}
  BC_SPEND_STATE  (default ./spend-state.json)       spend per day, per model, total, and since arming
  BC_STOP_FILE    (default /run/bearclaw/STOP)       if it exists, every call is refused
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote

import aiohttp
import yaml
from aiohttp import web
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.session import get_session
from yarl import URL

ANTHROPIC_BEDROCK_VERSION = "bedrock-2023-05-31"
GATE_KEY = web.AppKey("gate", object)
PASS_BACK = ("retry-after", "x-amzn-requestid", "x-amzn-errortype", "content-type")
ROUTES = ("openai", "anthropic", "gemini", "azure")
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
MAX_BODY_BYTES = 256 * 1024  # a lab prompt is ~2-3 KB; this keeps every call far below the long-context
                             # price tiers (100K+ tokens), so the allowlist prices stay true upper bounds
BYTES_PER_TOKEN = 2.0      # input estimate from the UTF-8 body size: pessimistic for English (~4 bytes per
                           # token) and for Hebrew (2 bytes per letter, about 1 token per 2-3 letters)


class GateError(Exception):
    def __init__(self, status: int, reason: str, message: str) -> None:
        super().__init__(message)
        self.status, self.reason, self.message = status, reason, message


@dataclass
class ModelRule:
    id: str
    route: str
    price_in: float
    price_out: float
    max_output_tokens: int
    reasoning: tuple[str, ...] = ("none",)
    rpm: float = 30.0
    concurrency: int = 8

    def worst_usd(self, input_bytes: int, out_tokens: int) -> float:
        return input_bytes / BYTES_PER_TOKEN / 1e6 * self.price_in + out_tokens / 1e6 * self.price_out

    def usd(self, tokens_in: int, tokens_out: int) -> float:
        return tokens_in / 1e6 * self.price_in + tokens_out / 1e6 * self.price_out


@dataclass
class Allowlist:
    region: str
    daily_usd: float
    total_usd: float
    models: dict[str, ModelRule] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> "Allowlist":
        return cls.from_dict(yaml.safe_load(Path(path).read_text()) or {})

    @classmethod
    def from_dict(cls, raw: dict) -> "Allowlist":
        caps = raw.get("caps") or {}
        al = cls(region=str(raw.get("region") or ""), daily_usd=float(caps.get("daily_usd", 0)),
                 total_usd=float(caps.get("total_usd", 0)))
        if not al.region:
            raise ValueError("allowlist: region is required")
        if al.daily_usd <= 0 or al.total_usd <= 0:
            raise ValueError("allowlist: caps.daily_usd and caps.total_usd must both be > 0")
        for m in raw.get("models") or []:
            r = ModelRule(id=str(m["id"]), route=str(m["route"]), price_in=float(m["price_in"]),
                          price_out=float(m["price_out"]), max_output_tokens=int(m["max_output_tokens"]),
                          reasoning=tuple(str(x) for x in (m.get("reasoning") or ["none"])),
                          rpm=float(m.get("rpm", 30)), concurrency=int(m.get("concurrency", 8)))
            if r.route not in ROUTES:
                raise ValueError(f"allowlist: {r.id}: route must be one of {ROUTES}")
            if r.price_in <= 0 or r.price_out <= 0:
                raise ValueError(f"allowlist: {r.id}: price_in and price_out must be > 0 (no free guesses)")
            if r.max_output_tokens <= 0 or r.rpm <= 0 or r.concurrency <= 0:
                raise ValueError(f"allowlist: {r.id}: max_output_tokens, rpm, concurrency must be > 0")
            if r.id in al.models:
                raise ValueError(f"allowlist: {r.id} listed twice")
            al.models[r.id] = r
        if not al.models:
            raise ValueError("allowlist: no models")
        return al


class Ledger:
    """Spend kept on disk (survives restarts): per UTC day, per model, total, and since arming.

    The worst case of calls in flight is on disk too (`inflight_usd`). If the gate dies with calls in
    flight, their answers never reach the ledger; at the next start that reserved amount is charged
    as spent (fail-closed: the provider may have billed them). A corrupt state file stops the gate.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.state: dict = {"total_usd": 0.0, "days": {}, "models": {}, "armed_spent": 0.0, "armed_id": None,
                            "inflight_usd": 0.0, "unsettled_charged_usd": 0.0}
        if path.exists():
            self.state.update(json.loads(path.read_text()))
        self.reserved = 0.0
        lost = float(self.state.get("inflight_usd") or 0.0)
        if lost > 0:
            self.add("(unsettled after restart)", lost, 0, 0)
            self.state["unsettled_charged_usd"] = float(self.state.get("unsettled_charged_usd") or 0.0) + lost
        self.state["inflight_usd"] = 0.0
        self.save()

    @staticmethod
    def today() -> str:
        return time.strftime("%Y-%m-%d", time.gmtime())

    def day_usd(self) -> float:
        return float(self.state["days"].get(self.today(), 0.0))

    def sync_arm(self, arm: dict) -> None:
        arm_id = f'{arm.get("label", "")}:{arm.get("armed_at", "")}'
        if arm_id != self.state["armed_id"]:            # a new arm starts its own counter
            self.state["armed_id"], self.state["armed_spent"] = arm_id, 0.0
            self.save()

    def add(self, model: str, usd: float, tokens_in: int, tokens_out: int) -> None:
        s = self.state
        s["total_usd"] = float(s["total_usd"]) + usd
        s["armed_spent"] = float(s["armed_spent"]) + usd
        s["days"][self.today()] = self.day_usd() + usd
        m = s["models"].setdefault(model, {"usd": 0.0, "calls": 0, "tokens_in": 0, "tokens_out": 0})
        m["usd"] += usd
        m["calls"] += 1
        m["tokens_in"] += tokens_in
        m["tokens_out"] += tokens_out
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1))
        tmp.replace(self.path)


class Pacer:
    """Requests-per-minute spacing and a concurrency cap for one model, shared by every run."""

    def __init__(self, rule: ModelRule) -> None:
        self.gap = 60.0 / rule.rpm
        self.sem = asyncio.Semaphore(rule.concurrency)
        self.lock = asyncio.Lock()
        self.next = 0.0

    async def wait_turn(self) -> None:
        async with self.lock:
            now = time.monotonic()
            delay = self.next - now
            self.next = max(now, self.next) + self.gap
        if delay > 0:
            await asyncio.sleep(delay)


class Config:
    def __init__(self, env: dict | None = None) -> None:
        env = dict(os.environ if env is None else env)
        self.env = env
        self.region = env.get("AWS_REGION") or env.get("AWS_DEFAULT_REGION") or "us-east-1"
        self.endpoint = (env.get("BC_BEDROCK_ENDPOINT")
                         or f"https://bedrock-runtime.{self.region}.amazonaws.com").rstrip("/")
        self.gemini_url = env.get("BC_GEMINI_ENDPOINT", GEMINI_URL).rstrip("/")
        self.azure_url = (env.get("BC_AZURE_ENDPOINT") or env.get("AZURE_OPENAI_BASE_URL") or "").rstrip("/")
        self.anthropic_mode = env.get("BC_ANTHROPIC_MODE", "invoke")
        if self.anthropic_mode not in ("invoke", "messages"):
            raise ValueError("BC_ANTHROPIC_MODE must be invoke or messages")
        self.host = env.get("BC_PROXY_HOST", "127.0.0.1")
        self.port = int(env.get("BC_PROXY_PORT", "8787"))
        self.log_path = Path(env.get("BC_PROXY_LOG", "proxy-usage.jsonl"))
        self.timeout = float(env.get("BC_PROXY_TIMEOUT", "300"))
        self.models_file = env.get("BC_MODELS_FILE", "")
        self.arm_file = Path(env.get("BC_ARM_FILE", "/run/bearclaw/arm.json"))
        self.stop_file = Path(env.get("BC_STOP_FILE", "/run/bearclaw/STOP"))
        self.state_file = Path(env.get("BC_SPEND_STATE", "spend-state.json"))


def anthropic_to_invoke(body: dict, beta_header: str | None) -> tuple[str, dict]:
    """Messages body -> (model id, InvokeModel body). Pure function, tested on its own."""
    body = dict(body)
    model = body.pop("model", None)
    if not model:
        raise ValueError("request has no model")
    body.pop("stream", None)
    body["anthropic_version"] = ANTHROPIC_BEDROCK_VERSION
    if beta_header:
        body["anthropic_beta"] = [b.strip() for b in beta_header.split(",") if b.strip()]
    return model, body


def usage_of(route: str, data: dict) -> tuple[int, int] | None:
    """(tokens in, tokens out) from a provider reply, or None when the reply does not report both."""
    u = data.get("usage")
    if not isinstance(u, dict):
        return None
    k_in, k_out = ("input_tokens", "output_tokens") if route == "anthropic" else ("prompt_tokens", "completion_tokens")
    if u.get(k_in) is None or u.get(k_out) is None:
        return None
    return int(u[k_in]), int(u[k_out])


def requested_output(route: str, body: dict) -> int | None:
    """The output cap the request asks for (every spelling the lab or a provider uses)."""
    keys = ("max_tokens",) if route == "anthropic" else ("max_completion_tokens", "max_tokens", "max_output_tokens")
    vals = [body[k] for k in keys if body.get(k) is not None]
    if not vals:
        return None
    try:
        return max(int(v) for v in vals)
    except (TypeError, ValueError):
        return -1


def check_request(rule: ModelRule, route: str, body: dict) -> int:
    """Raise GateError unless the request stays inside the rule. Returns the output cap it asks for."""
    if rule.route != route:
        raise GateError(403, "wrong_route", f"{rule.id} is allowed on route {rule.route}, not {route}")
    if body.get("stream"):
        raise GateError(403, "stream", "streaming is not supported by the gate")
    asked = requested_output(route, body)
    if asked is None:
        raise GateError(403, "no_output_cap", f"{rule.id}: the request sets no output-token cap")
    if asked <= 0 or asked > rule.max_output_tokens:
        raise GateError(403, "output_cap", f"{rule.id}: asks for {asked} output tokens, allowed {rule.max_output_tokens}")
    if int(body.get("n") or 1) != 1:
        raise GateError(403, "n_choices", "only one completion per call (n=1)")
    effort = body.get("reasoning_effort")
    if effort is None and isinstance(body.get("reasoning"), dict):
        effort = body["reasoning"].get("effort")
    if effort is not None and str(effort) not in rule.reasoning:
        raise GateError(403, "reasoning", f"{rule.id}: reasoning_effort={effort} not in {list(rule.reasoning)}")
    thinking = body.get("thinking")
    if isinstance(thinking, dict) and thinking.get("type") not in (None, "disabled") and "thinking" not in rule.reasoning:
        raise GateError(403, "reasoning", f"{rule.id}: extended thinking is not allowed for this model")
    return asked


class Gate:
    def __init__(self, cfg: Config, allow: Allowlist) -> None:
        if allow.region != cfg.region:
            raise ValueError(f"allowlist region {allow.region} != AWS_REGION {cfg.region}")
        self.cfg, self.allow = cfg, allow
        self.ledger = Ledger(cfg.state_file)
        self.pacers = {m: Pacer(r) for m, r in allow.models.items()}
        self._creds = None
        if any(r.route in ("openai", "anthropic") for r in allow.models.values()):
            self._creds = get_session().get_credentials()
            if self._creds is None:
                raise RuntimeError("no AWS credentials found (instance role, env or profile)")
        self._http: aiohttp.ClientSession | None = None
        self._log = None
        self._money = asyncio.Lock()

    # ---------- lifecycle ----------
    async def start(self, app: web.Application) -> None:
        self._http = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=512, ttl_dns_cache=300),
            timeout=aiohttp.ClientTimeout(total=self.cfg.timeout))
        self.cfg.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.cfg.log_path, "a", buffering=1)

    async def stop(self, app: web.Application) -> None:
        if self._http is not None:
            await self._http.close()
        if self._log is not None:
            self._log.close()

    # ---------- money ----------
    def arm(self) -> dict | None:
        try:
            a = json.loads(self.cfg.arm_file.read_text())
            if not isinstance(a, dict) or float(a.get("budget_usd", 0)) <= 0 or float(a.get("expires", 0)) < time.time():
                return None
            return a
        except (OSError, ValueError, TypeError):
            return None

    async def reserve(self, worst: float) -> None:
        if self.cfg.stop_file.exists():
            raise GateError(403, "stopped", f"stop file {self.cfg.stop_file} exists: all model calls refused")
        a = self.arm()
        if a is None:
            raise GateError(403, "not_armed", "no valid arm (bc-arm / bc-run --max-usd): paid calls are locked")
        async with self._money:
            led = self.ledger
            led.sync_arm(a)
            pending = led.reserved + worst
            checks = (("armed budget", float(led.state["armed_spent"]), float(a["budget_usd"])),
                      ("daily cap", led.day_usd(), self.allow.daily_usd),
                      ("total cap", float(led.state["total_usd"]), self.allow.total_usd))
            for name, spent, cap in checks:
                if spent + pending > cap:
                    raise GateError(403, "spend_cap", f"{name} reached: spent {spent:.4f} + in flight {pending:.4f} "
                                                      f"> {cap:.2f} USD")
            led.reserved += worst
            led.state["inflight_usd"] = led.reserved
            led.save()                                   # on disk before the call leaves the VM

    async def settle(self, worst: float, model: str, usd: float, ti: int, to: int) -> None:
        async with self._money:
            led = self.ledger
            led.reserved = max(0.0, led.reserved - worst)
            led.state["inflight_usd"] = led.reserved
            if usd > 0 or ti or to:
                led.add(model, usd, ti, to)
            else:
                led.save()

    # ---------- transport ----------
    async def _signed_headers(self, url: str, payload: bytes, extra: dict) -> dict:
        assert self._creds is not None
        frozen = await asyncio.get_running_loop().run_in_executor(None, self._creds.get_frozen_credentials)
        req = AWSRequest(method="POST", url=url, data=payload,
                         headers={"Content-Type": "application/json", "Accept": "application/json", **extra})
        SigV4Auth(frozen, "bedrock", self.cfg.region).add_auth(req)
        return dict(req.headers.items())

    def _upstream(self, route: str, body: dict, raw: bytes, request: web.Request) -> tuple[str, bytes, dict, bool]:
        """(url, payload, headers, needs SigV4) for a route."""
        c = self.cfg
        if route == "openai":
            return f"{c.endpoint}/openai/v1/chat/completions", raw, {}, True
        if route == "anthropic":
            if c.anthropic_mode == "messages":
                keep = {k: v for k, v in request.headers.items() if k.lower() in ("anthropic-version", "anthropic-beta")}
                keep.setdefault("anthropic-version", "2023-06-01")
                return f"{c.endpoint}/anthropic/v1/messages", raw, keep, True
            model, invoke = anthropic_to_invoke(body, request.headers.get("anthropic-beta"))
            return f"{c.endpoint}/model/{quote(model, safe='')}/invoke", json.dumps(invoke).encode(), {}, True
        if route == "gemini":
            key = c.env.get("GEMINI_API_KEY", "")
            if not key:
                raise GateError(403, "no_key", "GEMINI_API_KEY is not set for the gate")
            return f"{c.gemini_url}/chat/completions", raw, {"Authorization": f"Bearer {key}",
                                                            "Content-Type": "application/json"}, False
        key = c.env.get("AZURE_OPENAI_API_KEY", "")
        if not key or not c.azure_url:
            raise GateError(403, "no_key", "AZURE_OPENAI_BASE_URL / AZURE_OPENAI_API_KEY are not set for the gate")
        return f"{c.azure_url}/chat/completions", raw, {"api-key": key, "Content-Type": "application/json"}, False

    async def handle(self, route: str, request: web.Request) -> web.Response:
        t0 = time.monotonic()
        model, status, ti, to, usd, err, reason = "", 0, 0, 0, 0.0, None, None
        worst, reserved = 0.0, False
        try:
            raw = await request.read()
            try:
                body = json.loads(raw)
            except ValueError as e:
                raise GateError(400, "bad_json", f"body is not JSON: {e}") from e
            if not isinstance(body, dict):
                raise GateError(400, "bad_json", "body must be a JSON object")
            model = str(body.get("model") or "")
            rule = self.allow.models.get(model)
            if rule is None:
                raise GateError(403, "not_allowlisted", f"model {model!r} is not in the allowlist")
            out_cap = check_request(rule, route, body)
            url, payload, headers, sign = self._upstream(route, body, raw, request)
            worst = rule.worst_usd(len(raw), out_cap)
            await self.reserve(worst)
            reserved = True
            pacer = self.pacers[model]
            async with pacer.sem:
                await pacer.wait_turn()
                if self.cfg.stop_file.exists():          # stop pressed while this call waited its turn
                    raise GateError(403, "stopped", "stop file appeared while the call was queued")
                if sign:
                    headers = await self._signed_headers(url, payload, headers)
                assert self._http is not None
                async with self._http.post(URL(url, encoded=True), data=payload, headers=headers) as resp:
                    status, data = resp.status, await resp.read()
                    back = {k: resp.headers[k] for k in resp.headers if k.lower() in PASS_BACK}
            if status == 200:
                try:
                    used = usage_of(route, json.loads(data))
                except (ValueError, AttributeError, TypeError):
                    used = None
                if used is None:              # fail-closed: no usage reported -> charge the worst case
                    usd, reason = worst, "no_usage_charged_worst"
                else:
                    ti, to = used
                    usd = rule.usd(ti, to)
            else:
                err = data[:300].decode("utf-8", "replace")
            return web.Response(status=status, body=data, headers=back)
        except GateError as g:
            status, err, reason = g.status, g.message, g.reason
            return web.json_response({"error": {"type": "gate_refused", "reason": g.reason, "message": g.message}},
                                     status=g.status)
        except ValueError as e:
            status, err, reason = 400, str(e), "bad_request"
            return web.json_response({"error": {"type": "gate_refused", "reason": "bad_request", "message": str(e)}},
                                     status=400)
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            # the provider may have done (and billed) the work: charge the worst case
            status, err, reason = 502, f"{type(e).__name__}: {e}"[:300], "upstream_lost_charged_worst"
            usd = worst
            return web.json_response({"error": {"type": "gate_upstream", "message": f"upstream unreachable: {err}"}},
                                     status=502)
        finally:
            if reserved:
                await self.settle(worst, model, usd, ti, to)
            if self._log is not None:
                self._log.write(json.dumps({
                    "ts": round(time.time(), 3), "route": route, "model": model, "status": status,
                    "latency_s": round(time.monotonic() - t0, 3), "tokens_in": ti, "tokens_out": to,
                    "usd": round(usd, 6), "reason": reason, "error": err}) + "\n")

    # ---------- info ----------
    async def health(self, request: web.Request) -> web.Response:
        return web.json_response({"ok": True, "region": self.cfg.region, "endpoint": self.cfg.endpoint,
                                  "models": sorted(self.allow.models), "armed": self.arm() is not None,
                                  "stopped": self.cfg.stop_file.exists()})

    async def spend(self, request: web.Request) -> web.Response:
        s = self.ledger.state
        return web.json_response({
            "today_usd": round(self.ledger.day_usd(), 6), "daily_cap": self.allow.daily_usd,
            "total_usd": round(float(s["total_usd"]), 6), "total_cap": self.allow.total_usd,
            "armed": self.arm(), "armed_spent": round(float(s["armed_spent"]), 6),
            "in_flight_reserved": round(self.ledger.reserved, 6), "models": s["models"]})


def make_app(cfg: Config | None = None, allow: Allowlist | None = None) -> web.Application:
    cfg = cfg or Config()
    if allow is None:
        if not cfg.models_file:
            raise SystemExit("BC_MODELS_FILE is not set: the gate does not start without an allowlist")
        allow = Allowlist.load(cfg.models_file)
    gate = Gate(cfg, allow)
    app = web.Application(client_max_size=MAX_BODY_BYTES)
    app[GATE_KEY] = gate
    app.on_startup.append(gate.start)
    app.on_cleanup.append(gate.stop)

    def route(name: str):
        async def h(request: web.Request) -> web.Response:
            return await gate.handle(name, request)
        return h

    app.router.add_post("/openai/v1/chat/completions", route("openai"))
    app.router.add_post("/anthropic/v1/messages", route("anthropic"))
    app.router.add_post("/gemini/chat/completions", route("gemini"))
    app.router.add_post("/azure/chat/completions", route("azure"))
    app.router.add_get("/health", gate.health)
    app.router.add_get("/spend", gate.spend)
    return app


if __name__ == "__main__":
    c = Config()
    web.run_app(make_app(c), host=c.host, port=c.port, access_log=None)

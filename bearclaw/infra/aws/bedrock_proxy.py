"""Local signing proxy: lets the lab call Amazon Bedrock with the VM's IAM role, no API key on disk.

Why it exists
-------------
`bcmvp/core/llm.py` speaks two wire formats: OpenAI Chat Completions (provider "openai") and
Anthropic Messages (provider "anthropic"), each authenticated with a static key read from an env
var. Bedrock accepts both formats, but a static Bedrock key would have to be created and copied by
hand, and it does not rotate. This proxy runs on the VM next to the lab, takes the lab's request
unchanged, signs it with AWS SigV4 using the instance role (credentials refresh on their own), and
forwards it to `bedrock-runtime`. The lab code is not changed: a model entry only points its
`base_url_env` at this proxy.

Routes (listen address 127.0.0.1:8787 by default)
-------------------------------------------------
  POST /openai/v1/chat/completions -> https://bedrock-runtime.<region>.amazonaws.com/openai/v1/chat/completions
       body forwarded byte for byte (GPT-6 on Bedrock, Qwen3, DeepSeek, Kimi, Mistral, gpt-oss ...).
  POST /anthropic/v1/messages      -> https://bedrock-runtime.<region>.amazonaws.com/model/<model>/invoke
       Claude. The Anthropic Messages body becomes an InvokeModel body: `model` moves into the URL,
       `anthropic_version: bedrock-2023-05-31` is added, an `anthropic-beta` header becomes the
       `anthropic_beta` body field. The reply of InvokeModel for Claude is the Messages reply, so it
       is returned unchanged. (BC_ANTHROPIC_MODE=messages forwards to /anthropic/v1/messages instead.)
  GET  /health                     -> {"ok": true, "region": ..., "endpoint": ...}

Errors from Bedrock (429 throttling, 400 validation, 403 access) are returned with their status,
body and Retry-After header, so the lab's retry logic behaves exactly as against any provider.
Streaming is refused (the lab never streams). Incoming Authorization / api-key / x-api-key headers
are ignored: the proxy listens on localhost only and signs with the role.

Every forwarded call appends one JSON line (time, route, model, status, latency, tokens) to
BC_PROXY_LOG, a provider-side record that does not depend on the lab's own meter.

Environment
-----------
  AWS_REGION            Bedrock region (default us-east-1)
  BC_PROXY_HOST/PORT    listen address (default 127.0.0.1 / 8787)
  BC_BEDROCK_ENDPOINT   override the upstream base URL (tests)
  BC_ANTHROPIC_MODE     invoke (default) | messages
  BC_PROXY_LOG          usage log path (default ./proxy-usage.jsonl; the VM unit sets /var/log/bearclaw/)
  BC_PROXY_TIMEOUT      upstream timeout in seconds (default 300)

Run:  python bedrock_proxy.py      (needs aiohttp and botocore; the VM bootstrap installs them in
their own venv, apart from the lab's environment)
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from urllib.parse import quote

import aiohttp
from aiohttp import web
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.session import get_session
from yarl import URL

ANTHROPIC_BEDROCK_VERSION = "bedrock-2023-05-31"
PASS_BACK = ("retry-after", "x-amzn-requestid", "x-amzn-errortype", "content-type")


class Config:
    def __init__(self, env: dict | None = None) -> None:
        env = dict(os.environ if env is None else env)
        self.region = env.get("AWS_REGION") or env.get("AWS_DEFAULT_REGION") or "us-east-1"
        self.endpoint = (env.get("BC_BEDROCK_ENDPOINT")
                         or f"https://bedrock-runtime.{self.region}.amazonaws.com").rstrip("/")
        self.anthropic_mode = env.get("BC_ANTHROPIC_MODE", "invoke")
        if self.anthropic_mode not in ("invoke", "messages"):
            raise ValueError("BC_ANTHROPIC_MODE must be invoke or messages")
        self.host = env.get("BC_PROXY_HOST", "127.0.0.1")
        self.port = int(env.get("BC_PROXY_PORT", "8787"))
        self.log_path = Path(env.get("BC_PROXY_LOG", "proxy-usage.jsonl"))
        self.timeout = float(env.get("BC_PROXY_TIMEOUT", "300"))


def _error(status: int, message: str) -> web.Response:
    return web.json_response({"error": {"type": "proxy_error", "message": message}}, status=status)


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


def usage_of(route: str, data: dict) -> tuple[int, int]:
    u = data.get("usage") or {}
    if route == "anthropic":
        return int(u.get("input_tokens", 0) or 0), int(u.get("output_tokens", 0) or 0)
    return int(u.get("prompt_tokens", 0) or 0), int(u.get("completion_tokens", 0) or 0)


class Proxy:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self._creds = get_session().get_credentials()
        if self._creds is None:
            raise RuntimeError("no AWS credentials found (instance role, env or profile)")
        self._http: aiohttp.ClientSession | None = None
        self._log = None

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

    async def _signed_headers(self, url: str, payload: bytes, extra: dict) -> dict:
        # get_frozen_credentials() may refresh the role credentials (blocking IMDS call): off the loop
        frozen = await asyncio.get_running_loop().run_in_executor(None, self._creds.get_frozen_credentials)
        req = AWSRequest(method="POST", url=url, data=payload,
                         headers={"Content-Type": "application/json", "Accept": "application/json", **extra})
        SigV4Auth(frozen, "bedrock", self.cfg.region).add_auth(req)
        return dict(req.headers.items())

    async def forward(self, route: str, url: str, payload: bytes, extra: dict, model: str) -> web.Response:
        assert self._http is not None
        t0 = time.monotonic()
        headers = await self._signed_headers(url, payload, extra)
        status, ti, to, err = 0, 0, 0, None
        try:
            async with self._http.post(URL(url, encoded=True), data=payload, headers=headers) as resp:
                status, raw = resp.status, await resp.read()
                back = {k: resp.headers[k] for k in resp.headers if k.lower() in PASS_BACK}
            if status == 200:
                try:
                    ti, to = usage_of(route, json.loads(raw))
                except (ValueError, AttributeError):
                    pass
            else:
                err = raw[:300].decode("utf-8", "replace")
            return web.Response(status=status, body=raw, headers=back)
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            status, err = 502, f"{type(e).__name__}: {e}"[:300]
            return _error(502, f"upstream unreachable: {err}")
        finally:
            if self._log is not None:
                self._log.write(json.dumps({
                    "ts": round(time.time(), 3), "route": route, "model": model, "status": status,
                    "latency_s": round(time.monotonic() - t0, 3), "tokens_in": ti, "tokens_out": to,
                    "error": err}) + "\n")

    @staticmethod
    async def _json(request: web.Request) -> tuple[bytes, dict]:
        raw = await request.read()
        try:
            body = json.loads(raw)
        except ValueError as e:
            raise web.HTTPBadRequest(text=json.dumps({"error": {"message": f"body is not JSON: {e}"}}),
                                     content_type="application/json") from e
        if not isinstance(body, dict):
            raise web.HTTPBadRequest(text='{"error": {"message": "body must be a JSON object"}}',
                                     content_type="application/json")
        if body.get("stream"):
            raise web.HTTPBadRequest(text='{"error": {"message": "streaming is not supported by this proxy"}}',
                                     content_type="application/json")
        return raw, body

    async def openai(self, request: web.Request) -> web.Response:
        raw, body = await self._json(request)
        return await self.forward("openai", f"{self.cfg.endpoint}/openai/v1/chat/completions", raw, {},
                                  str(body.get("model", "")))

    async def anthropic(self, request: web.Request) -> web.Response:
        raw, body = await self._json(request)
        if self.cfg.anthropic_mode == "messages":
            keep = {k: v for k, v in request.headers.items() if k.lower() in ("anthropic-version", "anthropic-beta")}
            keep.setdefault("anthropic-version", "2023-06-01")
            return await self.forward("anthropic", f"{self.cfg.endpoint}/anthropic/v1/messages", raw, keep,
                                      str(body.get("model", "")))
        try:
            model, invoke = anthropic_to_invoke(body, request.headers.get("anthropic-beta"))
        except ValueError as e:
            return _error(400, str(e))
        url = f"{self.cfg.endpoint}/model/{quote(model, safe='')}/invoke"
        return await self.forward("anthropic", url, json.dumps(invoke).encode(), {}, model)

    async def health(self, request: web.Request) -> web.Response:
        return web.json_response({"ok": True, "region": self.cfg.region, "endpoint": self.cfg.endpoint,
                                  "anthropic_mode": self.cfg.anthropic_mode})


def make_app(cfg: Config | None = None) -> web.Application:
    proxy = Proxy(cfg or Config())
    app = web.Application(client_max_size=32 * 1024 * 1024)
    app.on_startup.append(proxy.start)
    app.on_cleanup.append(proxy.stop)
    app.router.add_post("/openai/v1/chat/completions", proxy.openai)
    app.router.add_post("/anthropic/v1/messages", proxy.anthropic)
    app.router.add_get("/health", proxy.health)
    return app


if __name__ == "__main__":
    c = Config()
    web.run_app(make_app(c), host=c.host, port=c.port, access_log=None)

"""Batch round trip: export requests -> fake provider results -> ingest -> runner finishes from cache."""
import asyncio
import json

from bcmvp.batch import export, ingest
from bcmvp.core.llm import DiskCache, LLMClient, ModelSpec
from bcmvp.modules.choice import run_choices
from bcmvp.run import build_scenarios

CFG = {"question": "q1", "verticals": ["supplements"], "n_per_vertical": 20, "seed": 2, "samples": 2}


def _fake(provider_line: dict, fmt: str) -> dict:
    reply = json.dumps({"choice": "B", "reason": "test"})
    if fmt == "openai":
        return {"custom_id": provider_line["custom_id"], "error": None, "response": {"status_code": 200, "body": {
            "choices": [{"message": {"content": reply}}], "usage": {"prompt_tokens": 500, "completion_tokens": 20}}}}
    if fmt == "anthropic":
        return {"custom_id": provider_line["custom_id"], "result": {"type": "succeeded", "message": {
            "content": [{"type": "text", "text": reply}], "usage": {"input_tokens": 500, "output_tokens": 20}}}}
    return {"key": provider_line["key"], "response": {"candidates": [{"content": {"parts": [{"text": reply}]}}],
                                                      "usageMetadata": {"promptTokenCount": 500, "candidatesTokenCount": 20}}}


def test_round_trip(tmp_path):
    models = [
        {"name": "oa", "provider": "openai", "model": "m1", "price_in": 2.0, "price_out": 10.0},
        {"name": "an", "provider": "anthropic", "model": "m2", "price_in": 3.0, "price_out": 15.0},
        {"name": "ge", "provider": "openai", "model": "m3", "extra": {"batch_format": "gemini"}},
    ]
    cfg = {**CFG, "models": models}
    cache = DiskCache(tmp_path / "cache")
    counts = export(cfg, tmp_path / "batch", cache)
    assert counts == {"oa": 40, "an": 40, "ge": 40}
    for m, fmt in zip(models, ["openai", "anthropic", "gemini"]):
        req = [json.loads(x) for x in (tmp_path / "batch" / f"{m['name']}.requests.jsonl").read_text().splitlines()]
        res = tmp_path / f"{m['name']}.results.jsonl"
        res.write_text("\n".join(json.dumps(_fake(r, fmt)) for r in req))
        assert ingest(ModelSpec(**m), res, cache) == {"ingested": 40, "failed": 0}
    assert export(cfg, tmp_path / "batch2", cache) == {"oa": 0, "an": 0, "ge": 0}  # nothing left to send
    client = LLMClient(tmp_path / "cache")  # no network: every call must be a cache hit
    rows = asyncio.run(run_choices(client, build_scenarios(cfg), [ModelSpec(**m) for m in models], 2, tmp_path / "d.jsonl"))
    assert len(rows) == 20 * 2 * 3 * 5 and all(r["cached"] == 1 and r["parse_ok"] == 1 for r in rows)
    assert abs(client.meters["oa"].usd) < 1e-9  # cached calls are not billed twice

"""The answer part of a model reply: reasoning a model wrote in front of its answer is taken off
before the lab reads anything.

Why this exists. Some open-weight models put their reasoning INSIDE the reply text, as a leading
block, instead of a separate field: `openai.gpt-oss-120b-1:0` on Bedrock answers

    <reasoning>The user wants the cheapest ... offer A looks ... but C has free returns ...</reasoning>
    {"choice": "C", "second": "A"}

and others use `<think>...</think>` the same way. Left in, that text is a trap in four places:
a reply with no JSON falls back to reading a choice from free text (it would be read from the
reasoning, which names several offers); probe mode reads the first character; the decision row
keeps only the first 2,000 characters of the last reply (it could be all reasoning); and in a
dialogue the reply is sent back to the model as its own earlier turn.

What is done. `split` cuts every leading reasoning block off and returns (reasoning, answer). A
block that was opened but never closed (the output cap hit in the middle of the reasoning) has no
answer: the answer is "", so the reply is counted as unreadable, never as a choice. Only blocks at
the very START of the reply are cut; a tag later in the text is left alone, because an answer may
quote one. `AnswerOnly` stands in front of a client and applies this to every reply, so the code
that reads replies (run, sensor, seller, arena, canary) needs no change and cannot forget it.

What is not done. `modules/choice.normalize_choice` and `core/llm.py` are not edited: the cut
happens before either sees the text. The cache keeps the provider's reply as it came; the cut is
applied on every read, so it is the same on a rerun. A model's reasoning is never used as data.
Put `AnswerOnly` OUTSIDE the recorder of `lab/transcripts.py`: then dialogues.jsonl keeps the full
reply, reasoning included, for a person to read."""
from __future__ import annotations

import dataclasses
import re
from typing import Any

TAGS = ("reasoning", "think", "thinking", "analysis")
_OPEN = re.compile(r"\A\s*<(" + "|".join(TAGS) + r")\b[^>]*>", re.I)


def split(text: str | None) -> tuple[str, str]:
    """(reasoning, answer) of one reply. `reasoning` is the text of every leading reasoning block,
    blank-line separated, "" when there is none; `answer` is what follows them, stripped only when
    something was cut (a reply with no leading block is returned exactly as it came).

    >>> split('<reasoning>A is cheap, C returns free</reasoning>\\n{"choice": "C"}')
    ('A is cheap, C returns free', '{"choice": "C"}')
    >>> split('<reasoning>cut off by the output cap')
    ('cut off by the output cap', '')
    >>> split('{"choice": "A"}')
    ('', '{"choice": "A"}')
    """
    rest = text or ""
    parts: list[str] = []
    while True:
        m = _OPEN.match(rest)
        if not m:
            break
        close = re.compile(r"</" + re.escape(m.group(1)) + r"\s*>", re.I).search(rest, m.end())
        if close is None:                      # opened, never closed: everything after the tag is reasoning
            parts.append(rest[m.end():].strip())
            rest = ""
            break
        parts.append(rest[m.end():close.start()].strip())
        rest = rest[close.end():]
    if not parts:
        return "", rest
    return "\n\n".join(p for p in parts if p), rest.strip()


def answer(text: str | None) -> str:
    """The reply without its leading reasoning blocks (see `split`)."""
    return split(text)[1]


class AnswerOnly:
    """A client whose replies carry the answer only. It stands where the client stands: `complete`
    has the client's signature, every other attribute is passed through. Tokens, cost, latency and
    the error of a result are untouched; only `text` changes, and only when a leading reasoning
    block was there."""

    def __init__(self, client: Any) -> None:
        self.client = client

    async def complete(self, spec: Any, messages: list[dict], sample: int = 0, context: dict | None = None) -> Any:
        res = await self.client.complete(spec, messages, sample=sample, context=context)
        text = getattr(res, "text", None)
        if not text:
            return res
        reasoning, rest = split(text)
        return dataclasses.replace(res, text=rest) if reasoning or rest != text else res

    def __getattr__(self, name: str) -> Any:
        return getattr(self.client, name)

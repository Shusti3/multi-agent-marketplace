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
reply, reasoning included, for a person to read.

Two spellings a real model used (added 2026-12-15 after the first contact run; docs/DEVIATIONS.md,
row "RUN 2026-12-15"). Both are read here, in front of `normalize_choice`, which is not edited:

  `offer_letter` / `tidy_choice`   "OFFER_C", "offer-c", "Option: B": the word offer, option or
      seller, ONE separator (_ - : #) and ONE letter. `normalize_choice` already reads "Offer C";
      the separator forms were unreadable. The letter is still checked against the scenario's
      letters by the caller, so "OFFER_Z" stays unreadable.
  `choice_value`   {"first": "B", "second": "C"}: a model that mirrors the "second" key of the
      rich reply format and writes "first" for "choice". Read only when the reply has NO "choice"
      key at all; a reply that has both is read by its "choice".

Both only add readings: every reply that was readable before is read exactly as before (the tests
check this against the old expressions). Nothing is guessed: two letters, a word that merely starts
with an offer letter and prose stay unreadable."""
from __future__ import annotations

import dataclasses
import re
from typing import Any

TAGS = ("reasoning", "think", "thinking", "analysis")
_OPEN = re.compile(r"\A\s*<(" + "|".join(TAGS) + r")\b[^>]*>", re.I)
# the word, one separator, one letter, an optional closing full stop: OFFER_C, offer-c, "Option: B."
_WORD_LETTER = re.compile(r"\A\s*(?:offer|option|seller)\s*[_\-:#]\s*([A-Za-z])\s*\.?\s*\Z", re.I)


def tidy_choice(raw: Any) -> Any:
    """A "choice" (or "second") value with the separator spelling taken out: "OFFER_C" -> "C".
    Any other value, a string or not, is returned untouched, so `normalize_choice` decides on it
    exactly as before.

    >>> tidy_choice("OFFER_C"), tidy_choice("option-b."), tidy_choice("Offer C"), tidy_choice("OFFER_AB")
    ('C', 'B', 'Offer C', 'OFFER_AB')
    """
    if not isinstance(raw, str):
        return raw
    m = _WORD_LETTER.match(raw)
    return m.group(1).upper() if m else raw


def offer_letter(raw: Any) -> str:
    """The offer letter named inside a move ({"counter": {"offer": ...}}, {"answer": {"offer": ...}},
    an item of {"ask": [...]}), upper case. It is what the lab always computed, the text in upper
    case without the word OFFER, plus the separator spelling: "OFFER_C" was "_C" (not a letter, so
    the move was dropped) and is now "C". The caller still checks the result against the letters.

    >>> offer_letter("c"), offer_letter("Offer C"), offer_letter("OFFER_C"), offer_letter("offer-b"), offer_letter("OFFER_AB")
    ('C', 'C', 'C', 'B', '_AB')
    """
    t = str(raw).strip()
    m = _WORD_LETTER.match(t)
    return m.group(1).upper() if m else t.upper().replace("OFFER", "").strip()


def choice_value(parsed: Any) -> Any:
    """The value a decision reply gives for its first choice: the "choice" key, or, ONLY when the
    reply has no "choice" key, the "first" key.

    >>> choice_value({"choice": "A", "first": "B"}), choice_value({"first": "B", "second": "C"}), choice_value({"second": "C"})
    ('A', 'B', None)
    """
    if not isinstance(parsed, dict):
        return None
    return parsed["choice"] if "choice" in parsed else parsed.get("first")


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

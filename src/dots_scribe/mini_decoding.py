"""Compact JSON grammar and per-recording loop suppression for Mini."""

from __future__ import annotations

import json


def _object(fields):
    return {
        "type": "object",
        "properties": fields,
        "required": list(fields),
        "additionalProperties": False,
    }


_SEGMENT = _object(
    {
        "speaker": {"type": "string", "pattern": "^speaker_([0-9]|[1-9][0-9])$"},
        "start_s": {"type": "number"},
        "end_s": {"type": "number"},
        "text": {"type": "string"},
    }
)
_SCHEMA = _object(
    {
        "speaker_count": {"type": "integer"},
        "segments": {"type": "array", "items": _SEGMENT},
    }
)


def loop_penalties(tokens: list[int]) -> dict[int, float]:
    """Penalize the next token of a repeating suffix inside a text value."""
    penalties = {}
    if len(tokens) >= 24:
        window = tokens[-32:]
        for token in set(window[-3:]):
            if window.count(token) >= 12:
                penalties[token] = 25.0
    for period in range(1, min(16, len(tokens) // 3) + 1):
        copies = 4 if period == 1 else 3
        pattern = tokens[-period:]
        if tokens[-period * copies :] == pattern * copies:
            penalties[pattern[0]] = 50.0
    return penalties


class TextGuard:
    """Single-sequence greedy processor. Leave recurring JSON keys alone."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.text_key, self.speaker_key, self.separator = (
            tokenizer.convert_tokens_to_ids(["text", "speaker", '":"'])
        )
        self.first_step = True
        self.ids = []
        self.starts = []
        self.text_start = None
        self.escaped = False

    def advance(self, token: int):
        self.ids.append(token)
        if self.text_start is not None:
            for char in self.tokenizer.decode([token]):
                if self.escaped:
                    self.escaped = False
                elif char == "\\":
                    self.escaped = True
                elif char == '"':
                    self.text_start = None
                    break
        elif token == self.separator and len(self.ids) >= 2:
            if self.ids[-2] == self.text_key:
                self.text_start = len(self.ids)
            elif self.ids[-2] == self.speaker_key:
                self.starts.append(len(self.ids) - 2)

    def penalties(self):
        result = {}
        if self.text_start is not None:
            result = loop_penalties(
                self.ids[max(self.text_start, len(self.ids) - 48) :]
            )
        # Only discourage a third identical segment, including timestamps.
        # A short reply at another time is a different segment.
        if len(self.starts) >= 3:
            a, b, c = self.starts[-3:]
            n = len(self.ids) - c
            if (
                10 <= n < c - b
                and b - a == c - b
                and self.ids[a:b] == self.ids[b:c]
                and self.ids[c:] == self.ids[b : b + n]
            ):
                result[self.ids[b + n]] = 50.0
        return result

    def __call__(self, input_ids, scores):
        # The first call contains only the prompt.
        if self.first_step:
            self.first_step = False
            return scores
        self.advance(input_ids[0, -1].item())
        for token, penalty in self.penalties().items():
            scores[0, token] -= penalty
        return scores


def processors(tokenizer, vocab_size: int, stop_ids: list[int]):
    import xgrammar as xgr
    from transformers import LogitsProcessorList

    info = xgr.TokenizerInfo.from_huggingface(
        tokenizer, vocab_size=vocab_size, stop_token_ids=stop_ids
    )
    grammar = xgr.GrammarCompiler(info).compile_json_schema(
        json.dumps(_SCHEMA), any_whitespace=False, separators=(",", ":")
    )
    return LogitsProcessorList(
        [TextGuard(tokenizer), xgr.contrib.hf.LogitsProcessor(grammar)]
    )

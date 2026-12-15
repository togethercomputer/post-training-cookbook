r"""Qwen4 codec: the checkpoint's own Python chat encoder, parsed by control-token ids.

``Qwen/Qwen4-35B-A3B`` ships no tokenizer.json or Jinja template at its root. Its ``tokenization_qwen4.py``
(tiktoken) renders through ``encoding_qwen4.Qwen4ChatEncoder``, so the codec loads that tokenizer with
``trust_remote_code`` at a pinned revision and lets it render. The repo's ``tokenizer-compat/`` template renders
the same text but not always the same ids (control text in message data, whitespace at segment edges), so it is
never used. A conversation renders as::

    <|im_start|>system\nReasoning effort is set to high.<|im_end|>\n      (always first; tools go here)
    <|im_start|>user\n…<|im_end|>\n
    <|im_start|>assistant\n<think>…</think>…<tool_call>\n<function=…>…</function>\n</tool_call><|im_end|>\n
    <|im_start|>tool\n…\n<|im_end|>\n

The generation prompt ends in an open ``<think>`` (adaptive: the model may close it at once) or, with thinking
off, in an empty ``<think></think>``. ``<|im_end|>`` sits inside every rendered turn, so ``turn_terminator`` is
empty.

- ``thinking_effort`` is the encoder's ``reasoning_effort``: ``low``, ``high`` (the default) or ``xhigh``.
  ``enable_thinking=False`` renders effort ``off``, whatever the level.
- The encoder keeps the reasoning of every turn by default, so ``preserve_thinking=True`` changes nothing;
  ``False`` is forwarded and empties the think block of assistant turns before the last user message.
- The encoder strips the outer whitespace of content and reasoning when it re-renders a turn, so a sampled turn
  with whitespace there does not extend the next prompt, and ``split_turns`` starts a new sequence.

Message text is encoded with control tokens disallowed, so a ``<think>`` the model spells out in text is not a
marker. ``parse_response`` therefore splits on control-token ids, as the checkpoint's
``parse_assistant_response_ids`` does, and reads each call with that parser's grammar, which the checkpoint's
serving detector also uses: a call outside it fails the turn, and text between or after calls is dropped. Content
is stripped, as the encoder re-renders it. Arguments are typed by the declared schema, as for Qwen3.5. Endpoint
text has no ids left, so ``parse_completion`` splits it at the marker strings and parses only ``content``:
serving never runs a call written in reasoning.
"""

from __future__ import annotations

import itertools
import json
import re
from typing import TypeAlias

from transformers import PreTrainedTokenizerBase

from post_training_cookbook.codecs.base import (
    check_thinking_effort,
    load_tokenizer,
    messages_for_template,
    resolve_enable_thinking,
    with_turn_call_ids,
)
from post_training_cookbook.codecs.schema_coercion import coerce_by_schema, param_types_by_tool
from post_training_cookbook.types import Message, Role, ToolCall, ToolCallFunction, ToolSpec

# The tokenizer is checkpoint code, so the repo and revision that run are pinned together (bumping them is
# deliberate). The FP8 checkpoint ships the same tokenizer code and vocabulary.
QWEN4_REPO = "Qwen/Qwen4-35B-A3B"
QWEN4_REVISION = "e45bb9529f2e6c3f4c2c91984926a3e1619f296d"
_THINKING_EFFORTS = ("low", "high", "xhigh")

# 248044 BPE ranks come first, so every id from <|endoftext|> up is a control or reserved token.
_ENDOFTEXT = 248044
_IM_END = 248046
_TOOL_CALL_OPEN = 248058
_TOOL_CALL_CLOSE = 248059
_THINK_OPEN = 248068
_THINK_CLOSE = 248069
_CONTROL_IDS = {
    "<|endoftext|>": _ENDOFTEXT,
    "<|im_start|>": 248045,
    "<|im_end|>": _IM_END,
    "<tool_call>": _TOOL_CALL_OPEN,
    "</tool_call>": _TOOL_CALL_CLOSE,
    "<think>": _THINK_OPEN,
    "</think>": _THINK_CLOSE,
}
# generation_config.json stops on either.
_STOP_IDS = (_IM_END, _ENDOFTEXT)
# The control tokens `decode` keeps: the ones the response grammar is written in.
_DECODED_CONTROL_IDS = frozenset({_THINK_OPEN, _THINK_CLOSE, _TOOL_CALL_OPEN, _TOOL_CALL_CLOSE})
_CALL_MARKERS = {"<tool_call>": _TOOL_CALL_OPEN, "</tool_call>": _TOOL_CALL_CLOSE}
_CALL_MARKER_TEXT = {token_id: marker for marker, token_id in _CALL_MARKERS.items()}
_CALL_MARKER_RE = re.compile("(<tool_call>|</tool_call>)")
# The grammar of encoding_qwen4.parse_assistant_response_ids and qwen4_detector, inside the call markers. The
# detector also folds \r\n to \n in a call body; like the checkpoint's parser, this keeps it, so the turn re-renders
# to the ids it was sampled as.
_CALL_BODY_RE = re.compile(r"\r?\n<function=(?P<name>.*?)>\r?\n(?P<body>.*?)</function>\r?\n", re.DOTALL)
_PARAMETER_RE = re.compile(r"(?:^|\r?\n)<parameter=(?P<key>.*?)>\r?\n(?P<value>.*?)\r?\n</parameter>", re.DOTALL)

# Text after the think block, with each call marker kept as its id.
_Pieces: TypeAlias = list[str | int]


class Qwen4Codec:
    def __init__(
        self,
        model_name: str | None = None,
        *,
        hf_token: str | None = None,
        tokenizer: PreTrainedTokenizerBase | None = None,
        enable_thinking: bool | None = None,
        preserve_thinking: bool | None = None,
        thinking_effort: str | None = None,
    ) -> None:
        effort = check_thinking_effort(thinking_effort, supported=_THINKING_EFFORTS, family="Qwen4")
        self._thinking = (
            resolve_enable_thinking(enable_thinking=enable_thinking, preserve_thinking=preserve_thinking) is not False
        )
        # None keeps the encoder's default level; thinking off is a level of its own there.
        self._reasoning_effort = effort if self._thinking else "off"
        self._preserve_thinking = preserve_thinking
        # `model_name` only routes to this codec; the tokenizer always comes from the pinned repo.
        self._tokenizer = load_tokenizer(
            QWEN4_REPO, tokenizer=tokenizer, hf_token=hf_token, revision=QWEN4_REVISION, trust_remote_code=True
        )
        # The encoder tokenizes each segment through this hook; tokenizer-compat and Qwen3.6's tokenizer lack it.
        if not hasattr(self._tokenizer, "tokenize_segment"):
            raise ValueError(
                "Qwen4Codec needs the checkpoint's own tokenizer (trust_remote_code), not tokenizer-compat"
            )
        for marker, token_id in _CONTROL_IDS.items():
            if self.encode(marker) != [token_id]:
                raise ValueError(f"not a Qwen4 tokenizer: {marker} does not encode to [{token_id}]")

    def encode_messages(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        add_generation_prompt: bool = False,
    ) -> list[int]:
        # The checkpoint tokenizer's apply_chat_template defaults to add_generation_prompt=True and tokenize=False.
        kwargs: dict[str, object] = {"tokenize": True, "add_generation_prompt": add_generation_prompt}
        if self._reasoning_effort is not None:
            kwargs["reasoning_effort"] = self._reasoning_effort
        if self._preserve_thinking is not None:
            kwargs["preserve_thinking"] = self._preserve_thinking
        if tools:
            kwargs["tools"] = [{"type": "function", "function": t} for t in tools]
        return list(self._tokenizer.apply_chat_template(messages_for_template(messages), **kwargs))

    @staticmethod
    def parse_completion(
        *, content: str | None, reasoning: str | None, tools: list[ToolSpec] | None = None
    ) -> tuple[Message, bool]:
        pieces = [_CALL_MARKERS.get(part, part) for part in _CALL_MARKER_RE.split(content or "") if part]
        return _parse_turn(reasoning, pieces, tools)

    def parse_response(
        self, response_tokens: list[int], *, tools: list[ToolSpec] | None = None
    ) -> tuple[Message, bool]:
        stop = next((i for i, token in enumerate(response_tokens) if token in _STOP_IDS), len(response_tokens))
        ids = list(response_tokens[:stop])
        reasoning = None
        if self._thinking:
            # The generation prompt opened <think>, so a turn cut off before </think> is all reasoning.
            close = ids.index(_THINK_CLOSE) if _THINK_CLOSE in ids else len(ids)
            reasoning, ids = str(self._tokenizer.decode(ids[:close])), ids[close + 1 :]
        pieces: _Pieces = []
        for is_marker, run in itertools.groupby(ids, key=lambda token: token in _CALL_MARKER_TEXT):
            if is_marker:
                pieces.extend(run)
            else:
                pieces.append(str(self._tokenizer.decode(list(run))))
        return _parse_turn(reasoning, pieces, tools)

    def turn_terminator(self, next_role: Role | None) -> list[int]:
        return []

    def encode(self, text: str) -> list[int]:
        # Marker strings map to their control ids, as in the other families' tokenizers. No kwargs: any kwarg
        # sends the checkpoint tokenizer down the generic slow path.
        return list(self._tokenizer.encode(text))

    def decode(self, tokens: list[int]) -> str:
        # Filtered here rather than with skip_special_tokens, which would also drop the think and tool-call markers.
        kept = [token for token in tokens if token < _ENDOFTEXT or token in _DECODED_CONTROL_IDS]
        return str(self._tokenizer.decode(kept))


def _parse_turn(reasoning: str | None, pieces: _Pieces, tools: list[ToolSpec] | None) -> tuple[Message, bool]:
    """Content is the text before the first call; a call cut off or outside the grammar fails the turn."""
    msg = Message(role="assistant")
    if reasoning and reasoning.strip():
        msg["reasoning_content"] = reasoning
    first = pieces.index(_TOOL_CALL_OPEN) if _TOOL_CALL_OPEN in pieces else len(pieces)
    if content := _text(pieces[:first]).strip():
        msg["content"] = content
    param_types = param_types_by_tool(tools)
    calls: list[ToolCall] = []
    ok = True
    rest = pieces[first:]
    while _TOOL_CALL_OPEN in rest:
        rest = rest[rest.index(_TOOL_CALL_OPEN) + 1 :]
        if _TOOL_CALL_CLOSE not in rest:
            ok = False
            break
        close = rest.index(_TOOL_CALL_CLOSE)
        call = _parse_call(_text(rest[:close]), param_types)
        if call is None:
            ok = False
        else:
            calls.append(call)
        rest = rest[close + 1 :]
    if calls:
        msg["tool_calls"] = with_turn_call_ids(calls)
    return msg, ok


def _text(pieces: _Pieces) -> str:
    return "".join(piece if isinstance(piece, str) else _CALL_MARKER_TEXT[piece] for piece in pieces)


def _parse_call(body: str, param_types: dict[str, dict[str, str]]) -> ToolCall | None:
    match = _CALL_BODY_RE.fullmatch(body)
    if match is None or not (name := match.group("name").strip()):
        return None
    types_for_tool = param_types.get(name, {})
    arguments: dict[str, object] = {}
    for param in _PARAMETER_RE.finditer(match.group("body")):
        key, value = param.group("key", "value")
        arguments[key] = coerce_by_schema(value, types_for_tool.get(key))
    return ToolCall(id=None, function=ToolCallFunction(name=name, arguments=json.dumps(arguments)))

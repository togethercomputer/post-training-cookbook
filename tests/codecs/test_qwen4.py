"""Qwen4 codec, checked against the checkpoint's own encoder and parser.

The golden tests render conversations (single turn, system prompt, multi-turn reasoning, a tool loop with
out-of-order results, control text in message data, whitespace at segment edges, non-string arguments) under
every thinking setting the codec exposes. The codec's ids must equal what the checkpoint's ``Qwen4ChatEncoder``
renders for the same OpenAI-format messages. ``_README_IDS`` pins one render literally, from the checkpoint's
README, so a revision whose encoder renders differently fails here too. Parsing is compared with the checkpoint's
``parse_assistant_response_ids``. The shared suite round-trips the sampled turns built here
(``QWEN4_SAMPLED_TURNS``).
"""

from __future__ import annotations

import importlib
import json
from types import ModuleType, SimpleNamespace

import pytest
from transformers import AutoTokenizer

from post_training_cookbook.codecs import Qwen4Codec, get_codec, parse_completion
from post_training_cookbook.envs.base import Action
from post_training_cookbook.grpo.multi_turn import flatten_episode
from post_training_cookbook.sft.train import TRAIN_ON_ALL, render_conversation
from post_training_cookbook.types import Message, ToolCall, ToolCallFunction, ToolSpec
from tests.codecs import REFERENCE_MODELS, single_token

_MODEL = REFERENCE_MODELS["qwen4"]
_EOS = "<|im_end|>"

QWEN4_TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="lookup",
        description="Look up a record.",
        parameters={"type": "object", "properties": {"zip": {"type": "string"}, "n": {"type": "integer"}}},
    )
]


def _call(zip_code: str, n: int) -> str:
    return (
        f"<tool_call>\n<function=lookup>\n<parameter=zip>\n{zip_code}\n</parameter>\n"
        f"<parameter=n>\n{n}\n</parameter>\n</function>\n</tool_call>"
    )


# Turns as the model samples them after each thinking mode's generation prompt, through the stop token. Calls
# follow the content and each other with nothing in between.
QWEN4_SAMPLED_TURNS: dict[bool | None, dict[str, str]] = {
    None: {
        "reasoning-then-answer": "Found it.</think>Holder H-6666 is in 02139." + _EOS,
        "answer-without-reasoning": "</think>Holder H-6666 is in 02139." + _EOS,
        "reasoning-then-call": "Need the zip lookup.</think>" + _call("02139", 2) + _EOS,
        "content-then-calls": "Two lookups.</think>Checking both." + _call("02139", 2) + _call("32286", 3) + _EOS,
    },
    False: {
        "answer": "Holder H-6666 is in 02139." + _EOS,
        "parallel-calls": _call("02139", 2) + _call("32286", 3) + _EOS,
    },
}


def _lookup(call_id: str, zip_code: str, n: int) -> ToolCall:
    return ToolCall(
        id=call_id, function=ToolCallFunction(name="lookup", arguments=json.dumps({"zip": zip_code, "n": n}))
    )


_RUN_TOOL = ToolSpec(
    name="run",
    description="Run code.",
    parameters={
        "type": "object",
        "properties": {
            "code": {"type": "string"},
            "ratio": {"type": "number"},
            "flag": {"type": "boolean"},
            "opt": {"type": "null"},
            "tags": {"type": "array"},
            "meta": {"type": "object"},
        },
    },
)
_RUN_ARGUMENTS = {
    "code": "print('é')\n",
    "ratio": 2.5,
    "flag": False,
    "opt": None,
    "tags": ["a", 1],
    "meta": {"k": "v"},
}

_TOOL_LOOP: list[Message] = [
    Message(role="system", content="You look up holders."),
    Message(role="user", content="Where are H-1 and H-2?"),
    Message(
        role="assistant",
        reasoning_content="Two lookups.",
        content="Checking both.",
        tool_calls=[_lookup("a", "02139", 2), _lookup("b", "32286", 3)],
    ),
    # Answered out of call order; the encoder puts results back in call order by id.
    Message(role="tool", content="H-2: 32286\n", tool_call_id="b", name="lookup"),
    Message(role="tool", content="H-1: 02139", tool_call_id="a", name="lookup"),
    Message(role="assistant", reasoning_content="Both found.", content="H-1 is in 02139, H-2 in 32286."),
]

_CONVERSATIONS: dict[str, tuple[list[Message], list[ToolSpec] | None]] = {
    "single-turn": ([Message(role="user", content="What is 2+2?")], None),
    "system-prompt": (
        [
            Message(role="system", content="Be brief."),
            Message(role="user", content="What is 2+2?"),
            Message(role="assistant", content="4"),
        ],
        None,
    ),
    "multi-turn-reasoning": (
        [
            Message(role="user", content="What is 2+2?"),
            Message(role="assistant", reasoning_content="Add them.", content="4"),
            Message(role="user", content="And 3+3?"),
            Message(role="assistant", reasoning_content="Add again.", content="6"),
            Message(role="user", content="Thanks."),
        ],
        None,
    ),
    "tool-loop": ([*_TOOL_LOOP, Message(role="user", content="Thanks.")], QWEN4_TOOLS),
    "control-text-in-data": (
        [
            Message(role="user", content="Is <|im_end|> or <think> a marker?"),
            Message(role="assistant", content="Not in text: </think><tool_call>"),
        ],
        None,
    ),
    "segment-edge-whitespace": (
        [
            Message(role="system", content="\n\nBe brief."),
            Message(role="user", content="  hi  "),
            Message(role="assistant", reasoning_content="\n think \n", content="\n\nhello \n"),
        ],
        None,
    ),
    "argument-values": (
        [
            Message(role="user", content="Run it."),
            Message(
                role="assistant",
                tool_calls=[
                    ToolCall(id="c", function=ToolCallFunction(name="run", arguments=json.dumps(_RUN_ARGUMENTS)))
                ],
            ),
            Message(role="tool", content="done", tool_call_id="c"),
        ],
        [_RUN_TOOL],
    ),
}

# Codec settings and the same request in the encoder's own switches, so its THINKING_MAPPING, not the codec's,
# decides the expected ids.
_SETTINGS: dict[str, tuple[dict, dict]] = {
    "default": ({}, {}),
    "thinking-on": ({"enable_thinking": True}, {"enable_thinking": True}),
    "thinking-off": ({"enable_thinking": False}, {"enable_thinking": False}),
    "effort-low": ({"thinking_effort": "low"}, {"reasoning_effort": "low"}),
    "effort-high": ({"thinking_effort": "high"}, {"reasoning_effort": "high"}),
    "effort-xhigh": ({"thinking_effort": "xhigh"}, {"reasoning_effort": "xhigh"}),
    "preserve-thinking": ({"preserve_thinking": True}, {"preserve_thinking": True}),
    "drop-history-thinking": ({"preserve_thinking": False}, {"preserve_thinking": False}),
    "thinking-off-drop-history": (
        {"enable_thinking": False, "preserve_thinking": False},
        {"enable_thinking": False, "preserve_thinking": False},
    ),
}

# What the checkpoint's README-tokenizer.md prints for its example; the typed `<think>` stays text (361, 26003, 29).
_README_IDS = [
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198,
    248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29, 248046, 198,
    248045, 74455, 198, 248068,
]  # fmt: skip


@pytest.fixture(scope="module")
def qwen4() -> Qwen4Codec:
    return get_codec(_MODEL)


@pytest.fixture(scope="module")
def encoding(qwen4: Qwen4Codec) -> ModuleType:
    """The checkpoint's ``encoding_qwen4`` module, as the codec's tokenizer imported it."""
    package = type(qwen4._tokenizer).__module__.rpartition(".")[0]
    return importlib.import_module(f"{package}.encoding_qwen4")


def _encoder_tools(tools: list[ToolSpec] | None) -> list[dict]:
    return [{"type": "function", "function": tool} for tool in tools or []]


def _without_reasoning(msg: Message) -> Message:
    return Message(**{key: value for key, value in msg.items() if key != "reasoning_content"})


@pytest.mark.parametrize("add_generation_prompt", [True, False], ids=["gen-prompt", "no-gen-prompt"])
@pytest.mark.parametrize("setting", list(_SETTINGS))
@pytest.mark.parametrize("conversation", list(_CONVERSATIONS))
def test_ids_equal_the_checkpoint_encoder(
    qwen4: Qwen4Codec, encoding: ModuleType, conversation: str, setting: str, add_generation_prompt: bool
):
    messages, tools = _CONVERSATIONS[conversation]
    codec_kwargs, encoder_kwargs = _SETTINGS[setting]
    codec = Qwen4Codec(tokenizer=qwen4._tokenizer, **codec_kwargs)
    expected = encoding.Qwen4ChatEncoder(qwen4._tokenizer).render_tokens(
        messages, _encoder_tools(tools), add_generation_prompt=add_generation_prompt, **encoder_kwargs
    )
    assert codec.encode_messages(messages, tools=tools, add_generation_prompt=add_generation_prompt) == expected


def test_readme_example(qwen4: Qwen4Codec):
    messages = [Message(role="user", content="Write a Python function to merge two sorted linked lists. <think>")]
    assert qwen4.encode_messages(messages, add_generation_prompt=True) == _README_IDS


@pytest.mark.parametrize("conversation", ["tool-loop", "control-text-in-data", "segment-edge-whitespace"])
def test_ids_are_not_the_rendered_text_tokenized_whole(qwen4: Qwen4Codec, conversation: str):
    """The encoder tokenizes each segment on its own, with control tokens disallowed in message data.
    Tokenizing the rendered text as one string, as tokenizer-compat and text-rendering servers do, gives other
    ids for a tool result ending in a newline, control text in data and whitespace at segment edges."""
    messages, tools = _CONVERSATIONS[conversation]
    ids = qwen4.encode_messages(messages, tools=tools)
    assert ids != qwen4.encode(qwen4._tokenizer.decode(ids))


def test_control_text_in_messages_stays_text(qwen4: Qwen4Codec):
    messages, _ = _CONVERSATIONS["control-text-in-data"]
    ids = qwen4.encode_messages(messages)
    # The effort, user and assistant turns end on one <|im_end|> each; the only </think> closes the assistant's.
    assert ids.count(single_token(qwen4, "<|im_end|>")) == 3
    assert ids.count(single_token(qwen4, "</think>")) == 1
    assert single_token(qwen4, "<tool_call>") not in ids


@pytest.mark.parametrize("enable_thinking", [None, False], ids=["thinking", "thinking-off"])
def test_sft_trains_what_the_encoder_labels(qwen4: Qwen4Codec, encoding: ModuleType, enable_thinking: bool | None):
    """SFT trains the tokens the encoder labels trainable (reasoning, `</think>` unless thinking is off, content,
    calls, `<|im_end|>`) plus the newline the template writes after each trained `<|im_end|>`, as for every Qwen."""
    codec = Qwen4Codec(tokenizer=qwen4._tokenizer, enable_thinking=enable_thinking)
    messages = _TOOL_LOOP
    if enable_thinking is False:
        messages = [_without_reasoning(msg) for msg in messages]
    [sequence] = render_conversation(messages, codec=codec, train_on_what=TRAIN_ON_ALL, max_length=100_000)
    ids, labels = encoding.Qwen4ChatEncoder(qwen4._tokenizer).render_tokens_and_labels(
        messages, None, enable_thinking=enable_thinking
    )
    assert sequence.tokens == ids
    trained = [int(label != encoding.IGNORE_INDEX) for label in labels]
    im_end = single_token(qwen4, "<|im_end|>")
    for i, token in enumerate(ids[:-1]):
        if token == im_end and trained[i]:
            trained[i + 1] = 1
    assert sequence.loss_mask == trained


# Assistant turns of each shape the encoder renders, answering "Where is H-1?".
_TURNS: dict[str, Message] = {
    "answer": Message(role="assistant", content="It is 02139."),
    "reasoning-answer": Message(role="assistant", reasoning_content="H-1 is known.", content="It is 02139."),
    "reasoning-calls": Message(
        role="assistant",
        reasoning_content="Two lookups.",
        tool_calls=[_lookup("a", "02139", 2), _lookup("b", "32286", 3)],
    ),
    "content-call": Message(role="assistant", content="Checking.", tool_calls=[_lookup("a", "02139", 2)]),
    "no-argument-call": Message(
        role="assistant", tool_calls=[ToolCall(id="a", function=ToolCallFunction(name="ping", arguments="{}"))]
    ),
    "argument-values": _CONVERSATIONS["argument-values"][0][1],
}


@pytest.mark.parametrize("enable_thinking", [None, False], ids=["thinking", "thinking-off"])
@pytest.mark.parametrize("turn", list(_TURNS))
def test_parse_matches_the_checkpoint_parser(
    qwen4: Qwen4Codec, encoding: ModuleType, turn: str, enable_thinking: bool | None
):
    """Without tools both parsers read argument values as JSON where they parse, else as text."""
    codec = Qwen4Codec(tokenizer=qwen4._tokenizer, enable_thinking=enable_thinking)
    msg = _TURNS[turn]
    if enable_thinking is False:
        msg = _without_reasoning(msg)
    prompt = [Message(role="user", content="Where is H-1?")]
    gen_prompt = codec.encode_messages(prompt, add_generation_prompt=True)
    rendered = codec.encode_messages([*prompt, msg])
    response = rendered[len(gen_prompt) :]
    parsed, ok = codec.parse_response(response)
    assert ok
    # The checkpoint's parser reads the body from the think block the generation prompt opened.
    prefill = ["<think>"] if enable_thinking is None else ["<think>", "</think>"]
    reference = encoding.parse_assistant_response_ids(
        [single_token(qwen4, marker) for marker in prefill] + response, qwen4._tokenizer
    )
    assert parsed.get("reasoning_content") == (reference["reasoning_content"] or None)
    assert parsed.get("content") == reference["content"]
    calls = [
        (call["function"]["name"], json.loads(call["function"]["arguments"])) for call in parsed.get("tool_calls", [])
    ]
    assert calls == [(call["name"], call["arguments"]) for call in reference["tool_calls"]]
    assert codec.encode_messages([*prompt, parsed]) == rendered


def test_argument_types_follow_the_schema(qwen4: Qwen4Codec):
    messages, tools = _CONVERSATIONS["argument-values"]
    gen_prompt = qwen4.encode_messages(messages[:1], tools=tools, add_generation_prompt=True)
    response = qwen4.encode_messages(messages[:2], tools=tools)[len(gen_prompt) :]
    parsed, ok = qwen4.parse_response(response, tools=tools)
    assert ok
    assert json.loads(parsed["tool_calls"][0]["function"]["arguments"]) == _RUN_ARGUMENTS


def test_markers_written_as_text_are_not_parsed(qwen4: Qwen4Codec):
    """Only control-token ids are markers: a model that spells `</think>` or `<tool_call>` out in text has neither
    closed its think block nor called a tool."""
    text = "No </think> or <tool_call> here."
    spelled = qwen4._tokenizer.tokenize_segment(text, allow_special=False)
    eos = [single_token(qwen4, _EOS)]
    assert qwen4.parse_response(spelled + eos) == (Message(role="assistant", reasoning_content=text), True)
    thinking_off = Qwen4Codec(tokenizer=qwen4._tokenizer, enable_thinking=False)
    assert thinking_off.parse_response(spelled + eos) == (Message(role="assistant", content=text), True)


def test_decode_keeps_the_response_markers(qwen4: Qwen4Codec):
    sampled = "Need it.</think>Checking." + _call("02139", 2)
    assert qwen4.decode(qwen4.encode(sampled + _EOS)) == sampled


def test_turn_cut_mid_reasoning_is_reasoning(qwen4: Qwen4Codec):
    assert qwen4.parse_response(qwen4.encode("Still thinking about")) == (
        Message(role="assistant", reasoning_content="Still thinking about"),
        True,
    )


def test_call_cut_off_fails_and_keeps_complete_calls(qwen4: Qwen4Codec):
    cut = _call("32286", 3).removesuffix("</tool_call>")
    msg, ok = qwen4.parse_response(qwen4.encode("r</think>" + _call("02139", 2) + cut), tools=QWEN4_TOOLS)
    assert not ok
    assert [json.loads(call["function"]["arguments"]) for call in msg["tool_calls"]] == [{"zip": "02139", "n": 2}]


@pytest.mark.parametrize(
    "call",
    [
        "<tool_call>\nlookup 02139\n</tool_call>",
        "<tool_call><function=lookup>\n</function>\n</tool_call>",
        "<tool_call>\n<function=lookup>\n<parameter=zip>\n02139\n</parameter>\n</tool_call>",
    ],
    ids=["no-function", "no-newline-after-open", "no-function-close"],
)
def test_call_outside_the_checkpoint_grammar_fails(qwen4: Qwen4Codec, encoding: ModuleType, call: str):
    """The checkpoint's parser rejects these, and its serving detector runs none of them."""
    sampled = qwen4.encode("r</think>" + call + _EOS)
    msg, ok = qwen4.parse_response(sampled)
    assert not ok
    assert "tool_calls" not in msg
    with pytest.raises(ValueError, match="markup"):
        encoding.parse_assistant_response_ids([single_token(qwen4, "<think>"), *sampled], qwen4._tokenizer)


def test_call_without_a_name_fails(qwen4: Qwen4Codec):
    """The checkpoint's parser returns the blank name, but its serving detector drops the call."""
    call = "<tool_call>\n<function= >\n</function>\n</tool_call>"
    msg, ok = qwen4.parse_response(qwen4.encode("r</think>" + call + _EOS))
    assert not ok
    assert "tool_calls" not in msg


def test_unframed_parameter_is_not_an_argument(qwen4: Qwen4Codec):
    """As in the checkpoint's grammar, which serving runs: the call runs without that argument."""
    call = "<tool_call>\n<function=lookup>\n<parameter=zip>02139</parameter>\n</function>\n</tool_call>"
    msg, ok = qwen4.parse_response(qwen4.encode("r</think>" + call + _EOS), tools=QWEN4_TOOLS)
    assert ok
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {}


def test_text_after_the_calls_is_dropped(qwen4: Qwen4Codec):
    """As the checkpoint's parser and its serving detector drop it: the encoder has nowhere to render it."""
    msg, ok = qwen4.parse_response(qwen4.encode("r</think>Checking." + _call("02139", 2) + " Done." + _EOS))
    assert ok
    assert msg["content"] == "Checking."
    assert len(msg["tool_calls"]) == 1


def test_endoftext_ends_the_turn(qwen4: Qwen4Codec):
    msg, ok = qwen4.parse_response(qwen4.encode("r</think>Answer.<|endoftext|>stray"))
    assert ok
    assert msg["content"] == "Answer."


def test_whitespace_the_encoder_strips_splits_the_episode(qwen4: Qwen4Codec):
    """Re-rendering strips the outer whitespace of content and reasoning, so a turn sampled with it does not
    extend the next prompt; split_turns starts a new sequence rather than misaligning tokens."""
    prompt = [Message(role="user", content="Where is H-1?")]
    messages, actions = list(prompt), []
    for text in ("Known.</think>It is 02139.\n" + _EOS, "Known.</think>Yes." + _EOS):
        sampled = qwen4.encode(text)
        msg, ok = qwen4.parse_response(sampled)
        assert ok
        messages += [msg, Message(role="user", content="Sure?")]
        actions.append(Action(sampled, [0.0] * len(sampled)))
    assert len(flatten_episode(qwen4, messages, actions)) == 2


def test_parse_completion_matches_the_sampled_turn(qwen4: Qwen4Codec):
    """An endpoint that splits reasoning from content parses like the sampled tokens."""
    sampled = QWEN4_SAMPLED_TURNS[None]["content-then-calls"]
    expected = qwen4.parse_response(qwen4.encode(sampled), tools=QWEN4_TOOLS)
    content = "Checking both." + _call("02139", 2) + _call("32286", 3)
    assert parse_completion(_MODEL, content=content, reasoning="Two lookups.", tools=QWEN4_TOOLS) == expected


def test_parse_completion_keeps_a_call_in_reasoning_as_reasoning():
    """Serving never runs a call written in reasoning."""
    reasoning = "Calling.\n" + _call("02139", 2)
    assert parse_completion(_MODEL, content="", reasoning=reasoning, tools=QWEN4_TOOLS) == (
        Message(role="assistant", reasoning_content=reasoning),
        True,
    )


@pytest.mark.parametrize(
    "content",
    ["Checking." + _call("02139", 2) + " Done.", "Checking." + _call("02139", 2).removesuffix("</tool_call>")],
    ids=["text-after-call", "call-cut-off"],
)
def test_parse_completion_parses_content_as_a_sampled_turn(qwen4: Qwen4Codec, content: str):
    """Content parses as the same text sampled with thinking off."""
    thinking_off = Qwen4Codec(tokenizer=qwen4._tokenizer, enable_thinking=False)
    expected = thinking_off.parse_response(thinking_off.encode(content + _EOS), tools=QWEN4_TOOLS)
    assert parse_completion(_MODEL, content=content, reasoning=None, tools=QWEN4_TOOLS) == expected


def test_rejects_a_tokenizer_without_the_checkpoint_encoder():
    with pytest.raises(ValueError, match="tokenizer-compat"):
        Qwen4Codec(tokenizer=AutoTokenizer.from_pretrained(REFERENCE_MODELS["qwen3.5"]))


def test_rejects_an_encoder_with_other_control_ids():
    other = SimpleNamespace(tokenize_segment=lambda text, allow_special=False: [1], encode=lambda text: [1])
    with pytest.raises(ValueError, match="not a Qwen4 tokenizer"):
        Qwen4Codec(tokenizer=other)

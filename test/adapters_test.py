#
#   Muna
#   Copyright © 2026 NatML Inc. All Rights Reserved.
#

from importlib import import_module
from numpy import float32, int32, zeros
from PIL import Image
from pytest import mark, raises
from types import SimpleNamespace
from unittest.mock import Mock

from muna.beta import Annotations
from muna.beta.adapters import (
    AnthropicMessagesAdapter, OpenAICompletionsAdapter, OpenAIDepthAdapter,
    OpenAIEmbeddingsAdapter, OpenAIImageEditAdapter, OpenAIImageGenerationAdapter,
    OpenAIModel3DAdapter, OpenAISpeechAdapter, OpenAISpeechOptions,
    OpenAITranscriptionsAdapter, TypeSafeSystemOneAdapter,
)
from muna.beta.adapters._utils import get_parameter
from muna.beta.types import Audio
from muna.beta.openai import SpeechCreateResponse
from muna.beta.openai.embeddings import EmbeddingService
from muna.beta.openai.speech import SpeechService
from muna.types import Parameter, Prediction, Signature

CASES = [
    (
        OpenAICompletionsAdapter,
        {
            "inputs": [
                {
                    "name": "messages",
                    "dtype": "list",
                    "denotation": "openai.chat.completions.messages"
                }
            ],
            "outputs": [
                {
                    "name": "chunk",
                    "dtype": "dict",
                    "schema": {
                        "title": "ChatCompletionChunk"
                    }
                }
            ]
        },
    ),
    (
        AnthropicMessagesAdapter,
        {
            "inputs": [
                {
                    "name": "messages",
                    "dtype": "list",
                    "denotation": "openai.chat.completions.messages"
                }
            ],
            "outputs": [
                {
                    "name": "chunk",
                    "dtype": "dict",
                    "schema": {
                        "title": "ChatCompletionChunk"
                    }
                }
            ]
        },
    ),
    (
        OpenAIEmbeddingsAdapter,
        {
            "inputs": [
                {
                    "name": "texts",
                    "dtype": "list",
                    "denotation": "openai.embeddings.texts"
                }
            ],
            "outputs": [
                {
                    "name": "vectors",
                    "dtype": "float32",
                    "denotation": "embedding"
                }
            ]
        },
    ),
    (
        OpenAIImageGenerationAdapter,
        {
            "inputs": [
                {
                    "name": "prompt",
                    "dtype": "string",
                    "denotation": "openai.images.prompt"
                }
            ],
            "outputs": [
                {
                    "name": "images",
                    "dtype": "image_list"
                }
            ]
        },
    ),
    (
        OpenAIImageEditAdapter,
        {
            "inputs": [
                {
                    "name": "prompt",
                    "dtype": "string",
                    "denotation": "openai.images.prompt"
                },
                {
                    "name": "images",
                    "dtype": "image_list",
                    "denotation": "openai.chat.completions.images"
                }
            ],
            "outputs": [
                {
                    "name": "images",
                    "dtype": "image_list"
                }
            ]
        },
    ),
    (
        OpenAIDepthAdapter,
        {
            "inputs": [
                {
                    "name": "prompt",
                    "dtype": "string",
                    "denotation": "openai.images.prompt"
                },
                {
                    "name": "images",
                    "dtype": "image_list",
                    "denotation": "openai.chat.completions.images"
                }
            ],
            "outputs": [
                {
                    "name": "depth",
                    "dtype": "array_list",
                    "denotation": "depth_map"
                }
            ]
        },
    ),
    (
        OpenAISpeechAdapter,
        {
            "inputs": [
                {
                    "name": "text",
                    "dtype": "string",
                    "denotation": "openai.audio.speech.input"
                },
                {
                    "name": "voice",
                    "dtype": "string",
                    "denotation": "openai.audio.speech.voice"
                }
            ],
            "outputs": [
                {
                    "name": "audio",
                    "dtype": "float32",
                    "denotation": "audio",
                    "sampleRate": 24000
                }
            ]
        },
    ),
    (
        OpenAITranscriptionsAdapter,
        {
            "inputs": [
                {
                    "name": "audio",
                    "dtype": "float32",
                    "denotation": "audio",
                    "sampleRate": 16000
                }
            ],
            "outputs": [
                {
                    "name": "text",
                    "dtype": "string"
                }
            ]
        },
    ),
    (
        TypeSafeSystemOneAdapter,
        {
            "inputs": [
                {
                    "name": "state",
                    "dtype": "list",
                    "denotation": "typesafe.systemone.state"
                },
                {
                    "name": "questions",
                    "dtype": "dict",
                    "denotation": "typesafe.systemone.questions"
                }
            ],
            "outputs": [
                {
                    "name": "response",
                    "dtype": "dict",
                    "schema": {
                        "title": "SystemOneResponse"
                    }
                }
            ]
        },
    ),
    (
        OpenAIModel3DAdapter,
        {
            "inputs": [
                {
                    "name": "prompt",
                    "dtype": "string",
                    "denotation": "openai.images.prompt"
                },
                {
                    "name": "images",
                    "dtype": "image_list",
                    "denotation": "openai.chat.completions.images"
                }
            ],
            "outputs": [
                {
                    "name": "asset",
                    "dtype": "binary",
                    "denotation": "3d"
                }
            ]
        },
    ),
]

@mark.parametrize(
    "adapter_type,payload",
    CASES,
    ids=[adapter.__name__ for adapter, _ in CASES]
)
def test_signature_matching_is_optional_and_strict(adapter_type, payload):
    signature = Signature.model_validate(payload)
    original = signature.model_dump()
    adapter = adapter_type.from_signature(signature)
    assert adapter is not None
    assert signature.model_dump() == original
    assert adapter_type.from_signature(Signature(inputs=[], outputs=[])) is None

    missing_output = signature.model_copy(deep=True)
    missing_output.outputs = []
    assert adapter_type.from_signature(missing_output) is None

    wrong_type = signature.model_copy(deep=True)
    wrong_type.inputs[0].dtype = "bool"
    assert adapter_type.from_signature(wrong_type) is None

    unsupported = signature.model_copy(deep=True)
    unsupported.inputs.append(Parameter(name="unsupported", dtype="binary"))
    assert adapter_type.from_signature(unsupported) is None

    duplicate_name = signature.model_copy(deep=True)
    duplicate_name.inputs.append(Parameter(name=signature.inputs[0].name, dtype="bool", optional=True))
    assert adapter_type.from_signature(duplicate_name) is None

    ambiguous = signature.model_copy(deep=True)
    duplicate = ambiguous.inputs[0].model_copy(update={"name": "duplicate"})
    ambiguous.inputs.append(duplicate)
    assert adapter_type.from_signature(ambiguous) is None

    ambiguous_output = signature.model_copy(deep=True)
    ambiguous_output.outputs.append(ambiguous_output.outputs[0].model_copy(update={"name": "duplicate"}))
    assert adapter_type.from_signature(ambiguous_output) is None

    optional = signature.model_copy(deep=True)
    optional.inputs.append(Parameter(name="unused", dtype="bool", optional=True))
    assert adapter_type.from_signature(optional) is not None

@mark.parametrize(
    "adapter_type,payload",
    CASES,
    ids=[adapter.__name__ for adapter, _ in CASES]
)
def test_matching_does_not_hide_unexpected_errors(adapter_type, payload, monkeypatch):
    signature = Signature.model_validate(payload)
    module = import_module(adapter_type.__module__)
    def broken_lookup(*args, **kwargs):
        raise ValueError("Unexpected lookup bug")
    monkeypatch.setattr(module, "get_parameter", broken_lookup)
    with raises(ValueError, match="Unexpected lookup bug"):
        adapter_type.from_signature(signature)

@mark.parametrize("adapter_type", [OpenAICompletionsAdapter, AnthropicMessagesAdapter])
@mark.parametrize("denotation", [None, "openai.chat.completions.tools"])
def test_chat_requires_messages_denotation(adapter_type, denotation):
    signature = Signature.model_validate(CASES[0][1])
    signature.inputs[0].denotation = denotation
    signature.inputs[0].value_schema = {
        "type": "array",
        "items": {"type": "object", "title": "Message"}
    }
    assert adapter_type.from_signature(signature) is None

@mark.parametrize("adapter_type", [OpenAICompletionsAdapter, AnthropicMessagesAdapter])
def test_chat_matches_messages_by_denotation(adapter_type):
    signature = Signature.model_validate(CASES[0][1])
    signature.inputs[0].name = "conversation"
    signature.inputs.append(Parameter(name="unrelated", dtype="list", optional=True))
    adapter = adapter_type.from_signature(signature)
    assert adapter is not None
    assert adapter.messages.name == "conversation"

def test_ambiguous_optional_parameter_is_omitted():
    signature = Signature.model_validate(CASES[0][1])
    signature.inputs.extend([
        Parameter(name=name, dtype="float32", optional=True, denotation="openai.chat.completions.temperature")
        for name in ("first", "second")
    ])
    for adapter_type in (OpenAICompletionsAdapter, AnthropicMessagesAdapter):
        adapter = adapter_type.from_signature(signature)
        assert adapter is not None
        assert adapter.temperature is None

def test_client_rejects_incompatible_signature_before_inference_and_caching():
    predictors = Mock()
    predictors.retrieve.return_value = SimpleNamespace(signature=Signature(inputs=[], outputs=[]))
    predictions = Mock()
    service = EmbeddingService(predictors, predictions)
    for _ in range(2):
        with raises(ValueError, match="Predictor @test/model does not support embeddings"):
            service.create(input="Hello", model="@test/model")
    assert predictors.retrieve.call_count == 2
    predictions.create.assert_not_called()

def test_adaptation_failures_still_raise():
    adapter = OpenAIEmbeddingsAdapter.from_signature(Signature.model_validate(CASES[2][1]))
    prediction = Prediction(id="pred_test", tag="@test/model", created="2026-11-17T00:00:00Z", results=[])
    with raises(ValueError, match="did not return"):
        adapter.adapt(prediction)

def test_parameter_lookup_returns_none_unless_exactly_one_parameter_matches():
    first = Parameter(name="first", dtype="string", denotation="prompt")
    second = Parameter(name="second", dtype="string", denotation="prompt")
    assert get_parameter([], dtype="string") == (None, None)
    assert get_parameter([first], dtype="string", denotation="other") == (None, None)
    assert get_parameter([first], dtype="float32") == (None, None)
    assert get_parameter([first], dtype="string", denotation="prompt") == (0, first)
    assert get_parameter([first, second], dtype="string", denotation="prompt") == (None, None)

def test_speech_delivery_instructions():
    signature = Signature.model_validate(next(payload for adapter, payload in CASES if adapter is OpenAISpeechAdapter))
    parameter = Annotations.SpeechInstructions(
        description="Delivery style.",
        dtype="string",
        optional=True
    )
    signature.inputs.append(parameter.model_copy(update={"name": "delivery"}))
    adapter = OpenAISpeechAdapter.from_signature(signature)
    assert adapter.inputs(input="Hello", voice="S0") == {"text": "Hello", "voice": "S0"}
    assert adapter.inputs(input="Hello", voice="S0", instructions="Speak calmly.") == {
        "text": "Hello", "voice": "S0", "delivery": "Speak calmly."
    }
    prediction = Prediction(
        id="pred_test", tag="@test/speech", created="2026-12-11T00:00:00Z",
        results=[zeros(24, dtype=float32)], latency=250.0
    )
    predictions = SimpleNamespace(create=Mock(return_value=prediction))
    predictors = SimpleNamespace(retrieve=Mock(return_value=SimpleNamespace(signature=signature)))
    service = SpeechService(predictors, predictions)
    response = service.create(
        model="@test/speech", input="Hello", voice="S0",
        instructions="Speak calmly.", response_format="pcm"
    )
    assert isinstance(response, SpeechCreateResponse)
    assert set(type(response).model_fields) == {"content", "response"}
    assert response.content == prediction.results[0].tobytes()
    assert response.response.content == response.content
    assert response.response.status_code == 200
    assert dict(response.response.headers) == {
        "Content-Type": "audio/pcm;rate=24000;channels=1;encoding=float;bits=32",
        "Content-Length": "96"
    }
    assert predictions.create.call_args.kwargs["inputs"]["delivery"] == "Speak calmly."

@mark.parametrize("shape", [(24,), (24, 2)])
@mark.parametrize("response_format", ["pcm", "wav"])
@mark.parametrize("latency", [None, 250.0])
def test_speech_adapter_returns_audio_and_facts_without_http(shape, response_format, latency):
    signature = Signature.model_validate(next(payload for adapter, payload in CASES if adapter is OpenAISpeechAdapter))
    adapter = OpenAISpeechAdapter.from_signature(signature)
    # A noncontiguous view exercises dense encoding without changing frame counts.
    audio = zeros((48, *shape[1:]), dtype=float32)[::2]
    prediction = Prediction(
        id="pred_test", tag="@test/speech", created="2026-12-11T00:00:00Z",
        results=[audio], latency=latency
    )
    response = adapter.adapt(prediction, OpenAISpeechOptions(response_format=response_format))
    assert response.duration == 24 / 24000
    assert response.latency == latency
    assert set(type(response).model_fields) == {"content", "mime", "duration", "latency"}
    if response_format == "pcm":
        channels = shape[1] if len(shape) == 2 else 1
        assert response.mime == f"audio/pcm;rate=24000;channels={channels};encoding=float;bits=32"
        assert response.content == audio.tobytes()
    else:
        assert response.mime == "audio/wav;rate=24000"
        assert response.content.startswith(b"RIFF")

@mark.parametrize("instructions", [None, "", "   "])
def test_speech_without_delivery_support_accepts_no_instructions(instructions):
    signature = Signature.model_validate(next(payload for adapter, payload in CASES if adapter is OpenAISpeechAdapter))
    adapter = OpenAISpeechAdapter.from_signature(signature)
    assert adapter.inputs(input="Hello", voice="S0", instructions=instructions) == {"text": "Hello", "voice": "S0"}

def test_speech_without_delivery_support_rejects_instructions():
    signature = Signature.model_validate(next(payload for adapter, payload in CASES if adapter is OpenAISpeechAdapter))
    adapter = OpenAISpeechAdapter.from_signature(signature)
    with raises(ValueError, match="does not support instructions"):
        adapter.inputs(input="Hello", voice="S0", instructions="Speak calmly.")

@mark.parametrize("invalid", ["duplicate", "wrong_dtype"])
def test_speech_delivery_annotations_reject_ambiguous_or_wrong_types(invalid):
    signature = Signature.model_validate(next(payload for adapter, payload in CASES if adapter is OpenAISpeechAdapter))
    parameter = Annotations.SpeechInstructions(description="Delivery style.", dtype="string", optional=True)
    signature.inputs.append(parameter.model_copy(update={"name": "delivery"}))
    if invalid == "duplicate":
        signature.inputs.append(parameter.model_copy(update={"name": "other_delivery"}))
    else:
        signature.inputs[-1].dtype = "bool"
    assert OpenAISpeechAdapter.from_signature(signature) is None


@mark.parametrize(
    "adapter_type,payload",
    CASES,
    ids=[adapter.__name__ for adapter, _ in CASES]
)
def test_extra_arguments_across_adapters(adapter_type, payload):
    image = Image.new("RGB", (1, 1))
    messages = [{"role": "user", "content": "Hello"}]
    arguments = {
        OpenAICompletionsAdapter: {"messages": messages},
        AnthropicMessagesAdapter: {"messages": messages, "max_tokens": 8},
        OpenAIEmbeddingsAdapter: {"input": "Hello"},
        OpenAIImageGenerationAdapter: {"prompt": "Hello"},
        OpenAIImageEditAdapter: {"images": [image], "prompt": "Hello"},
        OpenAIDepthAdapter: {"images": [image], "prompt": "Hello"},
        OpenAIModel3DAdapter: {"images": [image], "prompt": "Hello"},
        OpenAISpeechAdapter: {"input": "Hello", "voice": "S0"},
        OpenAITranscriptionsAdapter: {
            "file": Audio(samples=zeros((16, 1), dtype=float32), sample_rate=16000, channel_count=1)
        },
        TypeSafeSystemOneAdapter: {
            "state": "Hello", "questions": {"ready": {"type": "noul", "instructions": "Ready?"}}
        }
    }[adapter_type]
    signature = Signature.model_validate(payload)
    signature.inputs.extend([
        Parameter(name="custom_budget", dtype="int32", min=1, max=2047),
        Parameter(name="custom_flag", dtype="bool", optional=True)
    ])
    adapter = adapter_type.from_signature(signature)
    assert adapter is not None
    with raises(ValueError, match="Missing required predictor argument: custom_budget"):
        adapter.inputs(**arguments)
    inputs = adapter.inputs(**arguments, extra={"custom_budget": 512})
    assert inputs["custom_budget"].dtype == int32
    assert inputs["custom_budget"].shape == ()
    assert inputs["custom_budget"].item() == 512
    assert "custom_flag" not in inputs
    assert adapter.inputs(**arguments, extra={"custom_budget": 512, "custom_flag": True})["custom_flag"] is True


def test_ambiguous_optional_role_cannot_be_supplied_through_extra():
    signature = Signature.model_validate(CASES[0][1])
    signature.inputs.extend([
        Parameter(name=name, dtype="float32", optional=True, denotation="openai.chat.completions.temperature")
        for name in ("first", "second")
    ])
    for adapter_type in (OpenAICompletionsAdapter, AnthropicMessagesAdapter):
        adapter = adapter_type.from_signature(signature)
        arguments = {"messages": [{"role": "user", "content": "Hello"}]}
        if adapter_type is AnthropicMessagesAdapter:
            arguments["max_tokens"] = 8
        with raises(ValueError, match="Unsupported predictor argument: first"):
            adapter.inputs(**arguments, extra={"first": 0.5})

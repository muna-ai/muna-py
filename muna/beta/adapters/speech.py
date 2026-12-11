#
#   Muna
#   Copyright © 2026 NatML Inc. All Rights Reserved.
#

from __future__ import annotations
from numpy import ascontiguousarray, ndarray
from pydantic import BaseModel, ConfigDict, Field, JsonValue
from typing import Literal

from ...c import Value as NativeValue
from ...types import Dtype, Parameter, Prediction, Signature, Value
from ._adapter import Adapter
from ._extra import extra_parameters
from ._utils import decode, get_parameter, result, FLOATS

SpeechResponseFormat = Literal["mp3", "opus", "aac", "flac", "wav", "pcm"]
SpeechStreamFormat = Literal["audio", "sse"]

class SpeechAdapterResponse(BaseModel):
    """
    Encoded audio and measurement facts, independent of HTTP response construction.
    """
    content: bytes
    mime: str
    duration: float = Field(description="Generated audio duration in seconds.")
    latency: float | None = Field(description="Native predictor latency in milliseconds, excluding audio encoding and transport.")

class OpenAISpeechOptions(BaseModel, **ConfigDict(extra="forbid", frozen=True, strict=True)):
    """
    Speech encoding options. SSE audio streaming is not yet supported.
    """
    response_format: SpeechResponseFormat = "mp3"
    stream_format: Literal["audio"] = "audio"

class OpenAISpeechAdapter(Adapter[Prediction, OpenAISpeechOptions, SpeechAdapterResponse]):
    """
    Prepare speech inputs and encode native or remote PCM predictions.
    """
    kind: Literal["openai.audio.speech.create"] = Field("openai.audio.speech.create", init=False)
    input: Parameter
    voice: Parameter | None = None
    output: int
    sample_rate: int
    speed: Parameter | None = None
    instructions: Parameter | None = None

    @classmethod
    def from_signature(cls, signature: Signature) -> OpenAISpeechAdapter | None:
        """
        Create an OpenAI speech adapter from a predictor signature.
        """
        signature = signature.model_copy(deep=True)
        # Explicit prompt annotation opts into speech generation. Voice and
        # speed are independent capabilities; fixed-voice models omit voice.
        _, input = get_parameter(
            signature.inputs,
            dtype=Dtype.string,
            denotation="openai.audio.speech.input"
        )
        if input is None:
            return None
        _, voice = get_parameter(
            signature.inputs,
            dtype=Dtype.string,
            denotation="openai.audio.speech.voice"
        )
        _, speed = get_parameter(
            signature.inputs,
            dtype=FLOATS,
            denotation="openai.audio.speech.speed"
        )
        _, instructions = get_parameter(
            signature.inputs,
            dtype=Dtype.string,
            denotation="openai.audio.speech.instructions"
        )
        # Even optional duplicate roles make the signature ambiguous.
        for denotation, parameter in (
            ("openai.audio.speech.input", input),
            ("openai.audio.speech.voice", voice),
            ("openai.audio.speech.speed", speed),
            ("openai.audio.speech.instructions", instructions)
        ):
            count = sum(param.denotation == denotation for param in signature.inputs)
            if count > 1 or (count and parameter is None):
                return None
        additional = extra_parameters(
            signature,
            {
                "openai.audio.speech.input": input,
                "openai.audio.speech.voice": voice,
                "openai.audio.speech.speed": speed,
                "openai.audio.speech.instructions": instructions
            },
            reserved={ "input", "voice", "speed", "instructions" }
        )
        if additional is None:
            return None
        # Audio output
        output, audio = get_parameter(
            signature.outputs,
            dtype=Dtype.float32,
            denotation="audio"
        )
        if audio is None:
            return None
        if audio.sample_rate is None or audio.sample_rate <= 0:
            return None
        # Return
        return cls(
            input=input,
            voice=voice,
            speed=speed,
            instructions=instructions,
            output=output,
            sample_rate=audio.sample_rate,
            additional_parameters=additional,
        )

    def inputs(
        self,
        *,
        input: str,
        voice: str | None = None,
        speed: float = 1.,
        instructions: str | None = None,
        extra: dict[str, JsonValue] | None = None
    ) -> dict[str, Value]:
        inputs = { self.input.name: input }
        if self.instructions is not None:
            if instructions is not None:
                inputs[self.instructions.name] = instructions
            elif not self.instructions.optional:
                raise ValueError("This speech predictor requires instructions")
        elif instructions is not None and instructions.strip():
            raise ValueError("This speech predictor does not support instructions")
        if self.voice is not None:
            if voice is not None:
                inputs[self.voice.name] = voice
            elif not self.voice.optional:
                raise ValueError("This speech predictor requires a voice")
        if self.speed is not None:
            inputs[self.speed.name] = speed
        return self._bind_extra_inputs(inputs, extra)

    def adapt(
        self,
        prediction: Prediction,
        options: OpenAISpeechOptions | None = None
    ) -> SpeechAdapterResponse:
        options = options or OpenAISpeechOptions()
        audio = decode(result(prediction, self.output), Dtype.float32)
        if not isinstance(audio, ndarray) or audio.dtype != "float32" or audio.ndim not in (1, 2):
            raise ValueError("Speech output must be float32 PCM shaped [frames] or [frames, channels]")
        if any(size <= 0 for size in audio.shape):
            raise ValueError("Speech output must contain audio samples")
        # Native serialization consumes a dense buffer without NumPy strides.
        content, content_type = _create_response_data(
            ascontiguousarray(audio),
            sample_rate=self.sample_rate,
            response_format=options.response_format
        )
        return SpeechAdapterResponse(
            content=content,
            mime=content_type,
            duration=audio.shape[0] / self.sample_rate,
            latency=prediction.latency
        )

def _create_response_data(
    audio: ndarray,
    *,
    sample_rate: int,
    response_format: SpeechResponseFormat
) -> tuple[bytes, str]:
    channels = audio.shape[1] if audio.ndim == 2 else 1 # assume interleaved
    if response_format == "pcm":
        content_type = ";".join([
            f"audio/pcm",
            f"rate={sample_rate}",
            f"channels={channels}",
            f"encoding=float",
            f"bits=32"
        ])
        data = audio.tobytes()
        return data, content_type
    with NativeValue.from_object(audio) as audio_value:
        content_type = f"audio/{response_format};rate={sample_rate}"
        data = audio_value.serialize(content_type)
        return data, content_type

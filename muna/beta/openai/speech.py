#
#   Muna
#   Copyright © 2026 NatML Inc. All Rights Reserved.
#

from __future__ import annotations
from pydantic import JsonValue
from ...services import PredictorService, PredictionService
from ...types import Acceleration, Device
from ..adapters.speech import (
    OpenAISpeechAdapter, OpenAISpeechOptions, SpeechCreateResponse,
    SpeechResponseFormat, SpeechStreamFormat
)

class SpeechService:
    """
    Speech service.
    """

    def __init__(
        self,
        predictors: PredictorService,
        predictions: PredictionService
    ):
        self.__predictors = predictors
        self.__predictions = predictions
        self.__cache: dict[str, OpenAISpeechAdapter] = {}

    def create(
        self,
        *,
        input: str,
        model: str,
        voice: str | None = None,
        response_format: SpeechResponseFormat="mp3",
        speed: float=1.,
        instructions: str | None=None,
        stream_format: SpeechStreamFormat="audio",
        acceleration: Acceleration="local_auto",
        devices: list[Device | str] | None=None,
        extra_body: dict[str, JsonValue] | None = None
    ) -> SpeechCreateResponse:
        """
        Generate audio from the input text.

        Parameters:
            input (str): The text to generate audio for.
            model (str): Speech generation model tag.
            voice (str | None): Voice to use when generating the audio.
            response_format ("mp3" | "opus" | "aac" | "flac" | "wav" | "pcm"): Audio output format.
            speed (float): The speed of the generated audio. Defaults to 1.0.
            instructions (str | None): Control the voice of your generated audio with additional instructions.
            stream_format ("audio" | "sse"):  The format to stream the audio in.
            acceleration (Acceleration): Prediction acceleration.
            devices (list): Local compute devices.
            extra_body (dict): Additional predictor parameters, validated against the model signature.
        """
        # Ensure adapter
        if model not in self.__cache:
            predictor = self.__predictors.retrieve(model)
            if predictor is None:
                raise ValueError(f"Predictor {model} could not be found")
            adapter = OpenAISpeechAdapter.from_signature(predictor.signature)
            if adapter is None:
                raise ValueError(f"Predictor {model} does not support speech generation")
            self.__cache[model] = adapter
        # Predict
        adapter = self.__cache[model]
        inputs = adapter.inputs(
            input=input,
            voice=voice,
            speed=speed,
            instructions=instructions,
            extra=extra_body
        )
        prediction = self.__predictions.create(
            tag=model,
            inputs=inputs,
            acceleration=acceleration,
            devices=devices,
            passthrough=True
        )
        # Adapt
        options = OpenAISpeechOptions(
            response_format=response_format,
            stream_format=stream_format
        )
        response = adapter.adapt(prediction, options)
        # Return
        return response

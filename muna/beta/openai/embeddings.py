# 
#   Muna
#   Copyright © 2026 NatML Inc. All Rights Reserved.
#

from pydantic import JsonValue
from typing import Literal

from ...services import PredictorService, PredictionService
from ...types import Acceleration, Device
from ..adapters import (
    EmbeddingCreateResponse, EmbeddingInput,
    OpenAIEmbeddingsAdapter, OpenAIEmbeddingsOptions
)

class EmbeddingService:
    """
    Embedding service.
    """

    def __init__(
        self,
        predictors: PredictorService,
        predictions: PredictionService
    ):
        self.__predictors = predictors
        self.__predictions = predictions
        self.__cache: dict[str, OpenAIEmbeddingsAdapter] = {}

    def create(
        self,
        *,
        input: EmbeddingInput | list[EmbeddingInput | dict],
        model: str,
        dimensions: int | None=None,
        encoding_format: Literal["float", "base64"] | None=None,
        acceleration: Acceleration="local_auto",
        devices: list[Device | str] | None=None,
        extra_body: dict[str, JsonValue] | None = None
    ) -> EmbeddingCreateResponse:
        """
        Create embeddings from texts and base64 image data URLs.

        Parameters:
            input (str | list): Texts, image data URLs, or typed text/image content parts.
            model (str): Embedding model tag.
            dimensions (int): The number of dimensions the resulting output embeddings should have. Only supported by Matryoshka embedding models.
            encoding_format (str): The format to return the embeddings in.
            acceleration (Acceleration): Prediction acceleration.
            devices (list): Local compute devices.
            extra_body (dict): Additional predictor parameters, validated against the model signature.
        """
        # Ensure adapter
        if model not in self.__cache:
            predictor = self.__predictors.retrieve(model)
            if predictor is None:
                raise ValueError(f"Predictor {model} could not be found")
            adapter = OpenAIEmbeddingsAdapter.from_signature(predictor.signature)
            if adapter is None:
                raise ValueError(f"Predictor {model} does not support embeddings")
            self.__cache[model] = adapter
        # Create prediction
        adapter = self.__cache[model]
        inputs = adapter.inputs(
            input=input,
            dimensions=dimensions,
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
        options = OpenAIEmbeddingsOptions(encoding_format=encoding_format or "float")
        response = adapter.adapt(prediction, options)
        # Return
        return response

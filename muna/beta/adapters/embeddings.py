#
#   Muna
#   Copyright © 2026 NatML Inc. All Rights Reserved.
#

from __future__ import annotations
from base64 import b64decode, b64encode
from binascii import Error as Base64Error
from io import BytesIO
from PIL import Image
from numpy import ndarray
from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter
from typing import Literal

from ...types import Dtype, Parameter, Prediction, Signature, Value
from .completions import ChatCompletionContentPartImage, ChatCompletionContentPartText
from ._adapter import Adapter
from ._extra import extra_parameters
from ._utils import decode, get_parameter, result, INTEGERS

EmbeddingInput = str | ChatCompletionContentPartText | ChatCompletionContentPartImage

class Embedding(BaseModel):
    object: Literal["embedding"]
    embedding: list[float] | str
    index: int

class EmbeddingCreateResponse(BaseModel):
    class Usage(BaseModel):
        prompt_tokens: int
        total_tokens: int
    object: Literal["list"]
    model: str
    data: list[Embedding]
    usage: Usage

class OpenAIEmbeddingsOptions(BaseModel, **ConfigDict(extra="forbid", frozen=True, strict=True)):
    """
    Encoding for each vector in the embeddings response.
    """
    encoding_format: Literal["float", "base64"] = "float"

class OpenAIEmbeddingsAdapter(Adapter[Prediction, OpenAIEmbeddingsOptions, EmbeddingCreateResponse]):
    """
    Split text and image inputs and adapt the predictor's embedding matrix.
    """
    kind: Literal["openai.embeddings.create"] = Field("openai.embeddings.create", init=False)
    input: Parameter | None = None
    images: Parameter | None = None
    output: int
    dimensions: Parameter | None = None
    usage: int | None = None

    @classmethod
    def from_signature(cls, signature: Signature) -> OpenAIEmbeddingsAdapter | None:
        """
        Create an OpenAI embeddings adapter from a predictor signature.
        """
        signature = signature.model_copy(deep=True)
        # Text input
        _, input = get_parameter(
            signature.inputs,
            dtype=Dtype.list,
            denotation="openai.embeddings.texts"
        )
        _, images = get_parameter(
            signature.inputs,
            dtype=Dtype.image_list,
            denotation="openai.embeddings.images"
        )
        # Reject ambiguous bindings even when another modality is available.
        if sum(p.dtype == Dtype.list and p.denotation == "openai.embeddings.texts" for p in signature.inputs) > 1:
            return None
        if sum(p.dtype == Dtype.image_list and p.denotation == "openai.embeddings.images" for p in signature.inputs) > 1:
            return None
        if input is None and images is None:
            return None
        # Matryoshka dimensions
        _, dimensions = get_parameter(
            signature.inputs,
            dtype=INTEGERS,
            denotation="openai.embeddings.dims"
        )
        if sum(p.dtype in INTEGERS and p.denotation == "openai.embeddings.dims" for p in signature.inputs) > 1:
            return None
        # Validate inputs
        additional = extra_parameters(
            signature,
            {
                "openai.embeddings.texts": input,
                "openai.embeddings.images": images,
                "openai.embeddings.dims": dimensions
            },
            reserved={ "input", "dimensions" }
        )
        if additional is None:
            return None
        # Embedding matrix
        output, _ = get_parameter(
            signature.outputs,
            dtype=Dtype.float32,
            denotation="embedding"
        )
        if output is None:
            return None
        # Token usage
        _, usage = get_parameter(
            [param for param in signature.outputs if (param.value_schema or {}).get("title") == "Usage"],
            dtype=Dtype.dict
        )
        # Return
        return cls(
            input=input,
            images=images,
            output=output,
            dimensions=dimensions,
            usage=signature.outputs.index(usage) if usage is not None else None,
            additional_parameters=additional,
        )

    def inputs(
        self,
        *,
        input: EmbeddingInput | list[EmbeddingInput | dict],
        dimensions: int | None = None,
        extra: dict[str, JsonValue] | None = None
    ) -> dict[str, Value]:
        """
        Create prediction inputs from an embeddings request.
        """
        match input:
            case list() as items:
                pass
            case _:
                items = [input]
        if not items:
            raise ValueError("input must contain at least one item")
        texts, images = [], []
        for raw in items:
            item = _EMBEDDING_INPUT.validate_python(raw, strict=True)
            match item:
                case ChatCompletionContentPartImage(image_url=image_url):
                    url = image_url.url
                case str() as url if url.startswith("data:image/"):
                    pass
                case ChatCompletionContentPartText(text=text):
                    texts.append(text)
                    continue
                case str() as text:
                    texts.append(text)
                    continue
            if self.images is None:
                raise ValueError("This predictor does not support image input")
            images.append(_decode_image(url))
        if texts and self.input is None:
            raise ValueError("This predictor does not support text input")
        if images and self.images is None:
            raise ValueError("This predictor does not support image input")
        inputs = {}
        # Bind empty lists too: required list parameters may intentionally use
        # emptiness to express an unused modality. Exclusivity is predictor policy.
        if self.input is not None:
            inputs[self.input.name] = texts
        if self.images is not None:
            inputs[self.images.name] = images
        if self.dimensions is not None and dimensions is not None:
            inputs[self.dimensions.name] = dimensions
        return self._bind_extra_inputs(inputs, extra)

    def adapt(
        self,
        prediction: Prediction,
        options: OpenAIEmbeddingsOptions | None = None
    ) -> EmbeddingCreateResponse:
        options = options or OpenAIEmbeddingsOptions()
        matrix = decode(result(prediction, self.output), Dtype.float32)
        if not isinstance(matrix, ndarray) or matrix.dtype != "float32" or matrix.ndim != 2:
            raise ValueError("Embeddings output must be a two-dimensional float32 matrix")
        usage = (
            EmbeddingCreateResponse.Usage.model_validate(decode(result(prediction, self.usage), Dtype.dict))
            if self.usage is not None
            else EmbeddingCreateResponse.Usage(prompt_tokens=0, total_tokens=0)
        )
        return EmbeddingCreateResponse(
            object="list",
            model=prediction.tag,
            data=[Embedding(
                object="embedding",
                index=index,
                # OpenAI base64 vectors contain raw little-endian float32 bytes,
                # rather than the NPZ representation used on the Muna wire.
                embedding=(
                    b64encode(vector.astype("<f4", copy=False).tobytes()).decode("ascii")
                    if options.encoding_format == "base64"
                    else vector.tolist()
                )
            ) for index, vector in enumerate(matrix)],
            usage=usage
        )

def _decode_image(url: str) -> Image.Image:
    """
    Materialize image pixels before the adapter hands inputs to prediction.
    """
    header, separator, payload = url.partition(",")
    if not separator or not header.startswith("data:image/") or not header.endswith(";base64"):
        raise ValueError("Image inputs must be base64 image data URLs; inline remote URLs before binding")
    try:
        encoded = b64decode(payload, validate=True)
        with Image.open(BytesIO(encoded)) as image:
            image.load()
            return image.copy()
    except (Base64Error, OSError, ValueError) as error:
        raise ValueError("Cannot decode embedding image") from error

_EMBEDDING_INPUT = TypeAdapter(EmbeddingInput)
#
#   Muna
#   Copyright © 2026 NatML Inc. All Rights Reserved.
#

from abc import ABC, abstractmethod
from pydantic import BaseModel, ConfigDict, Field, JsonValue
from typing import Generic, TypeVar

from ...types import Parameter, Value
from ._extra import bind_extra_inputs

Source = TypeVar("Source", contravariant=True)
Options = TypeVar("Options", contravariant=True)
Response = TypeVar("Response", covariant=True)

class Adapter(
    BaseModel,
    Generic[Source, Options, Response],
    ABC,
    **ConfigDict(frozen=True, extra="forbid")
):
    """
    Abstract response adapter with validated, frozen configuration.
    """
    kind: str
    additional_parameters: dict[str, Parameter] = Field(default_factory=dict)

    def _bind_extra_inputs(
        self,
        inputs: dict[str, Value],
        extra: dict[str, JsonValue] | None
    ) -> dict[str, Value]:
        return bind_extra_inputs(inputs, extra, self.additional_parameters)

    @abstractmethod
    def adapt(
        self,
        prediction: Source,
        /,
        options: Options | None = None
    ) -> Response:
        ...

#
#   Muna
#   Copyright © 2026 NatML Inc. All Rights Reserved.
#

from numpy import array, finfo, iinfo
from pydantic import ConfigDict, JsonValue, TypeAdapter, ValidationError

from ...types import Dtype, Parameter, Signature, Value
from ._utils import FLOATS, INTEGERS

def extra_parameters(
    signature: Signature,
    bindings: dict[str, Parameter | None],
    *,
    reserved: set[str]
) -> dict[str, Parameter] | None:
    """
    Find additional JSON inputs while preserving protocol binding rules.
    """
    names = [parameter.name for parameter in signature.inputs]
    if len(names) != len(set(names)):
        return None
    bound = {parameter.name for parameter in bindings.values() if parameter is not None}
    additional = {}
    for parameter in signature.inputs:
        if parameter.name in bound:
            continue
        # A recognized role with no binding is ambiguous or has an unsupported
        # type. Preserve optional-role omission; never expose it through extra.
        if (
            parameter.denotation in bindings or
            parameter.name in _RESERVED | reserved or
            parameter.dtype not in _JSON_DTYPES
        ):
            if not parameter.optional:
                return None
            continue
        additional[parameter.name] = parameter
    return additional

def bind_extra_inputs(
    inputs: dict[str, Value],
    extra: dict[str, JsonValue] | None,
    parameters: dict[str, Parameter]
) -> dict[str, Value]:
    """
    Bind declared predictor arguments; omission preserves predictor defaults.
    """
    try:
        extra = _EXTRA.validate_python(extra if extra is not None else {}, strict=True)
    except ValidationError as error:
        raise ValueError("`extra` must contain JSON values with string keys and finite numbers") from error
    inputs = dict(inputs)
    for name, value in extra.items():
        if name in inputs:
            raise ValueError(f"Extra argument `{name}` cannot override an adapted input")
        if name in _RESERVED or name not in parameters:
            raise ValueError(f"Unsupported predictor argument: {name}")
        inputs[name] = _convert(parameters[name], value)
    for name, parameter in parameters.items():
        if not parameter.optional and name not in inputs:
            raise ValueError(f"Missing required predictor argument: {name}")
    return inputs

def _convert(
    parameter: Parameter,
    value: JsonValue
) -> Value:
    name, dtype = parameter.name, parameter.dtype
    if value is None:
        if dtype == Dtype.null or parameter.optional:
            return None
        raise ValueError(f"Predictor argument `{name}` cannot be null")
    if dtype in INTEGERS:
        limits = iinfo(dtype)
        if type(value) is not int or not limits.min <= value <= limits.max:
            raise ValueError(f"Predictor argument `{name}` must be a {dtype} integer")
    elif dtype in _FLOATS:
        if type(value) not in (int, float) or abs(value) > float(finfo(dtype).max):
            raise ValueError(f"Predictor argument `{name}` must be a finite {dtype} number")
    elif not (
        (dtype == Dtype.bool and type(value) is bool) or
        (dtype == Dtype.string and type(value) is str) or
        (dtype == Dtype.list and type(value) is list) or
        (dtype == Dtype.dict and type(value) is dict)
    ):
        raise ValueError(f"Predictor argument `{name}` must have type {dtype}")
    if dtype in INTEGERS | _FLOATS:
        if parameter.min is not None and value < parameter.min:
            raise ValueError(f"Predictor argument `{name}` must be at least {parameter.min}")
        if parameter.max is not None and value > parameter.max:
            raise ValueError(f"Predictor argument `{name}` must be at most {parameter.max}")
    if parameter.enumeration is not None and not any(
        value == member.value and isinstance(value, bool) == isinstance(member.value, bool)
        for member in parameter.enumeration
    ):
        raise ValueError(f"Predictor argument `{name}` must match a declared enumeration value")
    # Native scalar storage must preserve the signature's width and signedness.
    return array(value, dtype=dtype) if dtype in INTEGERS | _FLOATS else value

# Protocol and execution controls never become predictor arguments via `extra`.
_RESERVED = {
    "model", "stream", "stream_format",
    "response_format", "devices",
    "device_ids", "acceleration"
}
# NumPy has no built-in bfloat16 dtype for scalar conversion.
_FLOATS = FLOATS - {Dtype.bfloat16}
_JSON_DTYPES = INTEGERS | _FLOATS | {Dtype.null, Dtype.bool, Dtype.string, Dtype.list, Dtype.dict}
_EXTRA = TypeAdapter(
    dict[str, JsonValue],
    config=ConfigDict(strict=True, allow_inf_nan=False)
)

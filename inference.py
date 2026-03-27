from typing import Any
from nodes import Node, int32_t, bool_t, Struct


class InferencePass:
    def infer(self, value: Any) -> Node:
        if isinstance(value, bool):  # must come before int — bool is a subclass of int
            return bool_t(value)
        if isinstance(value, int):
            return int32_t(value)
        if isinstance(value, dict):
            return Struct({k: self.infer(v) for k, v in value.items()})
        raise TypeError(f"Cannot infer type for {type(value).__name__}: {value!r}")

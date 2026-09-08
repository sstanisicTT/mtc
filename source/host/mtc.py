"""Host-side entry point: turn a Python config into a C++ header + runtime blob."""

from dataclasses import dataclass

from nodes import Struct, array, comptime, runtime, vector
from passes import DeclarationPass, InferencePass, LayoutPass, LifetimePass

__all__ = ["CompiledConfig", "generate", "comptime", "runtime", "array", "vector"]

_PREAMBLE = "#include <cstddef>\n#include <cstdint>\n"


@dataclass(frozen=True)
class CompiledConfig:
    header: str  # struct declarations; comptime values baked in as static constexpr
    blob: bytes  # runtime values, laid out exactly like the struct's data members


def generate(params: dict, name: str = "Params") -> CompiledConfig:
    root = InferencePass().run(params)
    if not isinstance(root.child, Struct):
        raise TypeError("generate() expects a dict (or Struct) at the top level")
    root.child.type = name

    LifetimePass().visit_root(root)
    LayoutPass().visit_root(root)

    decl = DeclarationPass()
    decl.visit_root(root)

    includes = _PREAMBLE
    if "mtc::" in decl.result:
        # mtc.h carries the array/vector templates the declarations use
        includes += '\n#include "mtc.h"\n'

    return CompiledConfig(header=includes + "\n" + decl.result, blob=root.runtime_value())

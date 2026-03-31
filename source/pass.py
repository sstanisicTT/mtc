

# Pass Order

# TODO SPEC : Infer Types Pass: Convert dict -> Struct, list -> Array, tuple -> Tuple
# Layout Pass : resolves align, size and offset
# Declaration Pass : declares all the structs, and fills type names.
# ? ComptimeGenerator : returns the string of the constexpr definition.
# ? RuntimeGenerator : returns the bytes of the runtime set.

import io
from typing import Any
from nodes import *


class Pass:

    def pre_root(self, node: "Root") -> None:
        pass

    def post_root(self, node: "Root") -> None:
        pass

    def pre_struct(self, node: "Struct") -> None:
        pass

    def post_struct(self, node: "Struct") -> None:
        pass

    # Traversal — drives pre/post hooks via accept()
    def visit_root(self, node: "RootNode") -> None:
        self.pre_root(node)
        node.child.accept(self)
        self.post_root(node)

    def visit_struct(self, node: "Struct") -> None:
        self.pre_struct(node)
        for field in node.fields.values():
            field.accept(self)
        self.post_struct(node)

    def visit_i32(self, node: int32_t) -> None:
        pass

    def visit_u32(self, node: uint32_t) -> None:
        pass

    def visit_i64(self, node: int64_t) -> None:
        pass

    def visit_bool(self, node: bool_t) -> None:
        pass

class InferencePass:

    def run(self, value: Any) -> RootNode:
        return RootNode(child=self.infer(value))

    def infer(self, value: Any) -> Node:
        if isinstance(value, bool):  # must come before int — bool is a subclass of int
            return bool_t(value)
        if isinstance(value, int):
            return int32_t(value)
        if isinstance(value, dict):
            return Struct({k: self.infer(v) for k, v in value.items()})
        raise TypeError(f"Cannot infer type for {type(value).__name__}: {value!r}")


class LayoutPass(Pass):

    def post_struct(self, node: "Struct") -> None:
        node.align = max(f.align for f in node.fields.values())

        cursor = 0
        for field in node.fields.values():
            # pad cursor up to this field's alignment
            cursor = (cursor + field.align - 1) // field.align * field.align
            field.offset = cursor
            cursor += field.size

        # pad total size up to struct alignment
        node.size = (cursor + node.align - 1) // node.align * node.align


class CodegenDeclarationPass(Pass):
    """Generates type declarations for dynamically generated types (e.g. structs).

    Walks the type tree and emits declarations in dependency order so that
    nested / inner types are declared before the types that reference them.
    Primitive types (int32_t, uint32_t, …) are built-in and need no declaration.
    """

    def __init__(self):
        self._declared: set[str] = set()
        self._buf = io.StringIO()

    @property
    def result(self) -> str:
        return self._buf.getvalue()

    def post_struct(self, node: "Struct") -> None:
        if node.name in self._declared:
            return
        self._buf.write(f"struct {node.name} {{\n")
        for field_name, field_type in node.fields.items():
            self._buf.write(f"\t{field_type.type} {field_name};\n")
        self._buf.write("};\n\n")
        self._declared.add(node.name)


class ConstexprDefinitionPass(Pass):
    """Generates a constexpr instance definition for the root node's child."""

    def __init__(self, instance_name: str = "comptime"):
        self.instance_name = instance_name
        self._buf = io.StringIO()
        self._depth = 0

    @property
    def result(self) -> str:
        return self._buf.getvalue()

    def pre_root(self, node: "RootNode") -> None:
        self._buf.write(f"constexpr auto {self.instance_name} =\n")

    def post_root(self, node: "RootNode") -> None:
        self._buf.write(";\n")

    def visit_struct(self, node: "Struct") -> None:
        self._buf.write("{\n")
        self._depth += 1
        items = list(node.fields.items())
        for i, (field_name, field_type) in enumerate(items):
            sep = "," if i < len(items) - 1 else ""
            self._buf.write("\t" * self._depth + f".{field_name} = ")
            field_type.accept(self)
            self._buf.write(f"{sep}\n")
        self._depth -= 1
        self._buf.write("\t" * self._depth + "}")

    def visit_i32(self, node: int32_t) -> None:
        self._buf.write(node.comptime_value())

    def visit_u32(self, node: uint32_t) -> None:
        self._buf.write(node.comptime_value())

    def visit_i64(self, node: int64_t) -> None:
        self._buf.write(node.comptime_value())

    def visit_bool(self, node: bool_t) -> None:
        self._buf.write(node.comptime_value())

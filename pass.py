

# Pass Order

# TODO SPEC : Infer Types Pass: Convert dict -> Struct, list -> Array, tuple -> Tuple
# Layout Pass : resolves align, size and offset
# Declaration Pass : declares all the structs, and fills type names.
# ? ComptimeGenerator : returns the string of the constexpr definition.
# ? RuntimeGenerator : returns the bytes of the runtime set.

from nodes import *


class Pass:

    def pre_i32(self, node: int32_t) -> None:
        pass

    def post_i32(self, node: int32_t) -> None:
        pass

    def pre_u32(self, node: uint32_t) -> None:
        pass

    def post_u32(self, node: uint32_t) -> None:
        pass

    def pre_i64(self, node: int64_t) -> None:
        pass

    def post_i64(self, node: int64_t) -> None:
        pass

    def pre_bool(self, node: bool_t) -> None:
        pass

    def post_bool(self, node: bool_t) -> None:
        pass

    def pre_struct(self, node: "Struct") -> None:
        pass

    def post_struct(self, node: "Struct") -> None:
        pass

    # Traversal — drives pre/post hooks via accept()
    def visit_i32(self, node: int32_t) -> None:
        self.pre_i32(node)
        self.post_i32(node)

    def visit_u32(self, node: uint32_t) -> None:
        self.pre_u32(node)
        self.post_u32(node)

    def visit_i64(self, node: int64_t) -> None:
        self.pre_i64(node)
        self.post_i64(node)

    def visit_bool(self, node: bool_t) -> None:
        self.pre_bool(node)
        self.post_bool(node)

    def visit_struct(self, node: "Struct") -> None:
        self.pre_struct(node)
        for field in node.fields.values():
            field.accept(self)
        self.post_struct(node)


class LayoutPass(Pass):

    def post_i32(self, node: int32_t) -> None:
        pass  # size/align already set at construction

    def post_u32(self, node: uint32_t) -> None:
        pass  # size/align already set at construction

    def post_i64(self, node: int64_t) -> None:
        pass  # size/align already set at construction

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


class CodegenDeclarationPass:
    """Generates type declarations for dynamically generated types (e.g. structs).

    Walks the type tree and emits declarations in dependency order so that
    nested / inner types are declared before the types that reference them.
    Primitive types (int32_t, uint32_t, …) are built-in and need no declaration.
    """

    def __init__(self):
        self.indent = "    "
        self._declared: set[str] = set()

    def visit_i32(self, node: int32_t) -> str:
        return ""

    def visit_u32(self, node: uint32_t) -> str:
        return ""

    def visit_i64(self, node: int64_t) -> str:
        return ""

    def visit_bool(self, node: bool_t) -> str:
        return ""

    def visit_struct(self, node: "Struct") -> str:
        if node.name in self._declared:
            return ""

        result = ""

        # Declare nested struct types first (depth-first).
        for field_type in node.fields.values():
            result += field_type.accept(self)

        # Now declare this struct itself.
        lines = [f"struct {node.name} {{"]
        for field_name, field_type in node.fields.items():
            lines.append(f"{self.indent}{field_type.type} {field_name};")
        lines.append("};\n")

        result += "\n".join(lines)
        self._declared.add(node.name)
        return result


class CodegenDefinitionPass:
    pass


class CodegenVisitor:
    """Generates C code from type definitions"""

    def __init__(self, instance_name: str = "comptime"):
        self.instance_name = instance_name
        self.indent = "    "

    def visit_i32(self, node: int32_t) -> str:
        return node.comptime_value()

    def visit_u32(self, node: uint32_t) -> str:
        return node.comptime_value()

    def visit_i64(self, node: int64_t) -> str:
        return node.comptime_value()

    def visit_bool(self, node: bool_t) -> str:
        return node.comptime_value()

    def visit_struct(self, node: "Struct") -> str:
        declaration = self._generate_declaration(node)
        definition = self._generate_definition(node)
        return f"{declaration}\n\n{definition}"

    def _generate_declaration(self, node: "Struct") -> str:
        """Generate struct type declaration"""
        lines = [f"struct {node.name} {{"]

        for field_name, field_type in node.fields.items():
            lines.append(f"{self.indent}{field_type.type} {field_name};")

        lines.append("};")
        return "\n".join(lines)

    def _field_value(self, node: Node) -> str:
        if isinstance(node, Struct):
            return self._inline_initializer(node)
        return node.accept(self)

    def _inline_initializer(self, node: "Struct") -> str:
        parts = [f".{name} = {self._field_value(field)}" for name, field in node.fields.items()]
        return "{" + ", ".join(parts) + "}"

    def _generate_definition(self, node: "Struct") -> str:
        """Generate constexpr instance definition"""
        lines = [f"constexpr {node.name} {self.instance_name} = {{"]

        field_initializers = []
        for field_name, field_type in node.fields.items():
            value = self._field_value(field_type)
            field_initializers.append(f"{self.indent}.{field_name} = {value}")

        lines.append(",\n".join(field_initializers))
        lines.append("};")
        return "\n".join(lines)


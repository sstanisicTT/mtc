# Pass Order
#
# InferencePass  : Python values -> typed nodes; unwraps comptime()/runtime()
#                  markers into explicit lifetime stamps; sequences must state
#                  their size intent — array([...]) fixed, vector([...])
#                  runtime — bare list/tuple literals are rejected; sequence
#                  element types are unified (mixed types are an error; a
#                  fixed heterogeneous bag is a struct, spelled as a dict).
# LifetimePass   : resolves INFER lifetimes; comptime propagates down through
#                  structs and tuples, sequences force their elements runtime,
#                  everything else defaults to runtime; a struct is comptime
#                  iff all of its fields are.
# LayoutPass     : resolves align, size and offset over runtime fields only,
#                  then places every vector payload on the heap after
#                  the root struct and back-patches the self-relative offsets.
# DeclarationPass: declares structs in dependency order; comptime fields as
#                  static constexpr members, runtime fields as data members,
#                  plus static_asserts pinning the layout.

import io
from typing import Any

from nodes import *


class Pass:

    def pre_root(self, node: "RootNode") -> None:
        pass

    def post_root(self, node: "RootNode") -> None:
        pass

    def pre_struct(self, node: "Struct") -> None:
        pass

    def post_struct(self, node: "Struct") -> None:
        pass

    def pre_array(self, node: "ArrayNode") -> None:
        pass

    def post_array(self, node: "ArrayNode") -> None:
        pass

    def pre_vector(self, node: "VectorNode") -> None:
        pass

    def post_vector(self, node: "VectorNode") -> None:
        pass

    def visit_primitive(self, node: Node) -> None:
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

    def visit_array(self, node: "ArrayNode") -> None:
        self.pre_array(node)
        for element in node.elements:
            element.accept(self)
        self.post_array(node)

    def visit_vector(self, node: "VectorNode") -> None:
        self.pre_vector(node)
        for element in node.elements:
            element.accept(self)
        self.post_vector(node)

    def visit_i32(self, node: int32_t) -> None:
        self.visit_primitive(node)

    def visit_u32(self, node: uint32_t) -> None:
        self.visit_primitive(node)

    def visit_i64(self, node: int64_t) -> None:
        self.visit_primitive(node)

    def visit_bool(self, node: bool_t) -> None:
        self.visit_primitive(node)


class InferencePass:

    def run(self, value: Any) -> RootNode:
        return RootNode(child=self.infer(value))

    def infer(self, value: Any) -> Node:
        if isinstance(value, comptime):
            return self._stamp(self.infer(value.value), Lifetime.COMPTIME)

        if isinstance(value, runtime):
            return self._stamp(self.infer(value.value), Lifetime.RUNTIME)

        if isinstance(value, bool):
            # infer bool -> bool_t before infering int because bool is subclass on int in Python
            return bool_t(value)

        if isinstance(value, int):
            # infer int -> int32_t
            return int32_t(value)

        if isinstance(value, dict):
            # infer dict -> Struct, and recurse on values
            return Struct({k: self.infer(v) for k, v in value.items()})

        if isinstance(value, array):
            return self._sequence(value.values, ArrayNode)

        if isinstance(value, vector):
            return self._sequence(value.values, VectorNode)

        if isinstance(value, (list, tuple)):
            raise TypeError("InferencePass: implicit sequences are ambiguous — wrap in "
                            "array([...]) (size known at compile time) or vector([...]) (runtime size)")

        if isinstance(value, Node):
            # no infer, explicitly typed.
            return value

        raise TypeError(f"InferencePass: Cannot infer type for {type(value).__name__}: {value!r}")

    @staticmethod
    def _stamp(node: Node, lifetime: Lifetime) -> Node:
        node.lifetime = lifetime
        return node

    def _sequence(self, values: Any, node_class: type) -> Node:
        if not values:
            raise TypeError("InferencePass: cannot infer an element type for an empty sequence")

        elements = [self.infer(v) for v in values]
        for element in elements:
            if isinstance(element, (VectorNode, ArrayNode)):
                raise TypeError("InferencePass: nested sequences are not supported")

        first = elements[0]
        if isinstance(first, Struct):
            # elements share one C++ type: unify shapes and type names
            for other in elements[1:]:
                self._retype(first, other)
        elif not all(e.type == first.type for e in elements):
            raise TypeError("InferencePass: sequence elements must share one type "
                            "(a fixed heterogeneous bag is a struct — use a dict)")

        return node_class(elements)

    def _retype(self, proto: Node, other: Node) -> None:
        """Structurally unify `other` with `proto`, sharing struct type names."""
        if isinstance(proto, Struct) and isinstance(other, Struct):
            if list(proto.fields) != list(other.fields):
                raise TypeError("InferencePass: sequence elements have mismatched fields")
            for proto_field, other_field in zip(proto.fields.values(), other.fields.values()):
                self._retype(proto_field, other_field)
            other.type = proto.type
        elif isinstance(proto, ArrayNode) and isinstance(other, ArrayNode):
            if proto.count != other.count:
                raise TypeError("InferencePass: sequence elements have mismatched array sizes")
            for proto_element, other_element in zip(proto.elements, other.elements):
                self._retype(proto_element, other_element)
        elif type(proto) is not type(other) or proto.type != other.type:
            raise TypeError("InferencePass: sequence elements have mismatched types")


class LifetimePass(Pass):
    """Resolves Lifetime.INFER on every node and enforces propagation.

    Rules:
    - nothing is comptime unless a comptime() marker says so, directly or
      through an ancestor; unmarked values default to runtime
    - comptime on a struct or tuple forces everything beneath it comptime;
      an explicit runtime marker inside is an error
    - sequences force their elements runtime (elements share one C++ type,
      so per-element statics cannot exist); a comptime marker inside is an
      error, and a comptime list is an error ("a comptime sequence is a tuple")
    - a struct is comptime iff all of its fields resolved comptime, so a
      struct with no runtime fields is hoisted out of the runtime layout
    """

    def __init__(self):
        self._scope: list[Lifetime] = [Lifetime.INFER]

    # -- structs: comptime propagates down, lifetime derived from fields --

    def pre_struct(self, node: "Struct") -> None:
        inherited = self._scope[-1]
        if inherited is Lifetime.COMPTIME and node.lifetime is Lifetime.RUNTIME:
            raise ValueError(f"struct '{node.name}' is marked runtime inside a comptime struct")
        if inherited is Lifetime.RUNTIME and node.lifetime is Lifetime.COMPTIME:
            raise ValueError(f"struct '{node.name}' is marked comptime inside a runtime sequence")
        if inherited is Lifetime.INFER and node.lifetime is Lifetime.COMPTIME:
            inherited = Lifetime.COMPTIME
        self._scope.append(inherited)

    def post_struct(self, node: "Struct") -> None:
        scope = self._scope.pop()
        if scope is Lifetime.RUNTIME:
            # inside a runtime sequence: elements share one data type
            if not node.fields:
                raise ValueError(f"struct '{node.name}' in a runtime sequence has no fields")
            node.lifetime = Lifetime.RUNTIME
        elif all(f.lifetime is Lifetime.COMPTIME for f in node.fields.values()):
            if node.lifetime is Lifetime.RUNTIME:
                raise ValueError(f"struct '{node.name}' is marked runtime but has no runtime fields")
            node.lifetime = Lifetime.COMPTIME
        else:
            node.lifetime = Lifetime.RUNTIME

    # -- arrays: resolve immediately, elements follow the array's plane --

    def pre_array(self, node: "ArrayNode") -> None:
        inherited = self._scope[-1]
        if inherited is Lifetime.RUNTIME and node.lifetime is Lifetime.COMPTIME:
            raise ValueError("an array is marked comptime inside a runtime sequence")
        forced = inherited is Lifetime.COMPTIME or node.lifetime is Lifetime.COMPTIME
        self._scope.append(Lifetime.COMPTIME if forced else Lifetime.RUNTIME)

    def post_array(self, node: "ArrayNode") -> None:
        node.lifetime = self._scope.pop()
        if node.lifetime is Lifetime.COMPTIME and isinstance(node.elements[0], Struct):
            raise ValueError("a comptime array of structs is not supported: "
                             "comptime struct values live in the type, so elements cannot share one")

    # -- vectors: always runtime, elements forced runtime --

    def pre_vector(self, node: "VectorNode") -> None:
        if self._scope[-1] is Lifetime.COMPTIME or node.lifetime is Lifetime.COMPTIME:
            raise ValueError("a vector is runtime-sized and cannot be comptime; "
                             "use array([...]) for a fixed-size comptime sequence")
        self._scope.append(Lifetime.RUNTIME)

    def post_vector(self, node: "VectorNode") -> None:
        self._scope.pop()
        node.lifetime = Lifetime.RUNTIME

    # -- leaves --

    def visit_primitive(self, node: Node) -> None:
        inherited = self._scope[-1]
        if inherited is Lifetime.COMPTIME:
            if node.lifetime is Lifetime.RUNTIME:
                raise ValueError(f"'{node.type}' field is marked runtime inside a comptime struct")
            node.lifetime = Lifetime.COMPTIME
        elif inherited is Lifetime.RUNTIME:
            if node.lifetime is Lifetime.COMPTIME:
                raise ValueError(f"'{node.type}' element is marked comptime inside a runtime sequence")
            node.lifetime = Lifetime.RUNTIME
        elif node.lifetime is Lifetime.INFER:
            node.lifetime = Lifetime.RUNTIME


def _align_up(cursor: int, align: int) -> int:
    return (cursor + align - 1) // align * align


class LayoutPass(Pass):
    """Resolves alignment, offsets and sizes over runtime fields only, then
    places vector payloads.

    Comptime fields live in the struct's type, not in its storage, so they
    take no bytes and get no offset — exactly how the C++ compiler treats
    static constexpr members. Requires LifetimePass to have run.

    Vector headers are laid out as plain 8-byte fields; post_root then
    walks the fixed layout with absolute positions, appends each list's
    payload to a heap after the root struct (in traversal order, aligned to
    the element type) and back-patches the self-relative header offsets.
    """

    def post_struct(self, node: "Struct") -> None:
        if node.lifetime is Lifetime.INFER:
            raise RuntimeError("LifetimePass must run before LayoutPass")
        if node.lifetime is Lifetime.COMPTIME:
            return

        runtime_fields = [f for f in node.fields.values() if f.lifetime is Lifetime.RUNTIME]
        node.align = max(f.align for f in runtime_fields)

        cursor = 0
        for field in runtime_fields:
            # pad cursor up to this field's alignment
            cursor = _align_up(cursor, field.align)
            field.offset = cursor
            cursor += field.size

        # pad total size up to struct alignment
        node.size = _align_up(cursor, node.align)

    def post_array(self, node: "ArrayNode") -> None:
        if node.lifetime is Lifetime.INFER:
            raise RuntimeError("LifetimePass must run before LayoutPass")
        if node.lifetime is Lifetime.COMPTIME:
            return
        element = node.elements[0]
        node.align = element.align
        node.size = node.count * element.size

    def post_root(self, node: "RootNode") -> None:
        child = node.child
        if child.lifetime is Lifetime.COMPTIME:
            node.size = 0
            node.heap = []
            return

        vectors: list[tuple[VectorNode, int]] = []

        def collect(n: Node, base: int) -> None:
            if isinstance(n, Struct):
                for field in n.fields.values():
                    if field.lifetime is Lifetime.RUNTIME:
                        collect(field, base + field.offset)
            elif isinstance(n, VectorNode):
                vectors.append((n, base))

        collect(child, 0)

        cursor = child.size
        node.heap = []
        for vec, header_abs in vectors:
            element = vec.elements[0]
            cursor = _align_up(cursor, element.align)
            vec.payload_abs = cursor
            vec.self_offset = cursor - header_abs
            cursor += vec.count * element.size
            node.heap.append(vec)
        node.size = cursor


class CodeEmitter():
    def __init__(self, buffer: io.StringIO):
        self._buffer = buffer
        self._indent_buffer = ""
        self._indent_depth = 0

    def write(self, s: str) -> None:
        self._buffer.write(self._indent_buffer)
        self._buffer.write(s)
        self._indent_buffer = ""

    def scope_open(self) -> None:
        self._indent_depth += 1
        self._indent_buffer = "\t" * self._indent_depth

    def scope_close(self) -> None:
        self._indent_depth -= 1
        self._indent_buffer = "\t" * self._indent_depth

    def newline(self) -> None:
        self._buffer.write("\n")
        self._indent_buffer = "\t" * self._indent_depth


class DeclarationPass(Pass):
    """Generates struct declarations in dependency order.

    Walks the type tree and emits declarations post-order so that nested /
    inner types are declared before the types that reference them. Sequence
    element structs share one type name (unified at inference), so they are
    declared exactly once.

    Comptime fields become `static constexpr` members — their values are
    baked into the type itself, so no separate constexpr instance is needed.
    A comptime struct-typed field becomes a static constexpr instance of a
    data-less type (`static constexpr inner_t cfg = {};`), which keeps the
    `parent.cfg.member` access path working through a plain reference.

    Runtime fields become data members. After each runtime struct,
    static_asserts pin the compiler's layout to the one LayoutPass computed,
    so the host-side blob and the device-side struct can never disagree
    silently.
    """

    def __init__(self):
        self._declared: set[str] = set()
        self._buf = io.StringIO()
        self.emitter = CodeEmitter(self._buf)

    @property
    def result(self) -> str:
        return self._buf.getvalue()

    def post_struct(self, node: "Struct") -> None:
        if node.name in self._declared:
            return

        e = self.emitter

        e.write(f"struct {node.name}")
        e.newline()

        e.write("{")
        e.newline()

        e.scope_open()

        for field_name, field in node.fields.items():
            if field.lifetime is Lifetime.COMPTIME:
                e.write(f"static constexpr {field.type} {field_name} = {field.comptime_value()};")
            else:
                e.write(f"{field.type} {field_name};")
            e.newline()

        e.scope_close()

        e.write("};")
        e.newline()

        if node.lifetime is Lifetime.RUNTIME:
            e.write(f"static_assert(sizeof({node.name}) == {node.size});")
            e.newline()
            for field_name, field in node.fields.items():
                if field.lifetime is Lifetime.RUNTIME:
                    e.write(f"static_assert(offsetof({node.name}, {field_name}) == {field.offset});")
                    e.newline()
                    if isinstance(field, ArrayNode):
                        # pins mtc::array's layout: no padding, data at offset 0
                        e.write(f"static_assert(sizeof({field.type}) == {field.size});")
                        e.newline()

        e.newline()

        self._declared.add(node.name)

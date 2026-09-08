from enum import Enum, auto
from typing import Any


class Lifetime(Enum):
    """When a value is bound: at C++ compile time or at runtime.

    INFER means the user didn't say. LifetimePass resolves it: runtime by
    default, comptime only when an enclosing comptime() marker forces it.
    """

    INFER = auto()
    COMPTIME = auto()
    RUNTIME = auto()


class comptime:
    """Config marker: this value is compile-time.

    On a dict it propagates: every field beneath it becomes comptime.
    On a tuple it turns the fixed array into static constexpr storage.
    """

    def __init__(self, value: Any):
        if isinstance(value, (comptime, runtime)):
            raise TypeError("nested lifetime markers are ambiguous")
        self.value = value


class runtime:
    """Config marker: this value is runtime. This is the default; the marker
    exists to be explicit and to make contradictions (runtime inside a
    comptime struct) loud."""

    def __init__(self, value: Any):
        if isinstance(value, (comptime, runtime)):
            raise TypeError("nested lifetime markers are ambiguous")
        self.value = value


class array:
    """Config wrapper: a fixed-size homogeneous sequence — the size is known
    at compile time and lives in the type (mtc::array<T, N>). Values are
    runtime by default; wrap with comptime() for static constexpr storage.
    Mixed element types are an error — a fixed heterogeneous bag is a struct,
    spelled as a dict. Bare Python list/tuple literals are rejected so that
    size intent is always explicit."""

    def __init__(self, values: Any):
        self.values = list(values)


class vector:
    """Config wrapper: a runtime-sized sequence — the size travels in the
    blob, so the same binary can be re-packed with a different length.
    Always runtime."""

    def __init__(self, values: Any):
        self.values = list(values)


class Node:
    def __init__(self, type: str | None, size: int | None, align: int | None, offset: int | None = None):
        self.type = type
        self.size = size
        self.align = align
        self.offset = offset
        self.lifetime = Lifetime.INFER

    def accept(self, visitor) -> None:
        raise NotImplementedError("Subclasses must implement accept()")

    def comptime_value(self) -> str:
        raise NotImplementedError("Subclasses must implement comptime_value()")

    def runtime_value(self) -> bytes:
        raise NotImplementedError("Subclasses must implement runtime_value()")


class IntegerNode(Node):
    @staticmethod
    def assert_value_fits(value: int, nbytes: int, signed: bool, ctype: str) -> None:
        try:
            value.to_bytes(nbytes, byteorder='little', signed=signed)
        except OverflowError:
            raise OverflowError(f"{value} does not fit in {ctype}") from None

    def __init__(self, typeof: str, value: int, sizeof: int, alignof: int, signed: bool):
        IntegerNode.assert_value_fits(value, sizeof, signed=signed, ctype=typeof)
        super().__init__(type=typeof, size=sizeof, align=alignof)
        self._value = value
        self._signed = signed

    def comptime_value(self) -> str:
        return f"({self.type}){self._value}"

    def runtime_value(self) -> bytes:
        return self._value.to_bytes(self.size, byteorder='little', signed=self._signed)


class int32_t(IntegerNode):
    def __init__(self, value: int):
        super().__init__("std::int32_t", value, sizeof=4, alignof=4, signed=True)

    def accept(self, visitor):
        return visitor.visit_i32(self)


class uint32_t(IntegerNode):
    def __init__(self, value: int):
        super().__init__("std::uint32_t", value, sizeof=4, alignof=4, signed=False)

    def accept(self, visitor):
        return visitor.visit_u32(self)


class int64_t(IntegerNode):
    def __init__(self, value: int):
        super().__init__("std::int64_t", value, sizeof=8, alignof=8, signed=True)

    def accept(self, visitor):
        return visitor.visit_i64(self)


class bool_t(IntegerNode):
    def __init__(self, value: bool):
        super().__init__("bool", value, sizeof=1, alignof=1, signed=False)

    def accept(self, visitor):
        return visitor.visit_bool(self)

    def comptime_value(self) -> str:
        return "true" if self._value else "false"


class RootNode(Node):
    """Starting point for the passes; wraps a single child Node.

    After LayoutPass, `size` is the total blob size (fixed part + list heap)
    and `heap` holds every VectorNode in payload order.
    """

    def __init__(self, child: "Node"):
        super().__init__(type=None, size=None, align=None)
        self.child = child
        self.heap: list["VectorNode"] = []

    def accept(self, visitor):
        return visitor.visit_root(self)

    def comptime_value(self) -> str:
        return self.child.comptime_value()

    def runtime_value(self) -> bytes:
        if self.child.lifetime is Lifetime.COMPTIME:
            return b""
        if self.size is None:
            raise RuntimeError("LayoutPass must run before runtime_value()")
        blob = bytearray(self.size)  # padding stays zeroed
        fixed = self.child.runtime_value()
        blob[0:len(fixed)] = fixed
        for lst in self.heap:
            cursor = lst.payload_abs
            for element in lst.elements:
                raw = element.runtime_value()
                blob[cursor:cursor + len(raw)] = raw
                cursor += element.size
        return bytes(blob)


class Struct(Node):
    """Represents a C++ struct with named fields.

    A struct's lifetime is derived by LifetimePass: it is comptime iff all
    of its fields are comptime. A comptime struct carries its entire state
    in `static constexpr` members of its own type, so it has no data
    members, no layout, and no runtime bytes.
    """

    _counter = 0

    def __init__(self, fields: dict[str, Any], name: str | None = None):
        Struct._counter += 1
        struct_name = name if name is not None else f"struct_{Struct._counter}"
        super().__init__(type=struct_name, size=None, align=None)
        self.fields = fields

    @property
    def name(self) -> str:
        return self.type

    def accept(self, visitor):
        return visitor.visit_struct(self)

    def comptime_value(self) -> str:
        # A comptime struct's state lives entirely in its type (static
        # constexpr members); the member instance is an empty tag object
        # that exists only to give `parent.field.member` an access path.
        return "{}"

    def runtime_value(self) -> bytes:
        if self.lifetime is Lifetime.COMPTIME:
            return b""
        if self.size is None:
            raise RuntimeError("LayoutPass must run before runtime_value()")
        buffer = bytearray(self.size)  # padding stays zeroed
        for field in self.fields.values():
            if field.lifetime is not Lifetime.RUNTIME:
                continue
            raw = field.runtime_value()
            buffer[field.offset:field.offset + len(raw)] = raw
        return bytes(buffer)


class ArrayNode(Node):
    """A fixed-size homogeneous sequence (from array([...])) — the size is
    part of the type, the plane of the values is not.

    runtime  -> inline data member `mtc::array<T, N> name;` (values in the blob)
    comptime -> `static constexpr mtc::array<T, N> name = {{...}};`

    mtc::array's layout is T[N] by construction, and a generated
    static_assert on its sizeof pins it per field.
    """

    def __init__(self, elements: list[Node]):
        element_type = elements[0].type
        super().__init__(type=f"mtc::array<{element_type}, {len(elements)}>",
                         size=None, align=None)
        self.elements = elements

    @property
    def count(self) -> int:
        return len(self.elements)

    def accept(self, visitor):
        return visitor.visit_array(self)

    def comptime_value(self) -> str:
        # double braces: mtc::array aggregate-initializes through its inner
        # array, and the explicit form keeps -Wmissing-braces quiet
        return "{{" + ", ".join(e.comptime_value() for e in self.elements) + "}}"

    def runtime_value(self) -> bytes:
        return b"".join(e.runtime_value() for e in self.elements)


class VectorNode(Node):
    """A runtime-sized sequence (from vector([...])): a {count, offset}
    header in the fixed layout (mtc::vector<T>), with the elements appended
    to a heap after the root struct. The offset is self-relative, so the
    blob is position-independent."""

    HEADER_SIZE = 8
    HEADER_ALIGN = 4

    def __init__(self, elements: list[Node]):
        element_type = elements[0].type
        super().__init__(type=f"mtc::vector<{element_type}>",
                         size=VectorNode.HEADER_SIZE, align=VectorNode.HEADER_ALIGN)
        self.elements = elements
        self.self_offset: int | None = None  # header -> payload, set at layout
        self.payload_abs: int | None = None  # payload position in the blob

    @property
    def count(self) -> int:
        return len(self.elements)

    def accept(self, visitor):
        return visitor.visit_vector(self)

    def comptime_value(self) -> str:
        raise NotImplementedError("a vector is never comptime")

    def runtime_value(self) -> bytes:
        if self.self_offset is None:
            raise RuntimeError("LayoutPass must run before runtime_value()")
        return (self.count.to_bytes(4, byteorder='little')
                + self.self_offset.to_bytes(4, byteorder='little'))

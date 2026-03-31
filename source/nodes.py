from typing import Any


class Node:
    def __init__(self, type: str | None, size: int | None, align: int | None, offset: int | None = None):
        self.type = type
        self.size = size
        self.align = align
        self.offset = offset

    def accept(self, visitor) -> None:
        raise NotImplementedError("Subclasses must implement accept()")

    def comptime_value(self) -> None | str:
        raise NotImplementedError("Subclasses must implement comptime_value()")

    def runtime_value(self) -> None | bytes:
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

    def accept(self, visitor) -> str:
        return visitor.visit_i32(self)


class uint32_t(IntegerNode):
    def __init__(self, value: int):
        super().__init__("std::uint32_t", value, sizeof=4, alignof=4, signed=False)

    def accept(self, visitor) -> str:
        return visitor.visit_u32(self)


class int64_t(IntegerNode):
    def __init__(self, value: int):
        super().__init__("std::int64_t", value, sizeof=8, alignof=8, signed=True)

    def accept(self, visitor) -> str:
        return visitor.visit_i64(self)


class bool_t(IntegerNode):
    def __init__(self, value: bool):
        super().__init__("bool", value, sizeof=1, alignof=1, signed=False)

    def accept(self, visitor) -> str:
        return visitor.visit_bool(self)

    def comptime_value(self) -> str:
        return "true" if self._value else "false"


class RootNode(Node):
    """Starting point for the inference pass; wraps a single child Node."""

    def __init__(self, child: "Node"):
        super().__init__(type=None, size=None, align=None)
        self.child = child

    def accept(self, visitor):
        return visitor.visit_root(self)

    def comptime_value(self) -> None:
        return self.child.comptime_value()

    def runtime_value(self) -> None:
        return self.child.runtime_value()


class Struct(Node):
    """Represents a C struct with named fields"""

    _counter = 0

    def __init__(self, fields: dict[str, Any], name: str | None = None):
        Struct._counter += 1
        struct_name = name if name is not None else f"struct_{Struct._counter}"
        super().__init__(type=struct_name, size=None, align=None)
        self.fields = fields
        self.name = struct_name

    def accept(self, visitor) -> str:
        return visitor.visit_struct(self)

    def comptime_value(self) -> str:
        raise NotImplementedError("Use CodegenVisitor to generate struct definitions")

    def runtime_value(self) -> bytes:
        raise NotImplementedError("LayoutPass must run before runtime_value")

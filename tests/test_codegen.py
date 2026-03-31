import importlib
import pytest

from nodes import int32_t, uint32_t, int64_t, bool_t, Struct, RootNode

pass_mod = importlib.import_module("pass")
LayoutPass = pass_mod.LayoutPass
InferencePass = pass_mod.InferencePass
CodegenDeclarationPass = pass_mod.CodegenDeclarationPass
ConstexprDefinitionPass = pass_mod.ConstexprDefinitionPass


def compile_struct(struct: Struct) -> str:
    root = RootNode(struct)
    LayoutPass().visit_root(root)
    decl = CodegenDeclarationPass()
    decl.visit_root(root)
    constexpr = ConstexprDefinitionPass()
    constexpr.visit_root(root)
    return decl.result + constexpr.result


# --- Primitive comptime values ---

def test_int32_comptime_value():
    assert int32_t(0).comptime_value() == "(std::int32_t)0"
    assert int32_t(-1).comptime_value() == "(std::int32_t)-1"


def test_uint32_comptime_value():
    assert uint32_t(1).comptime_value() == "(std::uint32_t)1"


def test_int64_comptime_value():
    assert int64_t(2**32).comptime_value() == "(std::int64_t)4294967296"


def test_bool_comptime_value():
    assert bool_t(True).comptime_value() == "true"
    assert bool_t(False).comptime_value() == "false"


# --- Bounds checking ---

def test_int32_overflow():
    with pytest.raises(OverflowError):
        int32_t(2**31)


def test_int32_underflow():
    with pytest.raises(OverflowError):
        int32_t(-(2**31) - 1)


def test_uint32_negative():
    with pytest.raises(OverflowError):
        uint32_t(-1)


def test_int64_overflow():
    with pytest.raises(OverflowError):
        int64_t(2**63)


# --- Runtime values ---

def test_int32_runtime_value():
    assert int32_t(-1).runtime_value() == b"\xff\xff\xff\xff"


def test_uint32_runtime_value():
    assert uint32_t(0xDEADBEEF).runtime_value() == b"\xef\xbe\xad\xde"


def test_int64_runtime_value():
    assert int64_t(-1).runtime_value() == b"\xff" * 8


# --- Layout pass ---

def test_layout_flat_struct():
    struct = Struct({"a": uint32_t(1), "b": uint32_t(2)})
    LayoutPass().visit_struct(struct)
    assert struct.size == 8
    assert struct.align == 4
    fields = list(struct.fields.values())
    assert fields[0].offset == 0
    assert fields[1].offset == 4


def test_layout_alignment_padding():
    # u32(4) then i64(8) — i64 must be padded to offset 8
    struct = Struct({"a": uint32_t(1), "b": int64_t(2)})
    LayoutPass().visit_struct(struct)
    assert struct.fields["a"].offset == 0
    assert struct.fields["b"].offset == 8
    assert struct.size == 16
    assert struct.align == 8


# --- Codegen ---

def test_codegen_flat_struct():
    struct = Struct({"a": uint32_t(1), "b": uint32_t(2), "c": uint32_t(3)})
    output = compile_struct(struct)
    assert "struct struct_1 {" in output
    assert "std::uint32_t a;" in output
    assert "std::uint32_t b;" in output
    assert "std::uint32_t c;" in output
    assert ".a = (std::uint32_t)1" in output
    assert ".b = (std::uint32_t)2" in output
    assert ".c = (std::uint32_t)3" in output


def test_codegen_bool_field():
    struct = Struct({"flag": bool_t(True)})
    output = compile_struct(struct)
    assert "bool flag;" in output
    assert ".flag = true" in output


# --- Inference pass ---

def test_infer_int():
    node = InferencePass().infer(42)
    assert isinstance(node, int32_t)
    assert node.comptime_value() == "(std::int32_t)42"


def test_infer_bool():
    node = InferencePass().infer(True)
    assert isinstance(node, bool_t)
    assert node.comptime_value() == "true"


def test_infer_bool_before_int():
    # bool is a subclass of int — must not be inferred as int32_t
    assert isinstance(InferencePass().infer(True), bool_t)
    assert isinstance(InferencePass().infer(False), bool_t)


def test_infer_dict():
    node = InferencePass().infer({"x": 1, "y": 2})
    assert isinstance(node, Struct)
    assert isinstance(node.fields["x"], int32_t)
    assert isinstance(node.fields["y"], int32_t)


def test_infer_unknown_type():
    with pytest.raises(TypeError):
        InferencePass().infer(3.14)


def test_infer_nested_codegen():
    struct = InferencePass().infer({
        "enabled": True,
        "count": 42,
        "inner": {"x": 1, "y": 2},
    })
    output = compile_struct(struct)
    assert "bool enabled;" in output
    assert "std::int32_t count;" in output
    assert ".enabled = true" in output
    assert ".count = (std::int32_t)42" in output
    assert ".inner = " in output
    assert ".x = (std::int32_t)1" in output
    assert ".y = (std::int32_t)2" in output

    print(output)

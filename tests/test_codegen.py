import pytest

from nodes import Lifetime, Struct, array, bool_t, comptime, int32_t, int64_t, runtime, uint32_t, vector
from passes import InferencePass, LayoutPass, LifetimePass
from mtc import generate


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


# --- Inference pass ---

def test_infer_int():
    node = InferencePass().infer(42)
    assert isinstance(node, int32_t)
    assert node.comptime_value() == "(std::int32_t)42"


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


def test_infer_comptime_marker():
    node = InferencePass().infer(comptime(3))
    assert isinstance(node, int32_t)
    assert node.lifetime is Lifetime.COMPTIME


def test_infer_marker_around_typed_node():
    node = InferencePass().infer(comptime(uint32_t(7)))
    assert isinstance(node, uint32_t)
    assert node.lifetime is Lifetime.COMPTIME


def test_infer_unmarked_is_infer():
    assert InferencePass().infer(3).lifetime is Lifetime.INFER


def test_nested_markers_raise():
    with pytest.raises(TypeError):
        comptime(runtime(3))


# --- Lifetime pass ---

def resolve(config) -> Struct:
    node = InferencePass().infer(config)
    LifetimePass().visit_struct(node)
    return node


def test_lifetime_default_is_runtime():
    struct = resolve({"y": 5})
    assert struct.fields["y"].lifetime is Lifetime.RUNTIME
    assert struct.lifetime is Lifetime.RUNTIME


def test_lifetime_comptime_leaf():
    struct = resolve({"x": comptime(3), "y": 5})
    assert struct.fields["x"].lifetime is Lifetime.COMPTIME
    assert struct.fields["y"].lifetime is Lifetime.RUNTIME
    assert struct.lifetime is Lifetime.RUNTIME


def test_lifetime_comptime_dict_propagates():
    struct = resolve({"cfg": comptime({"a": 1, "b": {"c": 2}})})
    cfg = struct.fields["cfg"]
    assert cfg.lifetime is Lifetime.COMPTIME
    assert cfg.fields["a"].lifetime is Lifetime.COMPTIME
    assert cfg.fields["b"].lifetime is Lifetime.COMPTIME
    assert cfg.fields["b"].fields["c"].lifetime is Lifetime.COMPTIME


def test_lifetime_all_comptime_fields_hoist_struct():
    # unmarked struct whose fields all resolve comptime has no runtime
    # bytes, so it is hoisted to comptime itself
    struct = resolve({"cfg": {"a": comptime(1)}, "y": 5})
    assert struct.fields["cfg"].lifetime is Lifetime.COMPTIME


def test_lifetime_runtime_inside_comptime_raises():
    with pytest.raises(ValueError):
        resolve({"cfg": comptime({"a": runtime(1)})})


def test_lifetime_runtime_struct_without_runtime_fields_raises():
    with pytest.raises(ValueError):
        resolve({"cfg": runtime({"a": comptime(1)})})


# --- Layout pass ---

def layout(struct: Struct) -> Struct:
    LifetimePass().visit_struct(struct)
    LayoutPass().visit_struct(struct)
    return struct


def test_layout_flat_struct():
    struct = layout(Struct({"a": uint32_t(1), "b": uint32_t(2)}))
    assert struct.size == 8
    assert struct.align == 4
    assert struct.fields["a"].offset == 0
    assert struct.fields["b"].offset == 4


def test_layout_alignment_padding():
    # u32(4) then i64(8) — i64 must be padded to offset 8
    struct = layout(Struct({"a": uint32_t(1), "b": int64_t(2)}))
    assert struct.fields["a"].offset == 0
    assert struct.fields["b"].offset == 8
    assert struct.size == 16
    assert struct.align == 8


def test_layout_skips_comptime_fields():
    struct = layout(InferencePass().infer({"a": comptime(1), "b": 2, "c": 3}))
    assert struct.fields["a"].offset is None
    assert struct.fields["b"].offset == 0
    assert struct.fields["c"].offset == 4
    assert struct.size == 8


def test_layout_requires_lifetime_pass():
    struct = Struct({"a": uint32_t(1)})
    with pytest.raises(RuntimeError):
        LayoutPass().visit_struct(struct)


# --- Codegen ---

def test_codegen_flat_struct():
    output = generate({"a": uint32_t(1), "b": uint32_t(2)}).header
    assert "struct Params" in output
    assert "std::uint32_t a;" in output
    assert "std::uint32_t b;" in output


def test_codegen_static_constexpr_member():
    output = generate({"x": comptime(3), "y": 5}).header
    assert "static constexpr std::int32_t x = (std::int32_t)3;" in output
    assert "std::int32_t y;" in output


def test_codegen_comptime_bool():
    output = generate({"flag": comptime(True), "y": 5}).header
    assert "static constexpr bool flag = true;" in output


def test_codegen_comptime_struct_member():
    output = generate({"cfg": comptime({"a": 1}), "y": 5}).header
    # inner type carries the values; the member is a data-less tag instance
    assert "static constexpr std::int32_t a = (std::int32_t)1;" in output
    assert "static constexpr struct_1 cfg = {};" in output


def test_codegen_static_asserts_pin_layout():
    output = generate({"x": comptime(3), "y": 5}).header
    assert "static_assert(sizeof(Params) == 4);" in output
    assert "static_assert(offsetof(Params, y) == 0);" in output


def test_codegen_no_asserts_for_comptime_struct():
    output = generate({"cfg": comptime({"a": 1}), "y": 5}).header
    assert "sizeof(struct_1)" not in output


def test_codegen_nested_declaration_order():
    output = generate({"inner": {"x": 1}, "y": 2}).header
    assert output.index("struct struct_1") < output.index("struct Params")
    assert "struct_1 inner;" in output


# --- Runtime blob ---

def test_blob_users_example():
    out = generate({"x": comptime(3), "y": 5})
    assert out.blob == b"\x05\x00\x00\x00"


def test_blob_skips_comptime_and_pads():
    out = generate({"a": uint32_t(1), "x": comptime(2), "b": int64_t(3)})
    assert out.blob == b"\x01\x00\x00\x00" + b"\x00" * 4 + b"\x03" + b"\x00" * 7


def test_blob_nested_mixed_struct():
    out = generate({"y": 5, "loop": {"count": 128, "unroll": comptime(8)}})
    assert out.blob == b"\x05\x00\x00\x00" + b"\x80\x00\x00\x00"


def test_blob_all_comptime_is_empty():
    out = generate(comptime({"x": 3, "cfg": {"a": 1}}))
    assert out.blob == b""
    assert "static constexpr std::int32_t x = (std::int32_t)3;" in out.header


# --- Sequences: inference ---

def test_infer_vector_and_array():
    from nodes import ArrayNode, VectorNode
    assert isinstance(InferencePass().infer(vector([1, 2])), VectorNode)
    assert isinstance(InferencePass().infer(array([1, 2])), ArrayNode)


def test_infer_bare_sequence_literals_raise():
    with pytest.raises(TypeError):
        InferencePass().infer([1, 2])
    with pytest.raises(TypeError):
        InferencePass().infer((1, 2))


def test_infer_empty_sequence_raises():
    with pytest.raises(TypeError):
        InferencePass().infer(vector([]))


def test_infer_mixed_vector_raises():
    with pytest.raises(TypeError):
        InferencePass().infer(vector([1, int64_t(2)]))


def test_infer_mixed_array_raises():
    # a fixed heterogeneous bag is a struct, spelled as a dict
    with pytest.raises(TypeError):
        InferencePass().infer(array([1, True]))


def test_infer_nested_sequence_raises():
    with pytest.raises(TypeError):
        InferencePass().infer(vector([array([1]), array([2])]))


def test_infer_vector_of_structs_unifies_type():
    node = InferencePass().infer(vector([{"a": 1}, {"a": 2}]))
    assert node.elements[0].type == node.elements[1].type


def test_infer_vector_of_mismatched_structs_raises():
    with pytest.raises(TypeError):
        InferencePass().infer(vector([{"a": 1}, {"b": 2}]))


# --- Sequences: lifetimes ---

def test_lifetime_comptime_vector_raises():
    with pytest.raises(ValueError):
        resolve({"xs": comptime(vector([1, 2]))})


def test_lifetime_vector_inside_comptime_raises():
    with pytest.raises(ValueError):
        resolve({"cfg": comptime({"xs": vector([1, 2])})})


def test_lifetime_comptime_element_in_vector_raises():
    with pytest.raises(ValueError):
        resolve({"xs": vector([comptime(1), 2])})


def test_lifetime_bare_array_is_runtime_values():
    struct = resolve({"taps": array([1, 2, 3])})
    assert struct.fields["taps"].lifetime is Lifetime.RUNTIME


def test_lifetime_comptime_array_of_structs_raises():
    with pytest.raises(ValueError):
        resolve({"cfg": comptime(array([{"a": 1}]))})


# --- Sequences: codegen ---

def test_codegen_inline_fixed_array():
    out = generate({"y": 5, "taps": array([1, 2, 3])})
    assert "mtc::array<std::int32_t, 3> taps;" in out.header
    assert '#include "mtc.h"' in out.header
    assert "static_assert(sizeof(Params) == 16);" in out.header
    assert "static_assert(offsetof(Params, taps) == 4);" in out.header
    assert "static_assert(sizeof(mtc::array<std::int32_t, 3>) == 12);" in out.header
    assert out.blob == (5).to_bytes(4, "little") + b"".join(i.to_bytes(4, "little") for i in (1, 2, 3))


def test_codegen_comptime_array():
    out = generate({"dims": comptime(array([16, 32])), "y": 5})
    assert ("static constexpr mtc::array<std::int32_t, 2> dims = "
            "{{(std::int32_t)16, (std::int32_t)32}};") in out.header


def test_codegen_vector_member():
    out = generate({"y": 5, "weights": vector([1, 2, 3])})
    assert "mtc::vector<std::int32_t> weights;" in out.header
    assert "static_assert(sizeof(Params) == 12);" in out.header
    assert "static_assert(offsetof(Params, weights) == 4);" in out.header


def test_codegen_vector_of_structs_declared_once():
    out = generate({"items": vector([{"a": 1}, {"a": 2}])})
    assert out.header.count("struct struct_1") == 1
    assert "mtc::vector<struct_1> items;" in out.header


def test_codegen_no_mtc_include_without_mtc_types():
    out = generate({"x": comptime(3), "y": 5})
    assert '#include "mtc.h"' not in out.header


# --- Sequences: blob ---

def test_blob_single_vector():
    out = generate({"y": 5, "weights": vector([1, 2, 3])})
    # fixed: y@0, header@4 = {count=3, self_offset=12-4=8}; heap: 3 x i32 @12
    assert len(out.blob) == 24
    assert out.blob[0:4] == (5).to_bytes(4, "little")
    assert out.blob[4:8] == (3).to_bytes(4, "little")
    assert out.blob[8:12] == (8).to_bytes(4, "little")
    assert out.blob[12:24] == b"".join(i.to_bytes(4, "little") for i in (1, 2, 3))


def test_blob_two_vectors_with_alignment():
    out = generate({"a": vector([uint32_t(1)]), "b": vector([int64_t(7)])})
    # headers: a@0, b@8; struct size 16; heap: a payload @16, b payload aligned to 24
    assert len(out.blob) == 32
    assert out.blob[0:8] == (1).to_bytes(4, "little") + (16).to_bytes(4, "little")
    assert out.blob[8:16] == (1).to_bytes(4, "little") + (16).to_bytes(4, "little")
    assert out.blob[16:20] == (1).to_bytes(4, "little")
    assert out.blob[24:32] == (7).to_bytes(8, "little")


def test_blob_vector_in_nested_struct_offset_is_self_relative():
    out = generate({"y": 5, "inner": {"xs": vector([9])}})
    # fixed: y@0, inner@4 (header xs@0 within) -> header abs 4; payload @12
    assert len(out.blob) == 16
    assert out.blob[4:8] == (1).to_bytes(4, "little")
    assert out.blob[8:12] == (8).to_bytes(4, "little")   # 12 - 4
    assert out.blob[12:16] == (9).to_bytes(4, "little")


def test_blob_vector_of_structs():
    out = generate({"items": vector([{"a": 1, "b": True}, {"a": 2, "b": False}])})
    # element struct: a@0 (4), b@4 (1) -> size 8; headers 8B; heap @8
    assert len(out.blob) == 24
    assert out.blob[8:12] == (1).to_bytes(4, "little")
    assert out.blob[12] == 1
    assert out.blob[16:20] == (2).to_bytes(4, "little")
    assert out.blob[20] == 0

# MagicTestConfig

A C++ code generator that bridges the Python test infrastructure in [tt-llk](https://github.com/tenstorrent/tt-llk/tests) with C++ tests executing on Tenstorrent devices.

## Purpose

LLK tests are parameterized from Python but run as C++ on device. MagicTestConfig closes that gap by taking Python-side configuration and emitting two things:

- **Compile-time parameters** — a `constexpr` struct definition baked into the binary at build time
- **Runtime parameters** — a byte buffer written at runtime and read by the device kernel

This means a single Python description of a test configuration drives both the static C++ header and the dynamic runtime payload, without any manual sync between the two.

## Architecture

The pipeline is a sequence of passes over a typed node tree:

```
Python dict/values
       |
  InferencePass          infers Node types (int → int32_t, bool → bool_t, dict → Struct)
       |
  LayoutPass             resolves field alignment, offsets, and struct size
       |
  CodegenDeclarationPass emits forward struct declarations in dependency order
       |
 ConstexprDefinitionPass emits a constexpr instance for compile-time use
       |
  (planned) RuntimePass  serializes field values to a byte buffer for runtime use
```

### Nodes ([source/nodes.py](source/nodes.py))

The typed IR. Every node knows its C type name, size, alignment, and how to produce both its compile-time string and runtime bytes.

| Node | C type | Size |
|------|--------|------|
| `int32_t` | `std::int32_t` | 4 |
| `uint32_t` | `std::uint32_t` | 4 |
| `int64_t` | `std::int64_t` | 8 |
| `bool_t` | `bool` | 1 |
| `Struct` | named struct | computed |

### Passes ([source/pass.py](source/pass.py))

All passes inherit from `Pass`, a visitor base with pre/post hooks and default traversal. Passes override only what they need.

- **`InferencePass`** — maps Python values to typed nodes. `bool` is checked before `int` since Python's `bool` is a subclass of `int`.
- **`LayoutPass`** — uses `post_struct` to compute alignment, field offsets, and padded struct size bottom-up.
- **`CodegenDeclarationPass`** — uses `post_struct` for natural DFS dependency ordering: inner types are always declared before the structs that contain them.
- **`ConstexprDefinitionPass`** — uses `pre_root` to emit the `constexpr auto name =` header, then `visit_struct` to emit the initializer body recursively.

## Example

**Input** ([example.py](example.py)):

```python
params = {
    "enabled":    True,
    "loop_count": 128,
    "tile_dim":   256,
    "bias":       -1,
    "matmul_cfg": {
        "transpose": False,
        "tiles_x":   4,
        "tiles_y":   4,
    },
}

output = generate_comptime(params, instance_name="test_cfg")
```

**Output**:

```cpp
struct struct_1 {
	bool transpose;
	std::int32_t tiles_x;
	std::int32_t tiles_y;
};

struct struct_2 {
	bool enabled;
	std::int32_t loop_count;
	std::int32_t tile_dim;
	std::int32_t bias;
	struct_1 matmul_cfg;
};

constexpr auto test_cfg =
{
	.enabled = true,
	.loop_count = (std::int32_t)128,
	.tile_dim = (std::int32_t)256,
	.bias = (std::int32_t)-1,
	.matmul_cfg = {
		.transpose = false,
		.tiles_x = (std::int32_t)4,
		.tiles_y = (std::int32_t)4
	}
};
```

Nested structs are declared before the types that reference them. The designated initializer syntax (`.field = value`) is a C++20 feature, though it exists in C since C99.

## Running tests

```bash
uv run pytest tests/ -v
```

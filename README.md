# MagicTestConfig

A C++ code generator that bridges the Python test infrastructure in [tt-llk](https://github.com/tenstorrent/tt-llk/tests) with C++ tests executing on Tenstorrent devices.

## Purpose

LLK tests are parameterized from Python but run as C++ on device. MagicTestConfig closes that gap by taking Python-side configuration and emitting two things:

- **A struct declaration** — compile-time parameters baked in as `static constexpr` members, runtime parameters as plain data members
- **A runtime blob** — the runtime members serialized to bytes, laid out exactly like the struct

One Python description drives both, and one struct carries both planes on device — no manual sync, no parallel comptime/runtime types.

## One struct, two planes

Lifetimes are declared in the config with markers; unmarked values default to runtime. `comptime` on a dict propagates to everything beneath it.

```python
config = {
    "x": comptime(3),  # comptime -> static constexpr member
    "y": 5,            # runtime  -> data member, first 4 bytes of the blob
}
```

generates

```cpp
struct Params
{
	static constexpr std::int32_t x = (std::int32_t)3;
	std::int32_t y;
};
static_assert(sizeof(Params) == 4);
static_assert(offsetof(Params, y) == 0);
```

plus the 4-byte blob `05 00 00 00`. On device, reinterpret the blob as `Params` (see [mtc.h](source/device/mtc.h)) and both planes are reachable through one object:

```cpp
void kernel(const Params& args)
{
    func1<args.x>();  // comptime: resolves statically, valid template argument
    func2(args.y);    // runtime: read from the blob
}
```

> **Toolchain note.** Naming a reference inside a constant expression was
> ill-formed until P2280R4, a C++23 defect report (GCC ≥ 14, Clang ≥ 20).
> **The device toolchain is fine: verified on SFPI 7.74.0 (`riscv-tt-elf-g++`
> 15.1.0), `func1<args.x>()` through `const Params&` compiles in
> c++17/20/23 modes.** On older host compilers (Apple clang ≤ 19), use
> `Params::x`, or pass a list-free `Params` by value — comptime members
> weigh nothing.

There is no separate `constexpr` instance and no designated initializers: the struct *type* carries the comptime values, so the output is plain C++17.

A fully-comptime nested dict becomes a data-less struct type whose values are its own static members; the parent exposes it as `static constexpr inner_t cfg = {};` — a zero-byte tag object that keeps the `args.cfg.member` access path working. A struct whose fields all resolve comptime is hoisted to comptime automatically, even unmarked.

The emitted `static_assert`s pin the compiler's layout to the one computed in Python, so the host-side blob and the device-side struct can never disagree silently.

## Sequences

Nothing is implicit: values are runtime unless wrapped in `comptime()`, and a sequence must state its size intent — bare `[...]` / `(...)` literals are rejected. `array` means the size is known at compile time and lives in the type; `vector` means the size travels in the blob, so the same binary can be re-packed with a different length. Sequences are homogeneous — mixed element types are an error, because a fixed heterogeneous bag is a struct, spelled as a dict. The wrapper picks the shape, the marker picks the plane:

| Config | C++ member | Size | Values |
|--------|------------|------|--------|
| `vector([1, 2, 3])` | `mtc::vector<T> xs;` | runtime | runtime, heap payload |
| `array([1, 2, 3])` | `mtc::array<T, 3> xs;` inline | in the type | runtime, in the blob |
| `comptime(array([1, 2, 3]))` | `static constexpr mtc::array<T, 3> xs = {{...}};` | in the type | comptime |

Both types live in [mtc.h](source/device/mtc.h) with the usual interface (`operator[]`, `begin`/`end`, `size`). `mtc::array<T, N>` is exactly `T[N]` by construction — no STL layout assumptions — and every array field gets a `static_assert` pinning its sizeof. `mtc::vector<T>` is an 8-byte `{count, offset}` header living inline in the struct; every vector's payload is appended to a heap after the root struct, aligned to its element type, and the offset is **self-relative**, so the blob is position-independent. A copied header would dangle, so copying is deleted — pass a vector-carrying `Params` by reference. Iteration works as expected:

```cpp
for (auto w : args.weights) ...
func2(args.items[1].a);        // vectors of dicts share one element struct type
```

Sequence elements share a single C++ type, so element shapes are unified at inference and a `comptime` marker inside a runtime sequence is an error, as is `comptime(vector(...))` — a runtime-sized sequence cannot be comptime; use `array`.

## Architecture

The pipeline is a sequence of passes over a typed node tree:

```
Python dict/values (+ comptime()/runtime() markers)
       |
  InferencePass    infers Node types (int → int32_t, bool → bool_t, dict → Struct,
                   array() → ArrayNode, vector() → VectorNode), stamps explicit lifetimes
                   from markers, and unifies sequence element types
       |
  LifetimePass     resolves unmarked lifetimes: runtime by default, comptime
                   propagates down; sequences force their elements runtime;
                   a struct is comptime iff all its fields are
       |
  LayoutPass       resolves field alignment, offsets, and struct size over
                   runtime fields only (comptime members take no storage),
                   then places list payloads on the trailing heap and
                   back-patches the self-relative header offsets
       |
  DeclarationPass  emits struct declarations in dependency order — comptime
                   fields as static constexpr members, runtime fields as data
                   members — plus layout static_asserts
       |
  runtime_value()  serializes runtime fields and list payloads to the byte
                   blob, zero padding
```

Lifetime is an *attribute* of a node, orthogonal to its type — an `int32_t` can live in either plane — which is why it's a stamp resolved by a pass rather than a parallel node hierarchy.

### Nodes ([source/host/nodes.py](source/host/nodes.py))

The typed IR. Every node knows its C type name, size, alignment, lifetime, and how to produce both its compile-time string and runtime bytes.

| Node | C type | Size |
|------|--------|------|
| `int32_t` | `std::int32_t` | 4 |
| `uint32_t` | `std::uint32_t` | 4 |
| `int64_t` | `std::int64_t` | 8 |
| `bool_t` | `bool` | 1 |
| `Struct` | named struct | computed over runtime fields |

### Passes ([source/host/passes.py](source/host/passes.py))

All passes inherit from `Pass`, a visitor base with pre/post hooks, a shared `visit_primitive` hook for leaves, and default traversal. Passes override only what they need.

### Entry point ([source/host/mtc.py](source/host/mtc.py))

```python
from mtc import comptime, generate

out = generate(config, name="Params")
out.header  # C++ declarations
out.blob    # runtime bytes
```

## Example

**Input** ([example/host.py](example/host.py)):

```python
config = {
    "x": comptime(3),
    "y": 5,
    "matmul_cfg": comptime({
        "transpose": False,
        "tiles_x":   4,
        "tiles_y":   4,
    }),
    "loop": {
        "count":  128,
        "unroll": comptime(8),
    },
    "taps": array([1, 2, 3]),
    "dims": comptime(array([16, 32])),
    "weights": vector([10, 20, 30]),
    "items": vector([
        {"a": 1, "flag": True},
        {"a": 2, "flag": False},
    ]),
}

out = generate(config, name="Params")
```

**Output**:

```cpp
#include <cstddef>
#include <cstdint>

#include "mtc.h"

struct struct_1
{
	static constexpr bool transpose = false;
	static constexpr std::int32_t tiles_x = (std::int32_t)4;
	static constexpr std::int32_t tiles_y = (std::int32_t)4;
};

struct struct_2
{
	std::int32_t count;
	static constexpr std::int32_t unroll = (std::int32_t)8;
};
static_assert(sizeof(struct_2) == 4);
static_assert(offsetof(struct_2, count) == 0);

struct struct_3
{
	std::int32_t a;
	bool flag;
};
static_assert(sizeof(struct_3) == 8);
static_assert(offsetof(struct_3, a) == 0);
static_assert(offsetof(struct_3, flag) == 4);

struct Params
{
	static constexpr std::int32_t x = (std::int32_t)3;
	std::int32_t y;
	static constexpr struct_1 matmul_cfg = {};
	struct_2 loop;
	mtc::array<std::int32_t, 3> taps;
	static constexpr mtc::array<std::int32_t, 2> dims = {{(std::int32_t)16, (std::int32_t)32}};
	mtc::vector<std::int32_t> weights;
	mtc::vector<struct_3> items;
};
static_assert(sizeof(Params) == 36);
static_assert(offsetof(Params, y) == 0);
static_assert(offsetof(Params, loop) == 4);
static_assert(offsetof(Params, taps) == 8);
static_assert(sizeof(mtc::array<std::int32_t, 3>) == 12);
static_assert(offsetof(Params, weights) == 20);
static_assert(offsetof(Params, items) == 28);
```

with a 64-byte runtime blob: the 36-byte fixed part, then the `weights` payload at 36 and the `items` payload at 48, each header holding its runtime count and self-relative offset.

Nested structs are declared before the types that reference them.

## Running the example

The example mirrors the host/device split: [example/host.py](example/host.py) emits `generated.h` and `blob.bin`, [example/device.cpp](example/device.cpp) consumes them the way a kernel would — `args.x` template arguments included, so building it takes a P2280R4 compiler (GCC ≥ 14 / Clang ≥ 20 / SFPI), not Apple clang ≤ 19.

```bash
uv run python example/host.py
g++ -std=c++17 -Wall -Wextra -Werror -I example -I source/device example/device.cpp -o example/device
./example/device example/blob.bin
```

## Running tests

```bash
uv run pytest tests/ -v
```

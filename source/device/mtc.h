#pragma once

#include <cstddef>
#include <cstdint>

namespace mtc {

// Fixed-size array. The layout is ours by construction — exactly T[N], no
// padding, data at offset 0 — and generated static_asserts pin it per field.
// An aggregate, so comptime instances are static constexpr with {{...}}.
//
//   func2(args.taps[2]);      // runtime values
//   func1<args.dims[1]>();    // comptime values as template arguments
template <typename T, std::size_t N>
struct array
{
    T elems[N];

    constexpr std::size_t size() const { return N; }
    constexpr const T* begin() const { return elems; }
    constexpr const T* end() const { return elems + N; }
    T* begin() { return elems; }
    T* end() { return elems + N; }
    constexpr const T& operator[](std::size_t i) const { return elems[i]; }
    T& operator[](std::size_t i) { return elems[i]; }
};

// Header for a runtime-sized sequence. The header lives inline in the
// generated struct; the elements live on a heap appended after the root
// struct. `offset` is self-relative (bytes from this header to the first
// element), so the blob is position-independent — but for the same reason a
// header must be read in place: copying is deleted, pass the enclosing
// struct by reference.
//
//   for (auto w : args.weights) ...
//   func2(args.weights[0]);
template <typename T>
struct vector
{
    std::uint32_t count;
    std::uint32_t offset;

    vector() = delete;
    vector(const vector&) = delete;
    vector& operator=(const vector&) = delete;

    const T* begin() const
    {
        return reinterpret_cast<const T*>(reinterpret_cast<const char*>(this) + offset);
    }
    const T* end() const { return begin() + count; }
    std::uint32_t size() const { return count; }
    const T& operator[](std::uint32_t i) const { return begin()[i]; }
};

// The generator lays vector headers out as 8 bytes, 4-aligned, everywhere.
static_assert(sizeof(vector<std::uint64_t>) == 8, "mtc::vector ABI drifted");
static_assert(alignof(vector<std::uint64_t>) == 4, "mtc::vector ABI drifted");

// Minimal constexpr tuple: a recursive {head, tail} aggregate — comptime
// use, so its layout is irrelevant. Not currently emitted by the generator
// (generated sequences are homogeneous); available for hand-written
// comptime members.
//
//   func1<mtc::get<0>(Params::cfg)>();
template <typename... Ts>
struct tuple;

template <>
struct tuple<>
{
};

template <typename T, typename... Ts>
struct tuple<T, Ts...>
{
    T head;
    tuple<Ts...> tail;
};

template <std::size_t I, typename T, typename... Ts>
constexpr const auto& get(const tuple<T, Ts...>& t)
{
    if constexpr (I == 0)
    {
        return t.head;
    }
    else
    {
        return get<I - 1>(t.tail);
    }
}

// Reinterpret the runtime parameter buffer as the generated Params struct.
// One object gives access to both planes:
//
//   const Params& args = mtc::params<Params>(buffer);
//   func2(args.y);          // runtime: data member -> read from the buffer
//   func1<args.x>();        // comptime: static constexpr member as template
//                           // argument, straight through the reference
//
// `args.x` through a reference needs P2280R4 (GCC >= 14 / Clang >= 20).
// Verified OK on SFPI 7.74.0 (riscv-tt-elf-g++ 15.1.0) in c++17/20/23 modes,
// including args.loop.unroll and args.dims[1]. On older toolchains
// (e.g. Apple clang <= 19) use Params::x, or pass a vector-free Params by
// value.
template <typename Params>
inline Params& params(void* buffer)
{
    return *static_cast<Params*>(buffer);
}

}

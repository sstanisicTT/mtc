// Device side: one struct carries both planes — comptime values baked into
// the type, runtime values read from the blob, both reached through `args`.
//
// Written the way it reads on the device toolchain: `args.x` as a template
// argument needs P2280R4, which SFPI has (verified: sfpi 7.74.0,
// riscv-tt-elf-g++ 15.1.0, -std=c++17/20/23). Host compilers without it
// (e.g. Apple clang <= 19) reject this file; spell those members Params::x
// there instead. Run host.py first, then:
//
//     g++ -std=c++17 -Wall -Wextra -Werror -I example -I source/device \
//         example/device.cpp -o example/device   # any P2280R4 compiler
//     ./example/device example/blob.bin

#include <cstdio>

#include "generated.h"

template <int N>
int func1() { return N; }

int func2(int v) { return v; }

// Params contains mtc::vectors, whose self-relative offsets must be read in
// place — so it is non-copyable and passed by reference.
void kernel(const Params& args)
{
    // comptime plane — template arguments, straight through the reference
    std::printf("x        = %d\n", func1<args.x>());
    std::printf("tiles_x  = %d\n", func1<args.matmul_cfg.tiles_x>());
    std::printf("unroll   = %d\n", func1<args.loop.unroll>());
    std::printf("dims[1]  = %d\n", func1<args.dims[1]>());

    // runtime plane — read from the blob
    std::printf("y        = %d\n", func2(args.y));
    std::printf("count    = %d\n", func2(args.loop.count));
    std::printf("taps[2]  = %d\n", func2(args.taps[2]));

    int sum = 0;
    for (auto w : args.weights)
        sum += w;
    std::printf("sum(weights) = %d (n=%u)\n", sum, args.weights.size());

    for (std::uint32_t i = 0; i < args.items.size(); ++i)
        std::printf("items[%u] = {a=%d, flag=%d}\n", i, args.items[i].a, (int)args.items[i].flag);
}

int main(int argc, char** argv)
{
    // stands in for the device's parameter buffer, filled by the host
    alignas(8) unsigned char buffer[4096];

    const char* path = argc > 1 ? argv[1] : "blob.bin";
    std::FILE* f = std::fopen(path, "rb");
    if (!f)
    {
        std::fprintf(stderr, "cannot open %s — run host.py first\n", path);
        return 1;
    }
    std::size_t read = std::fread(buffer, 1, sizeof(buffer), f);
    std::fclose(f);
    if (read < sizeof(Params))
    {
        std::fprintf(stderr, "%s is too small for Params\n", path);
        return 1;
    }

    kernel(mtc::params<Params>(buffer));
    return 0;
}

"""Host side: describe the config in Python, emit the header and the blob.

    uv run python example/host.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "source" / "host"))

from mtc import array, comptime, generate, vector


def main():
    config = {
        "x": comptime(3),   # comptime -> static constexpr member
        "y": 5,             # runtime  -> data member, first 4 bytes of the blob
        "matmul_cfg": comptime({
            "transpose": False,
            "tiles_x":   4,
            "tiles_y":   4,
        }),                 # comptime dict -> whole struct is comptime
        "loop": {
            "count":  128,
            "unroll": comptime(8),
        },                  # mixed struct: comptime and runtime members side by side
        "taps": array([1, 2, 3]),   # mtc::array: fixed size in the type,
                                    # values in the blob
        "dims": comptime(array([16, 32])),  # -> static constexpr mtc::array
        "weights": vector([10, 20, 30]),    # runtime size: mtc::vector header,
                                            # payload on the heap after the struct
        "items": vector([           # vector of structs, one shared element type
            {"a": 1, "flag": True},
            {"a": 2, "flag": False},
        ]),
    }

    out = generate(config, name="Params")

    here = Path(__file__).parent
    (here / "generated.h").write_text(out.header)
    (here / "blob.bin").write_bytes(out.blob)

    print(out.header)
    print(f"// runtime blob ({len(out.blob)} bytes): {out.blob.hex(' ')}")
    print("//\n// wrote generated.h and blob.bin — now build and run device.cpp")


if __name__ == "__main__":
    main()

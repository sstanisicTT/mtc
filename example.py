import sys
import importlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "source"))

from nodes import RootNode

pass_mod = importlib.import_module("pass")
InferencePass       = pass_mod.InferencePass
LayoutPass          = pass_mod.LayoutPass
CodegenDeclarationPass  = pass_mod.CodegenDeclarationPass
ConstexprDefinitionPass = pass_mod.ConstexprDefinitionPass


def generate_comptime(params, instance_name: str = "comptime") -> str:
    root = InferencePass().run(params)
    LayoutPass().visit_root(root)

    decl = CodegenDeclarationPass()
    decl.visit_root(root)

    constexpr = ConstexprDefinitionPass(instance_name)
    constexpr.visit_root(root)

    return decl.result + constexpr.result


def main():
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
    print(output)

    # Output:
    #
    # struct struct_1 {
    # 	bool transpose;
    # 	std::int32_t tiles_x;
    # 	std::int32_t tiles_y;
    # };

    # struct struct_2 {
    # 	bool enabled;
    # 	std::int32_t loop_count;
    # 	std::int32_t tile_dim;
    # 	std::int32_t bias;
    # 	struct_1 matmul_cfg;
    # };

    # constexpr auto test_cfg =
    # {
    # 	.enabled = true,
    # 	.loop_count = (std::int32_t)128,
    # 	.tile_dim = (std::int32_t)256,
    # 	.bias = (std::int32_t)-1,
    # 	.matmul_cfg = {
    # 		.transpose = false,
    # 		.tiles_x = (std::int32_t)4,
    # 		.tiles_y = (std::int32_t)4
    # 	}
    # };
    #
    # Currently uses the .x = value syntax which is a C++20 feature, but porting this to C++17 is trivial. (it exists from C99 btw)
    #

if __name__ == "__main__":
    main()

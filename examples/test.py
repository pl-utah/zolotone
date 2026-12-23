from zolotone import *


def spec(x: UQ(4, 10), ctx) -> Q:
    z = ctx.fr(sin(x), frac_bits=4)
    ctx.assume(abs(z).ne(ctx.one()))
    return z


if __name__ == "__main__":
    generated = Autogenerate(name=spec.__name__, spec=spec, only_LUT=True, num_workers=6)
    print(generated.print_tree(depth=1))
    print(generated.to_cpp())
    with open("examples/c_models/test.cpp", "w") as file:
        file.write(generated.to_cpp())

"""Built-in register tiles for the paper and contiguous planners."""

from std.sys import is_defined
from std.utils import Variant
from patterns import Policy, Exact2, Exact4, Padded4, Split8, Padded8
from spmm import Packed


struct Methods[*Ts: Policy]:
    pass


comptime dtype = DType.float64 if is_defined["SPMM_FP64"]() else DType.float32
comptime Policies = Methods[
    Exact4, Padded4, Split8, Padded8, Split8, Exact4, Exact2, Exact2
].Ts
comptime Registers: Array[Int, 8] = [4, 4, 2, 2, 3, 2, 4, 8]
comptime Matrix = Variant[
    Packed[Exact4, 4, dtype],
    Packed[Padded4, 4, dtype],
    Packed[Split8, 2, dtype],
    Packed[Padded8, 2, dtype],
    Packed[Split8, 3, dtype],
    Packed[Exact4, 2, dtype],
    Packed[Exact2, 4, dtype],
    Packed[Exact2, 8, dtype],
]

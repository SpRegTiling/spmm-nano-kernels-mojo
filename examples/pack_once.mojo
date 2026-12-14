"""Reuse one sparse matrix for two dense inputs."""

from spmm import Packed
from patterns import Split8


def main() raises:
    # A = [[1, 0, 2], [0, 3, 0]] in compressed sparse row format.
    var a = Packed[Split8](3, [0, 2, 3], [0, 2, 1], [1, 2, 3])
    var c: List[Float32] = [0, 0]

    a.multiply([1, 2, 3], c, 1)
    print(c)
    a.multiply([4, 5, 6], c, 1)
    print(c)

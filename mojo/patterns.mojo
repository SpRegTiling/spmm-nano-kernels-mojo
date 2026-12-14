"""Compile-time row masks and the exact sequence of kernel indices for each input."""


trait Policy:
    comptime rows: Int
    comptime size: Int
    comptime masks: Array[Int, Self.size]
    comptime width: Int = 2
    comptime codes: Array[Array[Int, Self.width], 1 << Self.rows]


struct Mapped[
    mr: Int,
    count: Int,
    kernels: Array[Int, count],
    parts: Int,
    table: Array[Array[Int, parts], 1 << mr],
](Policy):
    """Use explicit kernel indices for each raw pattern, padded with -1."""

    comptime rows = Self.mr
    comptime size = Self.count
    comptime masks = Self.kernels
    comptime width = Self.parts
    comptime codes = Self.table


def lookup[P: Policy]() -> Array[Array[Int, P.width], 1 << P.rows]:
    comptime assert _valid_table[P](), "Invalid input-to-kernel mapping"
    return materialize[P.codes]()


def _valid_table[P: Policy]() -> Bool:
    var masks = materialize[P.masks]()
    var table = materialize[P.codes]()
    for raw in range(len(table)):
        var covered = 0
        var ended = False
        for code in table[raw]:
            if code == -1:
                ended = True
                continue
            if ended or code < 0 or code >= P.size:
                return False
            var mask = masks[code]
            if mask <= 0 or mask >= len(table) or (mask & raw) == 0:
                return False
            if mask & covered & raw:
                return False
            covered |= mask
        if (covered & raw) != raw:
            return False
    return True


# Every nonempty two-row pattern is its own kernel, with no padded values.
comptime Exact2 = Mapped[2, 3, [1, 2, 3], 1, [[-1], [0], [1], [2]]]


struct Exact4(Policy):
    comptime rows = 4
    comptime size = 15
    comptime masks: Array[Int, 15] = [
        1,
        2,
        4,
        8,
        3,
        5,
        6,
        9,
        10,
        12,
        7,
        11,
        13,
        14,
        15,
    ]
    comptime codes = _ordered_codes[Self.rows, Self.size, Self.masks]()


struct Padded4(Policy):
    comptime rows = 4
    comptime size = 9
    comptime masks: Array[Int, 9] = [1, 2, 4, 8, 14, 13, 11, 7, 15]
    comptime codes = _ordered_codes[Self.rows, Self.size, Self.masks]()


struct EightRows[allow_split: Bool](Policy):
    comptime rows = 8
    comptime size = 19
    comptime masks: Array[Int, 19] = [
        1,
        2,
        4,
        8,
        16,
        32,
        64,
        128,
        0x55,
        0xAA,
        0x3C,
        0xC3,
        0x0F,
        0xF0,
        0xF3,
        0x3F,
        0xFC,
        0xCF,
        0xFF,
    ]
    comptime codes = _ordered_codes[
        Self.rows, Self.size, Self.masks, Self.allow_split
    ]()


comptime Padded8 = EightRows[False]
comptime Split8 = EightRows[True]


def _cover[
    split: Bool, size: Int
](raw: Int, masks: Array[Int, size]) -> Array[Int, 2]:
    for i in range(size):
        if (raw & masks[i]) != raw:
            continue
        # An alternating mask plus one singleton takes five FMAs instead
        # of eight. Only split when the first cover is the full panel.
        comptime if split:
            if masks[i] == 0xFF:
                for j in range(size):
                    if masks[j] != 0x55 and masks[j] != 0xAA:
                        continue
                    var extra = raw & ~masks[j]
                    if extra != 0 and (extra & (extra - 1)) == 0:
                        for k in range(size):
                            if masks[k] == extra:
                                return [j, k]
        return [i, -1]
    return [-1, -1]


def _ordered_codes[
    rows: Int, size: Int, kernels: Array[Int, size], split: Bool = False
]() -> Array[Array[Int, 2], 1 << rows]:
    """Compile each input mask into one or two kernel indices. -1 means absent.
    """
    comptime assert rows == 4 or rows == 8, "Expected four or eight rows"
    comptime assert (
        kernels[size - 1] == (1 << rows) - 1
    ), "Last mask must cover all rows"
    comptime for i in range(size):
        comptime assert 0 < kernels[i] < (1 << rows), "Mask outside panel"
    var masks = materialize[kernels]()
    var result = Array[Array[Int, 2], 1 << rows](fill=[-1, -1])
    for raw in range(1, len(result)):
        result[raw] = _cover[split](raw, masks)
    return result^

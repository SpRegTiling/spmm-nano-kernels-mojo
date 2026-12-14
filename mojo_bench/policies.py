"""Turn solver results or saved SOP mappings into compile-time Mojo tables."""

import hashlib
import json
from collections.abc import Mapping, Set
from operator import index
from pathlib import Path


def _integer(value):
    if isinstance(value, bool):
        raise ValueError("expected an integer mask")
    try:
        return index(value)
    except TypeError:
        raise ValueError(f"expected an integer, got {value!r}") from None


def _parts(value):
    if isinstance(value, Set):
        return tuple(sorted(map(_integer, value)))
    if isinstance(value, (list, tuple)):
        return tuple(map(_integer, value))
    return (_integer(value),)


class Policy:
    """One kernel tile and a complete map from input masks to output masks."""

    def __init__(self, rows, mapping, *, nr=2):
        rows, nr = _integer(rows), _integer(nr)
        if not 1 <= rows <= 8 or nr < 1:
            raise ValueError("expected 1 to 8 rows and a positive register count")
        limit = 1 << rows
        if callable(mapping):
            mapping = {raw: mapping(raw) for raw in range(1, limit)}
        if not isinstance(mapping, Mapping):
            raise ValueError("expected a mapping dictionary or a callable")

        choices = {0: ()}
        for key, value in mapping.items():
            raw = _integer(key)
            parts = _parts(value)
            if raw == 0 and parts in ((), (0,)):
                continue
            if not 0 < raw < limit:
                raise ValueError(f"invalid input mask {raw} for {rows} rows")
            covered = 0
            for mask in parts:
                if not 0 < mask < limit or not mask & raw:
                    raise ValueError(f"input {raw} has invalid output mask {mask}")
                if mask & raw & covered:
                    raise ValueError(f"input {raw} would count a nonzero twice")
                covered |= mask
            if covered & raw != raw:
                raise ValueError(f"input {raw} has uncovered rows")
            choices[raw] = parts
        for raw in range(1, limit):
            if raw not in choices:
                raise ValueError(f"missing input mask {raw}")

        self.rows, self.nr = rows, nr
        self.mapping = tuple(choices[raw] for raw in range(limit))
        self.masks = sorted({mask for parts in self.mapping for mask in parts})
        # The packer groups entries by mask, so a set and its saved list have
        # the same identity even when iteration order differs.
        canonical = json.dumps([sorted(parts) for parts in self.mapping])
        digest = hashlib.sha256(canonical.encode()).hexdigest()[:12]
        self.name = f"M{rows}N{nr}_{digest}"

    @classmethod
    def from_file(cls, path, *, nr=2):
        """Read sbench/SOP/mapping.py's save_mapping format."""
        path = Path(path)
        lines = path.read_text().splitlines()
        if not lines:
            raise ValueError(f"{path} is empty")
        mapping = {}
        try:
            rows = int(lines[0])
            for line in lines[1:]:
                raw, masks = line.split(":", 1)
                raw = int(raw)
                if raw in mapping:
                    raise ValueError(f"duplicate input mask {raw}")
                mapping[raw] = json.loads(masks)
            return cls(rows, mapping, nr=nr)
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc

    def mojo_type(self):
        """Only validated integers enter the temporary specialization list."""
        codes = {mask: i for i, mask in enumerate(self.masks)}
        width = max(map(len, self.mapping))
        table = [
            [codes[mask] for mask in parts] + [-1] * (width - len(parts))
            for parts in self.mapping
        ]
        return (
            f"Mapped[{self.rows}, {len(self.masks)}, {self.masks}, "
            f"{width}, {table}]"
        )


def write_selection(directory, policies):
    types = ",\n    ".join(p.mojo_type() for p in policies)
    registers = [p.nr for p in policies]
    variants = ",\n    ".join(
        f"Packed[Policies[{i}], Registers[{i}], dtype]" for i in range(len(policies))
    )
    (directory / "selection.mojo").write_text(
        "from std.sys import is_defined\n"
        "from std.utils import Variant\n"
        "from patterns import Mapped, Policy\n"
        "from spmm import Packed\n\n"
        "struct Methods[*Ts: Policy]:\n    pass\n\n"
        'comptime dtype = DType.float64 if is_defined["SPMM_FP64"]() else DType.float32\n'
        f"comptime Policies = Methods[\n    {types},\n].Ts\n"
        f"comptime Registers: Array[Int, {len(policies)}] = {registers}\n"
        f"comptime Matrix = Variant[\n    {variants},\n]\n"
    )

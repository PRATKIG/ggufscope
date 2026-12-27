"""Parse the header of a GGUF file. A web address is read in small pieces, so the model is never downloaded."""

from __future__ import annotations

import math
import struct
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

# name, weights per block, bytes per block
TYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22),
         7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110),
         12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
         16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50),
         20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136),
         24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
         29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66),
         39: ("MXFP4", 32, 17)}
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
STRING, ARRAY = 8, 9
LONG = 64  # lists longer than this, such as the vocabulary, are counted but not kept


class GGUFError(ValueError):
    """The file is not a readable GGUF file."""


class Web:
    """A file on a web server, fetched in pieces of 1 MiB."""

    PIECE = 1 << 20

    def __init__(self, url: str):
        self.url, self.pieces, self.fetched = url, {}, 0
        self.size = 0
        self._piece(0)

    def _piece(self, number: int) -> bytes:
        if number not in self.pieces:
            start = number * self.PIECE
            request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{start + self.PIECE - 1}"})
            with urllib.request.urlopen(request, timeout=60) as response:
                if response.status != 206:  # the server would send the whole model
                    raise GGUFError("this server cannot send parts of a file")
                self.size = int(response.headers["Content-Range"].rpartition("/")[2])
                self.pieces[number] = response.read()
            self.fetched += len(self.pieces[number])
        return self.pieces[number]

    def read(self, at: int, count: int) -> bytes:
        parts, end = [], min(at + count, self.size)
        while at < end:
            number, offset = divmod(at, self.PIECE)
            parts.append(self._piece(number)[offset:offset + end - at])
            at += len(parts[-1])
        return b"".join(parts)


class Disk:
    def __init__(self, path: str | Path):
        self.file, self.size, self.fetched = open(path, "rb"), Path(path).stat().st_size, 0

    def read(self, at: int, count: int) -> bytes:
        self.file.seek(at)
        return self.file.read(count)


class Cursor:
    def __init__(self, source):
        self.source, self.at, self.order = source, 0, "<"

    def take(self, count: int) -> bytes:
        if self.at + count > self.source.size:
            raise GGUFError("the file ends in the middle of its header")
        data = self.source.read(self.at, count)
        self.at += count
        return data

    def number(self, code: str):
        return struct.unpack(self.order + code, self.take(struct.calcsize("=" + code)))[0]

    def text(self) -> str:
        return self.take(self.number("Q")).decode("utf-8", "replace")

    def value(self, kind: int, depth: int = 0):
        if kind in SCALARS:
            return self.number(SCALARS[kind])
        if kind == STRING:
            return self.text()
        if kind != ARRAY or depth > 4:
            raise GGUFError(f"unknown value type {kind} at byte {self.at}")
        inner, count = self.number("I"), self.number("Q")
        if inner in SCALARS and count > LONG:
            size = count * struct.calcsize("=" + SCALARS[inner])
            if self.at + size > self.source.size:
                raise GGUFError("the file ends in the middle of its header")
            self.at += size
            return Many(count)
        if count > self.source.size:
            raise GGUFError(f"a list claims to have {count:,} items")
        if count <= LONG:
            return [self.value(inner, depth + 1) for _ in range(count)]
        for _ in range(count):
            self.value(inner, depth + 1)
        return Many(count)


@dataclass(frozen=True)
class Many:
    count: int

    def __str__(self) -> str:
        return f"[{self.count:,} items]"


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple[int, ...]
    kind: int
    offset: int

    @property
    def type(self) -> str:
        return TYPES[self.kind][0] if self.kind in TYPES else f"type {self.kind}"

    @property
    def weights(self) -> int:
        return math.prod(self.shape)

    @property
    def size(self) -> int | None:
        if self.kind not in TYPES:
            return None
        _, block, width = TYPES[self.kind]
        return self.weights // block * width


@dataclass
class GGUF:
    source: str
    version: int
    metadata: dict
    tensors: list[Tensor]
    data_start: int
    size: int
    fetched: int

    @property
    def weights(self) -> int:
        return sum(t.weights for t in self.tensors)

    @property
    def bits(self) -> float:
        """Average bits per weight, counting only tensors of a known type."""
        known = [t for t in self.tensors if t.size is not None]
        return sum(t.size for t in known) * 8 / max(sum(t.weights for t in known), 1)

    def by_type(self) -> dict[str, tuple[int, int, int]]:
        """Type -> (tensors, weights, bytes), largest first."""
        groups = defaultdict(lambda: [0, 0, 0])
        for t in self.tensors:
            for i, n in enumerate((1, t.weights, t.size or 0)):
                groups[t.type][i] += n
        return {k: tuple(v) for k, v in sorted(groups.items(), key=lambda item: -item[1][2])}

    def arch(self, key: str, default=None):
        return self.metadata.get(f"{self.metadata.get('general.architecture')}.{key}", default)

    def cache(self, context: int) -> int | None:
        """Bytes for the key-value cache at 16 bits, or None if the header does not say enough."""
        layers, heads, width = (self.arch(k) for k in ("block_count", "attention.head_count", "embedding_length"))
        if not all(isinstance(v, int) and v for v in (layers, heads, width)):
            return None
        kv = self.arch("attention.head_count_kv", heads)
        if not isinstance(kv, int):
            return None
        key = self.arch("attention.key_length", width // heads)
        value = self.arch("attention.value_length", width // heads)
        return layers * kv * (key + value) * 2 * context

    def problems(self) -> list[str]:
        found, ends = [], []
        align = self.metadata.get("general.alignment", 32)
        if "general.architecture" not in self.metadata:
            found.append("general.architecture is missing")
        names = [t.name for t in self.tensors]
        found += [f"there are two tensors named {n}" for n in sorted({n for n in names if names.count(n) > 1})] \
            if len(set(names)) < len(names) else []
        for t in self.tensors:
            if t.kind not in TYPES:
                found.append(f"{t.name}: {t.type} is not known to this version of ggufscope")
                continue
            if t.shape and t.shape[0] % TYPES[t.kind][1]:
                found.append(f"{t.name}: rows of {t.shape[0]} do not fit {t.type} blocks of {TYPES[t.kind][1]}")
            if t.offset % align:
                found.append(f"{t.name}: starts at {t.offset}, which is not a multiple of {align}")
            ends.append((t.offset, t.offset + t.size, t.name))
        ends.sort()
        for (_, end, name), (start, _, other) in zip(ends, ends[1:], strict=False):
            if start < end:
                found.append(f"{name} and {other} overlap")
        needed = self.data_start + max((end for _, end, _ in ends), default=0)
        if needed > self.size:
            found.append(f"the file is cut off: {self.size:,} bytes, but the tensors need {needed:,}")
        return found


def read(source: str | Path) -> GGUF:
    web = str(source).startswith(("http://", "https://"))
    reader = Web(str(source)) if web else Disk(source)
    try:
        cursor = Cursor(reader)
        if cursor.take(4) != b"GGUF":
            raise GGUFError("this is not a GGUF file")
        version = cursor.number("I")
        if version > 0xFFFF:  # written on a big-endian machine
            cursor.order, version = ">", struct.unpack(">I", struct.pack("<I", version))[0]
        if version not in (2, 3):
            raise GGUFError(f"GGUF version {version} is not supported")
        tensor_count, pair_count = cursor.number("Q"), cursor.number("Q")
        if max(tensor_count, pair_count) > reader.size:
            raise GGUFError("the header is damaged")
        metadata = {}
        for _ in range(pair_count):
            key = cursor.text()
            metadata[key] = cursor.value(cursor.number("I"))
        tensors = []
        for _ in range(tensor_count):
            name, dimensions = cursor.text(), cursor.number("I")
            if dimensions > 8:
                raise GGUFError(f"tensor {name} claims to have {dimensions} dimensions")
            shape = tuple(cursor.number("Q") for _ in range(dimensions))
            tensors.append(Tensor(name, shape, cursor.number("I"), cursor.number("Q")))
        align = metadata.get("general.alignment", 32)
        if not isinstance(align, int) or align < 8 or align % 8:
            raise GGUFError(f"the alignment is {align}, but must be a multiple of 8")
        start = -(-cursor.at // align) * align
        return GGUF(str(source), version, metadata, tensors, start, reader.size, reader.fetched)
    finally:
        if not web:
            reader.file.close()

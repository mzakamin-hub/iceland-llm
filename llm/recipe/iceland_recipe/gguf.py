"""GGUF header reader over any byte source (local file, HTTP range reads, recorded bytes).

Only the header is read: metadata key/values and the tensor table. Tensor sizes come from the ggml
type table; when the file size is known they are cross-checked against the offset of the next tensor.
"""
import struct

GGUF_MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32

# value types
T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64, T_I64, T_F64 = range(13)
_SCALAR = {T_U8: "<B", T_I8: "<b", T_U16: "<H", T_I16: "<h", T_U32: "<I", T_I32: "<i", T_F32: "<f",
           T_BOOL: "<?", T_U64: "<Q", T_I64: "<q", T_F64: "<d"}

# ggml type id -> (name, block size in elements, bytes per block)
GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292), 16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2),
    26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8), 29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17),
    41: ("Q1_0", 128, 18),
}
TYPE_BY_NAME = {v[0]: k for k, v in GGML_TYPES.items()}


class GGUFError(ValueError):
    pass


class Reader:
    """Sequential reader over a `fetch(start, length) -> bytes` callable, buffering in chunks."""

    def __init__(self, fetch, chunk=4 << 20):
        self.fetch, self.chunk = fetch, chunk
        self.buf = bytearray()
        self.pos = 0
        self.eof = False

    def _need(self, n):
        while len(self.buf) < self.pos + n:
            if self.eof:
                raise GGUFError("truncated GGUF header")
            want = max(self.chunk, self.pos + n - len(self.buf))
            b = self.fetch(len(self.buf), want)
            if not b:
                self.eof = True
                continue
            if len(b) < want:
                self.eof = True
            self.buf += b

    def read(self, n):
        self._need(n)
        d = bytes(self.buf[self.pos:self.pos + n])
        self.pos += n
        return d

    def unpack(self, fmt):
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]

    def string(self):
        n = self.unpack("<Q")
        if n > 1 << 24:
            raise GGUFError("implausible string length %d" % n)
        return self.read(n).decode("utf-8", "replace")


def _value(r, t, keep_arrays):
    if t in _SCALAR:
        return r.unpack(_SCALAR[t])
    if t == T_STR:
        return r.string()
    if t == T_ARR:
        et, n = r.unpack("<I"), r.unpack("<Q")
        if et in _SCALAR and et != T_STR:
            size = struct.calcsize(_SCALAR[et])
            raw = r.read(size * n)
            if n <= keep_arrays:
                return list(struct.unpack("<%d%s" % (n, _SCALAR[et][1]), raw))
            return ArraySummary(et, n)
        vals = [_value(r, et, keep_arrays) for _ in range(n)]
        return vals if n <= keep_arrays else ArraySummary(et, n)
    raise GGUFError("unknown GGUF value type %r" % t)


class ArraySummary:
    """A long array (tokenizer vocab, merges) is skipped and only counted."""

    def __init__(self, etype, count):
        self.etype, self.count = etype, count

    def __len__(self):
        return self.count

    def __repr__(self):
        return "<array %d>" % self.count

    def __eq__(self, other):
        return isinstance(other, ArraySummary) and (self.etype, self.count) == (other.etype, other.count)


class Tensor:
    __slots__ = ("name", "dims", "type_id", "offset", "nbytes")

    def __init__(self, name, dims, type_id, offset):
        self.name, self.dims, self.type_id, self.offset = name, dims, type_id, offset
        self.nbytes = type_nbytes(type_id, dims)

    @property
    def type_name(self):
        return GGML_TYPES.get(self.type_id, ("type%d" % self.type_id,))[0]

    @property
    def nelements(self):
        n = 1
        for d in self.dims:
            n *= d
        return n

    def __repr__(self):
        return "Tensor(%s %s %s @%d %d B)" % (self.name, self.dims, self.type_name, self.offset, self.nbytes or -1)


def type_nbytes(type_id, dims):
    t = GGML_TYPES.get(type_id)
    if t is None:
        return None
    n = 1
    for d in dims:
        n *= d
    _, blk, size = t
    if n % blk:
        raise GGUFError("tensor of %d elements is not a whole number of %s blocks" % (n, t[0]))
    return n // blk * size


class Header:
    def __init__(self, version, kv, tensors, header_len, alignment):
        self.version, self.kv, self.tensors = version, kv, tensors
        self.header_len, self.alignment = header_len, alignment
        self.data_start = -(-header_len // alignment) * alignment
        self.file_size = None

    @property
    def arch(self):
        return self.kv.get("general.architecture", "")

    def akey(self, key, default=None):
        """Architecture-scoped key: akey('block_count') -> kv['<arch>.block_count']."""
        return self.kv.get("%s.%s" % (self.arch, key), default)

    def set_file_size(self, size):
        """Cross-check type sizes against offsets; fill sizes of unknown types from the offsets."""
        self.file_size = size
        order = sorted(self.tensors, key=lambda t: t.offset)
        for i, t in enumerate(order):
            end = order[i + 1].offset if i + 1 < len(order) else size - self.data_start
            span = end - t.offset
            if t.nbytes is None:
                t.nbytes = span
            elif t.nbytes > span:
                raise GGUFError("tensor %s (%d B) overlaps the next one (span %d)" % (t.name, t.nbytes, span))

    def total_tensor_bytes(self):
        return sum(t.nbytes or 0 for t in self.tensors)


def parse(fetch, keep_arrays=64):
    r = Reader(fetch)
    if r.read(4) != GGUF_MAGIC:
        raise GGUFError("not a GGUF file")
    version = r.unpack("<I")
    if version not in (2, 3):
        raise GGUFError("unsupported GGUF version %d" % version)
    n_tensors, n_kv = r.unpack("<Q"), r.unpack("<Q")
    if n_tensors > 1 << 20 or n_kv > 1 << 20:
        raise GGUFError("implausible counts")
    kv = {}
    for _ in range(n_kv):
        k = r.string()
        kv[k] = _value(r, r.unpack("<I"), keep_arrays)
    tensors = []
    for _ in range(n_tensors):
        name = r.string()
        nd = r.unpack("<I")
        if nd > 8:
            raise GGUFError("tensor %s has %d dims" % (name, nd))
        dims = [r.unpack("<Q") for _ in range(nd)]
        tid = r.unpack("<I")
        off = r.unpack("<Q")
        tensors.append(Tensor(name, dims, tid, off))
    alignment = kv.get("general.alignment", DEFAULT_ALIGNMENT)
    if not isinstance(alignment, int) or alignment <= 0 or alignment & (alignment - 1):
        raise GGUFError("bad alignment %r" % (alignment,))
    h = Header(version, kv, tensors, r.pos, alignment)
    h.raw = bytes(r.buf[:r.pos])
    return h


def parse_bytes(data, keep_arrays=64):
    return parse(lambda s, n: data[s:s + n], keep_arrays)


def parse_file(path, keep_arrays=64):
    import os
    with open(path, "rb") as f:
        def fetch(s, n):
            f.seek(s)
            return f.read(n)
        h = parse(fetch, keep_arrays)
    h.set_file_size(os.path.getsize(path))
    return h


# --- writer (tests and fixtures only) -------------------------------------------------------------

def _w_str(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def _w_value(v):
    if isinstance(v, bool):
        return struct.pack("<I?", T_BOOL, v)
    if isinstance(v, int):
        return struct.pack("<Iq", T_I64, v) if v < 0 else struct.pack("<IQ", T_U64, v) if v >= 1 << 32 else struct.pack("<II", T_U32, v)
    if isinstance(v, float):
        return struct.pack("<If", T_F32, v)
    if isinstance(v, str):
        return struct.pack("<I", T_STR) + _w_str(v)
    if isinstance(v, (list, tuple)):
        if all(isinstance(x, str) for x in v):
            return struct.pack("<IIQ", T_ARR, T_STR, len(v)) + b"".join(_w_str(x) for x in v)
        if all(isinstance(x, float) for x in v):
            return struct.pack("<IIQ", T_ARR, T_F32, len(v)) + b"".join(struct.pack("<f", x) for x in v)
        return struct.pack("<IIQ", T_ARR, T_I32, len(v)) + b"".join(struct.pack("<i", x) for x in v)
    raise TypeError(type(v))


def write(kv, tensors, alignment=DEFAULT_ALIGNMENT, data=True):
    """Build a GGUF v3 file. tensors: list of (name, dims, type_name). Data is zero-filled."""
    if alignment != DEFAULT_ALIGNMENT:
        kv = dict(kv, **{"general.alignment": alignment})
    out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)))
    for k, v in kv.items():
        out += _w_str(k) + _w_value(v)
    off, sizes = 0, []
    for name, dims, tname in tensors:
        tid = TYPE_BY_NAME[tname]
        size = type_nbytes(tid, dims)
        out += _w_str(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        out += struct.pack("<IQ", tid, off)
        sizes.append(size)
        off = -(-(off + size) // alignment) * alignment
    if data:
        out += b"\0" * ((-len(out)) % alignment)
        out += b"\0" * off
    return bytes(out)

"""Model shape from GGUF headers: which bytes are resident, streamable, lazy rows or MTP heads."""
import re

from . import gguf

GIB = 1 << 30
MIB = 1 << 20

LAYER_RE = re.compile(r"^blk\.(\d+)\.")
EXPERT_RE = re.compile(r"_exps(\.|$)")
LAZY_NAMES = ("per_layer_token_embd", "engram", "ngram_embd", "altup_embd")
MTP_NAMES = ("nextn", ".mtp.", "mtp_")


def _layer(name):
    m = LAYER_RE.match(name)
    return int(m.group(1)) if m else None


class ModelShape:
    """Byte accounting over all shards of one model."""

    def __init__(self, headers, name=""):
        if not headers:
            raise ValueError("no headers")
        h0 = headers[0]
        self.name = name or h0.kv.get("general.name", "")
        self.arch = h0.arch
        a = h0.akey
        self.n_layers = int(a("block_count", 0) or 0)
        self.n_expert = int(a("expert_count", 0) or 0)
        self.n_expert_used = int(a("expert_used_count", 0) or 0)
        self.n_expert_shared = int(a("expert_shared_count", 0) or 0)
        self.n_ctx_train = int(a("context_length", 0) or 0)
        self.n_embd = int(a("embedding_length", 0) or 0)
        self.n_head = _scalar(a("attention.head_count", 0))
        self.n_head_kv = _scalar(a("attention.head_count_kv", self.n_head))
        self.head_k = int(a("attention.key_length", 0) or (self.n_embd // self.n_head if self.n_head else 0))
        self.head_v = int(a("attention.value_length", 0) or self.head_k)
        self.sliding_window = int(a("attention.sliding_window", 0) or 0)
        self.full_attn_interval = int(a("full_attention_interval", 0) or 0)
        self.nextn_layers = int(a("nextn_predict_layers", 0) or 0)
        self.file_type = h0.kv.get("general.file_type")
        self.size_label = h0.kv.get("general.size_label")
        self.split_count = len(headers)

        self.tensors = [t for h in headers for t in h.tensors]
        self.file_bytes = sum((h.file_size or (h.data_start + h.total_tensor_bytes())) for h in headers)
        self.aligned_4k = sum(1 for h in headers for t in h.tensors if (h.data_start + t.offset) % 4096 == 0)
        self.unknown_types = sorted({t.type_id for t in self.tensors if t.type_id not in gguf.GGML_TYPES})

        # dense: read whole every token; expert: routed, streamable; rows: token-indexed tables, one
        # row per token (--row-stream); tables: hashed per-layer / Engram tables (BMoE keeps them
        # mmap'd with random access); mtp: next-token-prediction heads, loaded only with --mtp
        self.bytes = {"dense": 0, "expert": 0, "rows": 0, "tables": 0, "mtp": 0}
        token_indexed_ple = self.arch.startswith("gemma3n")
        self.expert_layer_bytes = {}
        self.types = {}
        has_output = any(t.name == "output.weight" for t in self.tensors)
        mtp_first = self.n_layers - self.nextn_layers if self.nextn_layers else None
        for t in self.tensors:
            n = t.nbytes or 0
            self.types[t.type_name] = self.types.get(t.type_name, 0) + n
            layer = _layer(t.name)
            if any(s in t.name for s in MTP_NAMES) or (mtp_first is not None and layer is not None and layer >= mtp_first):
                cls = "mtp"
            elif EXPERT_RE.search(t.name):
                cls = "expert"
                self.expert_layer_bytes[layer] = self.expert_layer_bytes.get(layer, 0) + n
            elif any(s in t.name for s in LAZY_NAMES):
                cls = "rows" if token_indexed_ple else "tables"
            elif t.name == "token_embd.weight" and has_output:
                # token_embd is read one row per token unless it is tied to the output head
                cls = "rows"
            else:
                cls = "dense"
            self.bytes[cls] += n
        self.has_mtp = self.bytes["mtp"] > 0
        self.has_ple = any("per_layer_token_embd" in t.name for t in self.tensors)
        self.has_engram = any(("engram" in t.name or "ngram_embd" in t.name) for t in self.tensors)
        self.is_moe = self.n_expert > 1 and self.bytes["expert"] > 0

    # --- derived ------------------------------------------------------------------------------
    @property
    def total_bytes(self):
        return sum(self.bytes.values())

    @property
    def expert_entry_bytes(self):
        """Mean bytes of one expert of one layer (all its tensors)."""
        if not self.is_moe:
            return 0
        return self.bytes["expert"] / (len(self.expert_layer_bytes) * self.n_expert)

    @property
    def moe_layers(self):
        return len(self.expert_layer_bytes)

    @property
    def token_demand_bytes(self):
        """Expert bytes one token reads with no cache (the LRU 'token cycle')."""
        if not self.is_moe:
            return 0
        k = min(self.n_expert_used or self.n_expert, self.n_expert)
        return sum(b / self.n_expert * k for b in self.expert_layer_bytes.values())

    @property
    def active_bytes(self):
        """Weight bytes touched per decoded token (dense + routed experts; rows and tables ~0)."""
        return self.bytes["dense"] + self.token_demand_bytes

    def attn_layers(self):
        n = self.n_layers - self.nextn_layers
        if self.full_attn_interval > 1:
            return n // self.full_attn_interval
        return n

    def kv_bytes_per_token(self, kv_type_bytes=2.0):
        """KV cache bytes per context token (f16 default). Sliding-window layers are counted as full:
        an upper bound, the planner states it."""
        if not self.n_head_kv:
            return 0
        return self.attn_layers() * self.n_head_kv * (self.head_k + self.head_v) * kv_type_bytes

    def summary(self):
        return {
            "name": self.name, "arch": self.arch, "layers": self.n_layers, "moe": self.is_moe,
            "experts": self.n_expert, "experts_used": self.n_expert_used, "shared_experts": self.n_expert_shared,
            "file_gib": round(self.file_bytes / GIB, 2),
            "dense_gib": round(self.bytes["dense"] / GIB, 3), "expert_gib": round(self.bytes["expert"] / GIB, 3),
            "rows_gib": round(self.bytes["rows"] / GIB, 3), "tables_gib": round(self.bytes["tables"] / GIB, 3),
            "mtp_gib": round(self.bytes["mtp"] / GIB, 3),
            "expert_entry_mib": round(self.expert_entry_bytes / MIB, 2),
            "token_demand_mib": round(self.token_demand_bytes / MIB, 1),
            "active_gib": round(self.active_bytes / GIB, 3),
            "kv_kib_per_token": round(self.kv_bytes_per_token() / 1024, 1),
            "has_mtp": self.has_mtp, "has_ple": self.has_ple, "has_engram": self.has_engram,
            "split_count": self.split_count, "tensors": len(self.tensors),
            "aligned_4k": "%d/%d" % (self.aligned_4k, len(self.tensors)),
            "types_gib": {k: round(v / GIB, 3) for k, v in sorted(self.types.items(), key=lambda kv: -kv[1])},
            "unknown_types": self.unknown_types,
        }


def _scalar(v):
    """head_count_kv can be a per-layer array; take the maximum (upper bound)."""
    if isinstance(v, list):
        return max(int(x) for x in v) if v else 0
    if isinstance(v, gguf.ArraySummary):
        return 0
    return int(v or 0)

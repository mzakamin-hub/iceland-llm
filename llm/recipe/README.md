# iceland-recipe (M1 + multi-engine selection 0.2)

Planner and recipe tool for iceland-llm (the OnePlus Pad 4 mainline Linux LLM engine). Python 3.11+
standard library only; the studio app calls it with `--json`.

```
iceland-recipe hf search "Qwen3.6-35B-A3B"             # HF search (GGUF repos)
iceland-recipe hf files unsloth/Qwen3-30B-A3B-GGUF      # GGUF files, split sets grouped, LFS sha256
iceland-recipe hf header unsloth/Qwen3-30B-A3B-GGUF --file Qwen3-30B-A3B-UD-Q4_K_XL   # header by range reads
iceland-recipe hf record REPO --file NAME --out x.hdr.gz   # keep the header bytes for offline planning
iceland-recipe probe-device [probe|iceland|bmoe-phone]
iceland-recipe plan REPO --file NAME | --recorded x.hdr.gz | model.gguf  [--device iceland] [--ctx 8192]
               [--spec auto|none|mtp|ngram] [--mode STREAM_MODE] [--write recipe.toml]
iceland-recipe recipe check|args recipe.toml          # validate; print the bmoe-server arguments
iceland-recipe optimize|bench|tune|validate           # later milestones (M3-M5), exit 2
```

The HF token (gated repos only) comes from `HF_TOKEN`, KWallet (`kwallet-query`, folder `iceland-llm`,
entry `huggingface-token`) or the Secret Service; it is never printed or logged. No model data is
downloaded beyond the GGUF header bytes.

## What the planner does

Byte classes per tensor: `dense` (read whole every token), `expert` (`*_exps`, routed, streamable),
`rows` (untied `token_embd`, Gemma 3n PLE: one row per token, `--row-stream`), `tables` (hashed
per-layer / Engram tables: mmap'd random access, never resident), `mtp` (nextn / MTP heads).

Verdict: **fits** (everything + KV in the budget = RAM - desktop reserve - runtime overhead),
**streams** (MoE: dense + rows + KV + minimum cache fit), **no-fit** (incl. not enough disk).

Per stream_mode: cache size, hit rate, missed MiB per token, decode tok/s; the chosen mode is the
fastest lossless mode bmoe-server can run today (an extra option must gain >= 5 %); lossy modes
(`split-2+2`, `hot-bias`) are listed and never chosen; modes that need our patches or a stage gate
are marked and not chosen.

```
t_cpu = active_bytes / decode_bw + token_demand / COPY_BW          (MoE overhead term, streamed MoE)
t_io  = (1 - hit) * token_demand / (storage_seq * IO_EFF)
t     = max(t_cpu, t_io) + (1 - OVERLAP) * min(t_cpu, t_io)
hit   = 1 - (1 - cache / expert_bytes) ** HIT_B                     (LRU: 0 below one token cycle)
```

| Constant | Value | Source |
|---|---|---|
| HIT_B | 5.4 | BMoE benchmarks: Qwen3-30B-A3B cache 2000 MiB 53 %, 4000 MiB 76 % hit |
| IO_EFF | 0.46 | same runs: 225 MiB/token, 3.47 tok/s without / 3.98 with overlap |
| OVERLAP | 0.30 | same runs |
| COPY_BW | 9.5 GB/s | MoE overhead (small per-expert matmuls + routing, no actual copy): same runs, 1/compute 6.2 tok/s beyond weight bandwidth |
| decode_bw (iceland) | 35 GB/s | assumed; stage 0 S0.4 measures it |
| prefill (iceland) | 400 GFLOPS | assumed; stage 0 measures it |
| speculation priors | n-gram x1.29, MTP x0.82 while streaming | BMoE ngram.md / mtp.md (phone) |

`tests/test_plan.py::test_calibration_bmoe_phone` reproduces the BMoE phone run (hit 76 %,
3.98 tok/s) within 15 %. The tablet numbers stay estimates until the stage 0 run replaces the
assumed constants (`plan` lists them under `assumed`).

## Recipe format 1 (TOML)

Sections `[recipe] [model] [engine] [compute] [memory] [io] [speculation] [guards] [predicted]
[measured]`; `io.stream_mode` is one of resident, mmap, odirect-lru, pread-slab, prefetch,
lazy-rows, split-2+2, hot-bias, dsp-fused, gpu-cache. `memory.swap_max` must be 0; guards default
to skin <= 42 C, MemAvailable >= 2 GiB, pause on AC loss, idle exit 10 min. `recipe args` maps a
recipe to bmoe-server flags (every flag checked against `bmoe-cli --describe-params`).

## Multi-engine selection (0.2, design docs/LLM-ENGINE-SELECTION-DESIGN-2026-12-14.md)

```
iceland-recipe registry list|check                          # engines.toml: facts + sources, flags vs recorded --help
iceland-recipe assess --recorded x.hdr.gz --use coding [--profile plain|f5|no-turnip|base|cached|PATH]
iceland-recipe recommend --from DIR --use coding [--floor near] [--top 3]
iceland-recipe make-recipe --recorded x.hdr.gz --use coding --path /var/lib/iceland-llm/models/x.gguf --write r.toml
iceland-recipe recipe check|args r.toml                     # format 1 or 2
iceland-llm-launch NAME                                     # format 2: candidate chain with fallback
```

| Module | Step | What |
|---|---|---|
| `registry.py` + `registry/engines.toml` | D1 | 9 engines (bmoe-cpu/vk, llama-cpu/vk/htp, PR #34660, TensorFold, HexPiston, qwen4-engine); every fact sourced |
| `profile.py` | D2 | device profile v2: each value `measured` / `probed` / `default` / `unknown`; vulkaninfo + S2.4 mapprobe parsers; cache by boot id + kernel; fake boots `plain`, `f5`, `no-turnip` |
| `compat.py` | D3 | file x engine x chip: `ok` / `partial` / `missing:<what>` / `no:<why>`; quality class (prior by bits per weight until our KLD gate); safetensors (NVFP4) headers |
| `plan2.py` | D4 | cost per path (cpu-stream = v1 unchanged, gpu-cache, npu-stream fitted to published points, npu-resident); ranges unless measured |
| `optimize.py`, `recipe2.py`, `choose.py` | D5 | settings grid (cache x drafting), recipe format 2 (`[[candidate]]`), assess / recommend; lossy never a default |
| `launch.py`, `measured.py`, `adapter.py` | D6 | launcher with fallback + status file; measured.db (tablet only, mode 600, no prompts / outputs / identifiers); CLI-engine adapter stub |
| `preview.py`, `tools/browser-preview.py` | D7 | the studio browser's screens as static HTML from the CLI JSON |

Notes:
- The quality floor defaults to `near` (owner, 14 Dec). Without our gate, a quant's class is a prior from its bits per
  weight (>= 4.0 near, >= 2.7 unchecked, below lossy), marked `prior`.
- No disk cap: files that do not fit the free disk are refused with that reason, nothing else is.
- Direct I/O in llama.cpp at our pin is `--load-mode dio` (no environment variable).
- BMoE's KV cache defaults to q8_0 (its parameter table); format 2 recipes name the KV type explicitly, and a
  `lossless` floor forces f16.

## Tests

`python3 -I -m unittest discover -s tests -v` (29 tests). `tests/data/*.hdr.gz` are recorded GGUF
headers (metadata + tensor tables, no weights) of 8 public models; re-record with
`tools/record-fixtures.py`. They stay in the work folder (third-party tokenizer data): not for a
public repo without a look at each model's licence.

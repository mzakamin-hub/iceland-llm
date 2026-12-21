# iceland-llm app (Rust)

The `iceland-llm` app: one binary that starts an inference engine from a recipe, falls back to the next engine
when one fails, and serves one local OpenAI-style API for all of them. This is **phase 1: the core, no UI**.

The Python package in `../llm/recipe` (`iceland_recipe`) is the reference and the test oracle: the Rust port must
give the same answers. It is not changed by this work.

## Layout

```
app/
  Cargo.toml                    workspace
  .cargo/config.toml            aarch64 cross linker (clang 22 + lld, as sh/aarch64-toolchain.cmake)
  crates/iceland-llm-core/      library
    src/power.rs                Everyday / Cool / Performance / Custom profiles (port of power.py)
    src/registry.rs             engines.toml (embedded from ../llm/recipe at build time)
    src/recipe.rs               recipe v2: read (TOML / JSON), validate, candidate_args (port of recipe2.py)
    src/profile.rs              device-profile requirement checks (port of profile.requirement)
    src/launcher.rs             candidate chain: /health wait, 4-token smoke, fallback, status file (launch.py)
    src/http.rs                 minimal loopback HTTP/1.1 client for the launcher
    src/signals.rs              SIGTERM / SIGINT / SIGHUP through a sigwait thread, forwarded to the engine
    src/pyish.rs                Python str() / repr() / truthiness, so arguments and messages match
    tests/golden.rs             compares with the Python output in tests/golden/
    tests/launcher.rs           fake engines: fallback, skipped requirements, smoke failure, signals
  crates/iceland-llm/           the binary
    src/main.rs                 serve / launch / proxy / args / check / power
    src/proxy.rs                API front on 127.0.0.1:8765, /v1/* forwarded to the engine's port
    src/auth.rs                 API key, "reachable from my other devices" rules, rate limit
  tests/gen_golden.py           writes tests/golden/ from the Python reference
  tests/golden/                 recipes (fake model paths), expected command lines, errors, profiles
```

## Build

Rust comes from rustup (`~/.cargo/bin`).

```sh
cd app
cargo build --release                      # host (x86_64)
cargo test                                 # unit, golden and fake-engine tests (python3 runs the fake engines)
rustup target add aarch64-unknown-linux-gnu
cargo build --release --target aarch64-unknown-linux-gnu    # the tablet (Arch Linux ARM, glibc)
```

The cross build links with `clang-22 --target=aarch64-linux-gnu -fuse-ld=lld` against Ubuntu's
`aarch64-linux-gnu` runtime (glibc 2.39, older than Arch ARM's, so the binary runs there). The binary needs only
`libc.so.6` and `libgcc_s.so.1`.

To refresh the golden files after a change in the Python reference:

```sh
python3 -B app/tests/gen_golden.py        # from the repository root
```

## Use

```sh
iceland-llm serve NAME              # recipe ~/.config/iceland-llm/recipes/NAME.toml; engine on 127.0.0.1:8766,
                                    # API on 127.0.0.1:8765/v1
iceland-llm serve NAME --power performance
iceland-llm serve NAME --api-key-file ~/.config/iceland-llm/api-key --reachable 100.x.y.z
iceland-llm launch NAME             # as the Python iceland-llm-launch: engine directly on --port (8765)
iceland-llm proxy --upstream-port 8766
iceland-llm args recipe.toml --candidate 1 --power custom --power-custom knobs.json
iceland-llm check recipe.toml
iceland-llm power performance
```

An NPU candidate is skipped when this user cannot open `/dev/dma_heap/system` read-write (group `npu`;
override the path with `ICELAND_DMA_HEAP`): without it rpcmem falls back to FastRPC's 32-bit window and big
buffers fail.

Exit codes as the Python launcher: the engine's own code (128 + signal when it was stopped), 2 no or bad
recipe, 3 invalid recipe, 4 no candidate started.

The status file `$XDG_RUNTIME_DIR/iceland-llm/NAME.status.json` has the same keys as the Python one (`text` is
e.g. "running on: GPU (bmoe-vk unavailable: exited rc 1)"), plus `api` with the front's addresses.

### API key and network rules (design section 14)

- No key: the API listens on `127.0.0.1` only and accepts only requests from this device whose `Host` is a
  localhost name and whose `Origin` (when a browser sends one) is a local page. This blocks web pages and DNS
  rebinding from using the keyless API.
- With a key (`--api-key-file`, a file with mode 0600, or `ICELAND_LLM_API_KEY_FILE` / `ICELAND_LLM_API_KEY`):
  every request needs `Authorization: Bearer <key>`. The key is never logged and never forwarded to the engine.
- `--reachable ADDR` (repeatable) also listens on that address. It is refused without a key, refused for
  wildcard, loopback and public addresses, accepted for Tailscale (100.64.0.0/10, fd7a:115c:a1e0::/48), and for
  home-LAN addresses only with `--allow-lan`.
- Remote clients are limited to `--rate-limit` requests per minute each (default 60, sliding window; the check
  runs before the key check). Requests from the device itself are not limited.

### Power profiles (design section 15)

Exactly the knobs, names and limits of `power.py`:

| Profile | Threads | `--poll` | NPU wait | NPU power | DSP sleep | FastRPC QoS |
|---|---|---|---|---|---|---|
| `everyday` (default) | up to 4 | 0 | `block` | burst | off | pm |
| `cool` (long sessions) | up to 4 | 0 | `block` | high_performance | off | pm |
| `performance` | up to 6 | 50 | `nap:50` | burst | off | poll:1000 |
| `custom` | a `base` profile plus any knob | | | | | |

Custom knob limits: `threads_max` 1..6, `cpu_poll` 0..100, `npu_wait` block / spin / hybrid:1..1000 ms /
nap:10..5000 us, `npu_power` one of the eight NPU modes, `npu_sleep`, `rpc_qos` off / pm / adaptive /
poll:100..5000. `npu_sleep` with an NPU mode of "balanced" or lower is refused (it stalls decode at ~2 tok/s; above
"balanced" it has no effect). A profile only becomes engine arguments and environment; the app never writes
clocks, governors or thermal settings. `block` needs the 21 Dec 2026 engine build or newer (on b344b48 a blocking
NPU wait gave 2 tok/s). The Hexagon engine runs with `GGML_HEXAGON_MM_SELECT=2` (FP16 HMX): the upstream default
W8A8 path is not near-lossless (K1221: mean KLD 0.016 against 0.0011).

## Crates

| Crate | Licence | Why |
|---|---|---|
| `toml` (+ `toml_parser`, `toml_datetime`, `toml_writer`, `serde_spanned`, `winnow`) | MIT OR Apache-2.0 | recipes and the engine registry |
| `serde_json` (+ `serde_core`, `itoa`, `memchr`, `zmij`) | MIT OR Apache-2.0 | status file, device profile, golden files |
| `httparse` | MIT OR Apache-2.0 | HTTP/1.1 head parsing for the proxy and the launcher's client |
| `libc` | MIT OR Apache-2.0 | `sigwait`, `pthread_sigmask`, `kill` |

No async runtime: the API front uses one thread parked in `accept()` per listener and one short thread per open
request. An idle app has no timers and no polling (measured: 0 CPU ticks over 5 s, about 2.5 MB RSS for the
front alone).

## Phase 2 (next)

- **UI**: Kirigami (QML) driven from Rust with cxx-qt; it links the core crate directly. Screens: running engine
  and "running on" text, the Hugging Face browser (design section 11), Settings -> API key and "Reachable from
  my other devices" (with the clients connected now: `Proxy::clients_now`), Settings -> Performance -> Custom
  with the live panel (design section 15).
- **Code editor**: KTextEditor embedded as a KPart, its AI functions calling the local API.
- **KWallet**: the API key and the Hugging Face token stored in KWallet (TODO in `src/auth.rs`); the key file and
  environment variables go away.
- **`measured.db`**: the launcher keeps each attempt in memory (`Launcher::attempts`); writing them to the SQLite
  database shared with the Python tools comes next.
- Also open: the device-profile probes, planner / optimizer / recommender (D3-D5), adapters for CLI engines
  (hexpiston), keep-alive for API clients, chunked request bodies.

# iceland-llm

On-device LLM engine builds for the OnePlus Pad 4 (SM8850, "iceland") running mainline Linux.

The `llm-engines` workflow builds the inference engines for aarch64 on GitHub's native ARM64 runners:

- [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT): `llama-server`, `llama-bench`, `llama-cli`,
  `test-backend-ops`;
- [BigMoeOnEdge](https://github.com/Helldez/BigMoeOnEdge) (Apache-2.0): `bmoe-server`, `bmoe-cli`,
  `bmoe-iobench`, with SSD expert streaming for large MoE models;
- [fio](https://github.com/axboe/fio) (GPL-2.0): storage benchmarks.

Each is built from its upstream source at a pinned commit, in a CPU variant and a Vulkan variant (Adreno through
Mesa turnip on the device). The jobs run BigMoeOnEdge's own test suite, which uses tiny generated models only, and
check the Vulkan ops on lavapipe. Each job uploads the binaries with a `MANIFEST.sha256` and a `SOURCES.txt`
naming the exact upstream commits.

## Model planner and launcher (`llm/recipe`)

`iceland-recipe` (Python 3.12, standard library only) reads a model file's GGUF header from Hugging Face by HTTP
range requests, checks it against every engine and chip in `iceland_recipe/registry/engines.toml`, estimates the
speed on the device, and writes a recipe: a ranked list of engine candidates with their settings. The launcher
`iceland-llm-launch` starts the first candidate whose requirements are met and falls back to the next one if an
engine fails to start or answer. See `llm/recipe/README.md`.

The unit tests that need recorded model headers skip when those headers are absent: the headers carry the
tokenizer data and chat templates of third-party model repositories, so they are recorded locally and not stored
here.

What this repository does not contain:

- **The Hexagon (NPU) build.** It needs Qualcomm's Hexagon SDK, whose licence does not allow it in public CI or
  repositories, so that build is made locally.
- **Model weights.** Users download models themselves; none are fetched or stored here.

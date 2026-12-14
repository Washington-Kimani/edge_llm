# edge-llm

A lightweight Rust CLI for running local LLMs through [Ollama](https://ollama.com/) or launching [llama.cpp](https://github.com/ggml-org/llama.cpp) directly. It is designed to work on edge devices and Linux servers, reusing established inference runtimes rather than duplicating their model loading or hardware backends.

## What it does

- Runs a model through an installed Ollama CLI, locally or against an Ollama server configured with `OLLAMA_HOST`.
- Starts the llama.cpp web server with conservative defaults: 2,048-token context, one parallel slot, automatic GPU-layer selection, and a loopback-only listener.
- Passes additional backend CLI options through after `--`.

The CLI is written in Rust for a small, single-binary control layer. Model weights, KV cache, activations, and backend workspaces dominate inference memory; the selected runtime and model settings matter much more than the launcher's language. llama.cpp remains the C/C++ inference engine.

## Language and memory-management choice

This is a division of labor, not a claim that one language makes a model fit:

- **C/C++ for inference:** llama.cpp is an actively maintained inference engine with CPU, ARM, CUDA, Metal, Vulkan, and other backend build paths. Reusing its GGUF support, quantized kernels, and hardware-specific implementations is more credible than recreating them in a new language.
- **Rust for the launcher:** ownership and borrowing provide memory-safety guarantees without a tracing garbage collector. The launcher handles process setup and small amounts of metadata; it does not allocate model tensors or sit in the token-generation loop.
- **Python and Go were not selected for the inference path:** Python's object lifetime behavior and Go's garbage collector are relevant to their own heaps, but do not reduce the native backend's model/KV allocations. Python remains useful for experimentation; Go could also serve as a control plane. Neither changes the dominant memory budget here.

The sources do not provide a fair head-to-head benchmark of these languages running the same edge inference workload. The design therefore follows the available runtime ecosystem and memory-management guarantees, then requires actual device measurements instead of attributing inference memory savings to Rust.

## Requirements

- **Ollama mode:** Ollama installed and available on `PATH`; an Ollama service must be running at the selected host.
- **llama.cpp mode:** a recent llama.cpp build providing `llama-server` or the unified `llama server` command, and a compatible local GGUF model file.
- Rust 1.85 or newer only if building or installing from source (Rust 2024 edition).

## Install

### Linux release binary

Maintainers can publish Linux x86_64 and ARM64 release binaries by pushing a version tag matching `Cargo.toml`:

```sh
git tag vX.Y.Z
git push origin vX.Y.Z
```

For this private repository, clone it with your GitHub authentication and set `GH_TOKEN` to a token with contents read access before running the installer. Private release downloads also require Python 3 to resolve the authenticated release asset:

```sh
git clone git@github.com:Washington-Kimani/edge_llm.git
cd edge_llm
export GH_TOKEN="YOUR_GITHUB_TOKEN"
scripts/install.sh
```

The installer places `edge-llm` in `~/.local/bin` by default. Set `INSTALL_DIR` to change the destination. If that directory is not already on your `PATH`, add it in your shell profile.

### Install from a checkout

```sh
cargo install --path . --locked
```

To install directly from the private Git repository, first clone it using your configured GitHub authentication, then run the command above from the checkout.

## Build

```sh
cargo build --release --locked
```

The binary is written to `target/release/edge-llm`.

## Run with Ollama

```sh
ollama serve
edge-llm run --backend ollama --model qwen3:0.6b
```

This runs Ollama's interactive CLI using its default local service. Ollama downloads the model if needed. On a headless server, run `ollama serve` as an Ollama system service, then use the CLI over SSH or in your deployment process.

To connect to another Ollama server, set its `OLLAMA_HOST` value:

```sh
edge-llm run --backend ollama --model qwen3:0.6b --ollama-host 192.168.1.20:11434
```

Ollama mode requires the `ollama` CLI on the machine running `edge-llm`. `--ollama-host` sets `OLLAMA_HOST` for that invocation; omit it to use Ollama's normal local-server configuration. Ollama's HTTP API does not provide authentication by default. Do not expose it directly to the public internet; use a trusted network or a secured proxy.

## Run with llama.cpp

```sh
edge-llm run --model /path/to/model.gguf
```

Open [http://127.0.0.1:8080/](http://127.0.0.1:8080/) in a browser. The process stays in the foreground; press Ctrl+C to stop it.

```sh
edge-llm run --model /path/to/model.gguf --ctx-size 1024 --n-gpu-layers 0
edge-llm run --model /path/to/model.gguf --server /path/to/llama-server --port 8081
edge-llm run --model /path/to/model.gguf -- --jinja
```

The default llama.cpp listener is restricted to `127.0.0.1`. Changing `--host` can expose the local inference API to other machines; only do so on a trusted network and with appropriate access controls.

## Memory and performance

These settings are starting points, not a guarantee that a model fits or runs quickly. Peak memory depends on model architecture, quantization, context/KV cache, backend, and runtime overhead. If loading fails, try a smaller context, then a smaller quantized model; lower GPU offload only if needed. Record the model, runtime build, context, backend, memory use, and tokens/second when comparing devices.

SSD-backed expert paging and layer streaming are intentionally not enabled here: they are experimental, can trade substantial latency and energy for capacity, and need separate quality testing. Model downloads and automatic hardware profiling are not included in this initial version.

## Research references

- [Article: low-VRAM llama.cpp, PyTLLM, and Swap-MoE](https://dmarketertayeeb.com/blog/run-local-llms-low-vram-llama-cpp-pytllm-swap-moe/) — the article itself treats PyTLLM and Swap-MoE results as experimental rather than independently validated.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) and its [build guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) — inference runtime and its platform/backend support.
- [Ollama CLI reference](https://docs.ollama.com/cli), [Linux installation](https://docs.ollama.com/linux), and [API introduction](https://docs.ollama.com/api/introduction) — model execution, server setup, and local API details.
- [Rust: Understanding Ownership](https://doc.rust-lang.org/book/ch04-00-understanding-ownership.html) — memory-safety guarantees without a garbage collector.
- [Python data model](https://docs.python.org/3/reference/datamodel.html#objects-values-and-types) and [Go GC guide](https://go.dev/doc/gc-guide) — runtime object-lifetime mechanisms.
- [LLM in a Flash](https://arxiv.org/abs/2312.11514) — flash-aware loading, windowing, and contiguous reads for limited-DRAM inference.
- [SSD Offloading for LLM MoE Weights Considered Harmful in Energy Efficiency](https://arxiv.org/abs/2508.06978) — an energy analysis of SSD offloading; it is not a benchmark of Swap-MoE.

## Current scope

Release binaries target Linux x86_64 and ARM64 servers. The Rust CLI also builds on macOS and Windows; inference support on those platforms depends on the installed Ollama or llama.cpp runtime.

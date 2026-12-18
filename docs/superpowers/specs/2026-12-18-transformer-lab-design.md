# Transformer Lab — Design Spec

**Date:** 2026-12-18  
**Status:** Approved in conversation; awaiting final review of this document  
**Inspired by:** [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) (concepts & curriculum, not a Python port)

## Goal

Build a **C++20 transformer framework** for studying LLM internals while practicing **Apple Metal** on Apple Silicon. The book guides milestones; the repo is a **general library + demo/test spine**, not chapter-numbered folders.

## Non-goals (v0)

- No Python/uv runtime or book chapter directory tree
- No full training loop, checkpointing, or production serving
- No CUDA / Vulkan backends
- No keeping the existing CMake Metal scaffold (greenfield replace)

## Architecture

```
transformer-lab/
├── MODULE.bazel / BUILD.bazel / .bazelrc
├── Makefile                 # make build | test | demo | clean
├── README.md
├── docs/
│   ├── roadmap.md           # book topics → framework milestones
│   └── superpowers/specs/   # this design
├── transformer/             # core library
│   ├── core/                # Tensor, Device, Error
│   ├── data/                # Tokenizer interface + simple stub
│   ├── ops/                 # matmul, softmax, layernorm (CPU + Metal)
│   ├── nn/                  # Linear, MHA, FFN, Block, GPTModel
│   ├── gpu/                 # Metal context, buffer, pipeline, queue
│   └── BUILD.bazel
├── shaders/                 # .metal kernels → metallib via Bazel
├── apps/
│   └── demo_main.cpp        # make demo
└── tests/                   # GoogleTest; CPU always; Metal when available
```

### Device model

- `Device::CPU` and `Device::Metal`
- Every public op has a **CPU reference** implementation
- Metal path is selected when `Device::Metal` is requested and the context initializes successfully
- Tests compare Metal vs CPU within a float tolerance for ops that have GPU kernels

### Library surface (v0)

| Area | Contents |
|------|----------|
| `core/` | Row-major `Tensor` (float), shape helpers, `Device`, basic `Error`/`Result` |
| `ops/` | `matmul`, `softmax`, `layernorm` — naive CPU; Metal kernels for at least one op in v0 |
| `nn/` | `Linear`, `MultiHeadAttention`, `FeedForward`, `TransformerBlock`, `GPTModel` — forward-only |
| `data/` | `Tokenizer` interface + char/byte-level stub for demos |
| `gpu/` | Metal device/context, shared buffers, pipeline load from metallib, command queue |

### Demo (`make demo`)

- Build a tiny GPT config, run one forward pass
- CLI flag `--device=cpu|metal` (default: metal if available, else cpu)
- Print device used, output tensor shape, and a short “alive” line

### Tests (`make test`)

- Tensor basics (shape, size)
- Softmax rows sum ≈ 1
- Matmul on a hand-checked 2×2
- When Metal is available: GPU op matches CPU within tolerance

## Build system

- **Bazel** with bzlmod (`MODULE.bazel`)
- C++20, GoogleTest from the Bazel Central Registry
- Metal: compile `.metal` → air → metallib via `xcrun` genrules / a small helper rule; link frameworks on macOS (`Metal`, `Foundation`, `QuartzCore` as needed)
- **Makefile** facade:
  - `make build` → `bazel build //...`
  - `make test` → `bazel test //tests/...`
  - `make demo` → `bazel run //apps:demo`
  - `make clean` → `bazel clean`
- **CI:** macOS workflow runs Bazel build + test (replace CMake workflows)

## Migration / cleanup

Delete the current CMake/Metal playground tree in the same change set:

- `CMakeLists.txt`, `cmake/`
- `include/`, `src/`, `apps/*` (old), `tests/*` (old), `benchmarks/`, `shaders/*` (old)
- CMake-oriented scripts; replace CI YAML

Keep `LICENSE`. Rewrite `README.md` for the new layout. Rewrite `docs/roadmap.md` as book→milestone mapping; drop or trim obsolete CMake/Metal architecture docs that contradict this spec.

## Success criteria (v0)

1. Fresh clone: `make build`, `make test`, `make demo` succeed on Apple Silicon with Bazel installed
2. Demo runs on CPU; on Metal when the device initializes
3. At least one Metal op is exercised in tests against the CPU reference
4. Repo structure matches this document; no leftover CMake entry points

## Later (out of v0 scope)

- FlashAttention-style tiled kernels, RoPE, full training, benchmarks, more book milestones in `docs/roadmap.md`
- Extra practice ideas after finishing the book curriculum

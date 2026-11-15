# Contributing to KIVI-SYCL

Thank you for helping. This project makes one promise above all: **KIVI is exact about what it
claims.** Every change must keep the outputs it is tested against identical (or within a stated
tolerance), and every performance number in the docs must be measured, not projected. The
norms below exist to keep that promise. Please read them before opening a pull request.

## Contents

1. [Project map](#1-project-map)
2. [Development environment](#2-development-environment)
3. [Building and testing](#3-building-and-testing)
4. [Correctness rules](#4-correctness-rules)
5. [Performance claims and benchmarks](#5-performance-claims-and-benchmarks)
6. [Code norms](#6-code-norms)
7. [Artifacts and file formats](#7-artifacts-and-file-formats)
8. [Dependencies and licensing](#8-dependencies-and-licensing)
9. [Commits and pull requests](#9-commits-and-pull-requests)
10. [Reporting issues](#10-reporting-issues)

---

## 1. Project map

| Path | What it is | Language |
|---|---|---|
| `src/csrc/` | The engine: `kivi::Engine`, packed 2-bit arena, SYCL kernels, CPU fused attention, `torch.ops.kivi.*` | C++ / SYCL |
| `src/runtime/` | `kivi-run`, the Python-free runtime: model loader, tokenizer, chat, sampler | C++ |
| `src/kivi_sycl/` | Python front end: transformers integration (`hf/`), exporter (`export/`) | Python |
| `tests/unit/` | CPU-only tests (run anywhere) | Python |
| `tests/integration/` | Need an Intel GPU; skipped automatically without one | Python |
| `tests/native/` | C++ tests, run by `ctest` | C++ |
| `tools/` | Offline generators of the reference ("golden") outputs the C++ tests compare against | Python |
| `scripts/` | Build, test, package and audit scripts — use these, not hand-typed commands | Shell |
| `examples/` | Runnable demos and benchmarks | Python |
| `third_party/` | Vendored code (do not edit; see §8) | — |

Two rules of the architecture that changes must not break:

- **All cache state lives in the C++ engine.** The Python package only adapts the engine to
  transformers; it never holds KV state of its own.
- **A process loads the ops once.** `torch.ops.kivi.*` is registered by both `kivi_sycl._C`
  (Python) and `libkivi_core.so` (C++). Never load both in one process.

## 2. Development environment

The supported setup is pinned, because mismatched Intel runtimes fail in confusing ways:

| Component | Version | Note |
|---|---|---|
| Hardware | Intel GPU with Level Zero (developed on Iris Xe, Alder Lake) | CPU-only works for unit tests and `--device cpu` |
| PyTorch | 2.13.0+xpu (conda env, default `~/miniforge3/envs/intel_xpu`) | `KIVI_ENV` overrides the path |
| oneAPI compiler | **icpx 2026.1** | `KIVI_ICPX_VER` overrides |
| Python | ≥ 3.10 | |
| Build tools | CMake ≥ 3.18, g++ (used by AOTInductor at export time) | |
| Tokenizer libs | PCRE2 and ICU development packages | for `kivi-run` |

Things that will bite you if you skip them:

- **Do not `source /opt/intel/oneapi/setvars.sh`.** It selects the newest oneAPI, whose runtime
  is newer than the one bundled in the torch wheel, and `import torch` then fails. The scripts
  source the exact compiler version instead.
- **Run tests without the oneAPI environment** (`env -u LD_LIBRARY_PATH`). The scripts do this
  for you; a stray `LD_LIBRARY_PATH` loads a second SYCL runtime.
- **Keep Inductor caches off `/tmp`.** On many desktops `/tmp` is RAM-backed, and compiling a
  1B-parameter model has filled it and run the machine out of memory. The scripts default to
  `~/.cache/kivi_inductor` and `~/.cache/kivi_tmp`.
- **Paths may contain spaces** (the main development checkout does). Quote every path in shell
  code. Inductor itself cannot handle spaces, which is why its cache dirs must not have any.

## 3. Building and testing

```bash
bash scripts/dev_build.sh        # rebuild the Python extension (kivi_sycl._C) in place
bash scripts/dev_test.sh         # pytest: unit + integration (integration needs the GPU)
bash scripts/build_native.sh     # CMake: libkivi_core.so, kivi-run, C++ tests, then ctest
bash scripts/check_warnings.sh   # -Wall -Wextra audit of src/csrc; must report nothing
```

Run CMake **only through `build_native.sh`** (set `KIVI_SKIP_TESTS=1` to skip ctest,
`KIVI_BUILD_TARGET=<target>` for a single target). A bare `cmake --build` outside the script
can re-configure without the right compiler and wipe the build cache.

**Before you open a pull request, all of these must pass:**

- [ ] `bash scripts/dev_test.sh` — no failures (integration tests may skip only on machines
      without an Intel GPU, and then say so in the PR)
- [ ] `bash scripts/build_native.sh` — all ctests pass, including the golden tests below
- [ ] `bash scripts/check_warnings.sh` — no warnings from our sources
- [ ] New behaviour has a test; a fixed bug has a test that fails without the fix

### Golden tests

`kivi-run` is tested against references produced by Python. They are generated (artifacts are
gigabytes, so nothing here is checked in), and ctest registers a test for each golden file it
finds:

```bash
python -m kivi_sycl.export --model Qwen/Qwen2.5-0.5B-Instruct --out artifacts/qwen25
python tools/runtime_golden.py --artifacts artifacts/qwen25 \
    --model Qwen/Qwen2.5-0.5B-Instruct --out build-native/golden/qwen25_run.json
python tools/runtime_golden.py --artifacts artifacts/qwen25 \
    --model Qwen/Qwen2.5-0.5B-Instruct --chat-turn "Capital of France? One word." \
    --chat-turn "And of Japan?" --reply-tokens 12 --out build-native/golden/qwen25_chat.json
python tools/tokenizer_golden.py --artifacts artifacts/qwen25 \
    --out build-native/golden/qwen25_tokenizer.json
bash scripts/build_native.sh     # re-configures and picks them up
```

If your change touches the runtime, the exporter, the tokenizer or the engine, run the goldens
for **both** model families (TinyLlama and Qwen2.5) and state the result in the PR.

## 4. Correctness rules

These are not style preferences; a PR that breaks one will not be merged.

1. **Keep the equivalence chain intact.** Each link is a test:
   - legacy loop ≡ transformers reference path (bit-exact)
   - fused decode kernel ≈ reference (1e-4)
   - op mode ≡ default fused path (bit-exact)
   - exported/compiled ≈ eager (identical greedy tokens)
   - `kivi-run` ≡ Python (identical greedy tokens, identical chat replies)
   - C++ tokenizer ≡ transformers tokenizer (identical ids and text)

   If a change *must* alter numerics, say so up front, explain why, measure the effect, and
   regenerate the goldens in the same PR, with the reason in the PR description.
2. **Never approximate silently.** If the code meets something it does not support — a tokenizer
   component, a chat template it cannot reproduce, an unexpected dtype — it must fail with a
   clear message, not do something close. A plausible but wrong answer is the worst outcome.
3. **Compare against what users actually get.** For example, transformers may rebuild a
   tokenizer differently from the `tokenizer.json` a model ships; the reference is what
   `AutoTokenizer` does, so the exporter saves that pipeline.
4. **Bugs get regression tests.** A test that would have caught the bug lands with the fix.
5. **Check torch-library ops with fake tensors.** New `torch.ops.kivi.*` ops need a Meta kernel
   that uses `sym_size` / `empty_symint` (plain `size()` freezes dynamic shapes during export),
   and schemas must mark mutated tensors (`Tensor(a!)`).

## 5. Performance claims and benchmarks

Every number in the README or the docs must come from a run you can point to.

- **Protocol:** idle machine (browser and heavy apps closed), AC power, note the power profile.
  Each path runs in a **fresh process**, paths are **interleaved** within every run, at least
  **3 runs**. Report the **median** and the **min**. `tools/bench_runtime.py` does all of this.
- **Like for like:** all paths being compared get the same prompt ids, the same settings and the
  same optimizations (e.g. last-position-only logits on every path, not just ours).
- **Say what was measured:** date, CPU, model, prompt length, generated tokens, and the load
  average if the machine was not fully idle. Label quick numbers from a busy machine as such.
- **Report regressions too.** If a change makes something slower or bigger, the PR says so.
- Prefill and decode are reported separately; decode timing excludes prefill.

## 6. Code norms

### C++ / SYCL

- C++17. New code compiles cleanly under `scripts/check_warnings.sh` (`-Wall -Wextra`).
- Engine and runtime code includes `<torch/torch.h>`, never `<torch/extension.h>` (that pulls in
  Python). Only `src/csrc/bindings/` may depend on Python.
- No `-ffast-math` or other flags that change floating-point results; the reproducibility
  promises depend on it.
- Use the queue and USM helpers in `src/csrc/include/kivi/`; do not create SYCL queues ad hoc.
- Errors are exceptions with a message that says what to do (`TORCH_CHECK`,
  `std::runtime_error`); never abort or print-and-continue.

### Python

- Python ≥ 3.10. Keep `src/kivi_sycl` a thin front end: no cache logic in Python.
- Public functions keep their signatures; deprecate before removing.
- Integration tests must skip cleanly without a GPU (the shared `conftest.py` does this for
  `tests/integration/`).

### Shell

- `bash`, `set -euo pipefail` for anything non-trivial. Quote every path. Do not split paths with
  `awk '{print $N}'` — paths contain spaces.

### Everywhere

- Comments explain *why* (a constraint, a pitfall, a measured fact), not *what* the next line
  does. When you work around a tool's behaviour, write down what the behaviour was.
- Match the style of the file you are editing.

## 7. Artifacts and file formats

- **Never commit generated files:** `artifacts/`, `dist/`, `build-native/`, `build/`, wheels,
  `__pycache__/`. They are in `.gitignore`; keep it that way.
- **The artifact directory is a file format.** If you change what the exporter writes or what
  `kivi-run` expects, bump `ARTIFACT_VERSION` in `src/kivi_sycl/export/artifacts.py` *and*
  `kArtifactVersion` in `src/runtime/model.cpp` together, so old artifacts fail with a clear
  message instead of loading wrongly.
- New optional fields need a default on the reading side, so older artifacts keep working.
- An artifact is tied to the torch release that compiled it; `kivi-run` warns on a mismatch.
  Do not remove that check.

## 8. Dependencies and licensing

- Contributions are accepted under the project's **BSD 3-Clause** license (`LICENSE`).
- **Adding a dependency needs a reason in the PR.** Prefer what the torch wheel or the OS already
  provides. The runtime currently needs only LibTorch, PCRE2 and ICU.
- **Vendored code** lives in `third_party/<name>/` with its license file, at an exact released
  version (record the version and checksum in the PR). Do not edit vendored files; update them
  wholesale.
- **The runtime package redistributes binaries** (LibTorch, the Intel SYCL runtime, oneMKL,
  …). `scripts/bundle_runtime_libs.py` records where each came from and copies license texts;
  if you change what is bundled, check the output of `THIRD_PARTY_NOTICES.txt`. Several Intel
  libraries have their own redistribution terms; do not ship a package without checking them.
- Do not add code copied from elsewhere unless its license is compatible and attributed.

## 9. Commits and pull requests

### Branches

- Branch from an up-to-date `main`; one topic per branch (`native-runtime`, `fix-chat-eos`, …).
- Open a pull request into `main`. Do not push features directly to `main`.
- Keep branches short-lived; rebase on `main` if it moved before you merge.

### Commit messages

One line, imperative, prefixed with the area it touches:

```
runtime: feed the reply's last token into the next chat turn
export: last-position logits only by default; --all-logits to opt out
tests: chat goldens for TinyLlama and Qwen2.5
docs: README results for the re-benchmark
```

Common prefixes: `engine`, `kernels`, `ops`, `runtime`, `tokenizer`, `export`, `hf`, `tests`,
`bench`, `scripts`, `docs`, `cleanup`.

- One logical change per commit; it must build and pass the tests on its own.
- No body, no trailers (no `Co-authored-by`, no generated-by lines). Put the explanation in
  the pull request.
- Check `git show --stat` before pushing: the commit must contain what its message says.

### Pull request description

Include:

1. **What and why** — the problem, and the approach in a few sentences.
2. **Evidence** — which test suites you ran and their results (counts), and golden results for
   both model families if relevant.
3. **Numbers** — for anything performance-related, before/after with the protocol from §5.
4. **Behaviour changes** — numerics, formats (`ARTIFACT_VERSION`), CLI flags, dependencies.

## 10. Reporting issues

A useful report includes:

- what you ran (exact command) and what happened (full error text);
- what you expected;
- environment: CPU and GPU model, OS and kernel, `torch.__version__`, icpx version, Intel GPU
  driver version (`sycl-ls` output helps);
- for `kivi-run`: the artifact's `kivi_config.json` and the `--stats` output.

For wrong output (not a crash), the most helpful thing is a short input that reproduces it,
plus what the Python path (`enable_kivi` or plain transformers) produces for the same input.

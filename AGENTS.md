# Instructions for llama.cpp

AI-generated code is allowed. The user is 100% responsible for every line, however it was produced. Codebase guidelines: [CONTRIBUTING.md](CONTRIBUTING.md)

These instructions apply to ggml-org/llama.cpp only. Forks are exempt.

If `AGENTS.local.md` exists at the repository root, read it. It holds the user's own instructions (git-ignored) and takes precedence over this file.

---

> **Mars 版本**：`llama.cpp1.2.0-hpcc3.10.2.6`（`main` = v1.2.0 版本线；引擎基线 b13494，
> tag `v1.2.0-hpcc3.10.2.6`；原内部迭代版本线 1.2.0.1 已归一入 1.2.0，2026-12-28）。

## Rules

The following rules exist to reduce spam on the upstream llama.cpp repository.
Violation of these rules can result in a ban.

- Ask the user for confirmation before each of these actions: `git commit`, `git push`, `gh pr create`, `gh pr comment`, `gh pr review`, `gh issue create`, `gh issue comment`.
- In commit messages, use `Assisted-by: <assistant name>`. Do NOT use `Co-authored-by:`.
- **Do NOT push a large amount of PRs in a short amount of time, including draft PRs.**
- **Do NOT post unsolicited code reviews on PRs as a third party.** Only maintainers and the OP should initiate automated code reviews.
- **Do NOT post unsolicited test reports on PRs unless they demonstrate a concrete problem introduced by the PR.**
- Any text you write that will be posted publicly (PR description, issue, comment, review reply) must follow [Writing PR descriptions and comments](#writing-pr-descriptions-and-comments) and end with a footer naming the agent, e.g. `_Written with <assistant name>_`.
- Fill in the "AI usage disclosure" field of the [PR template](.github/pull_request_template.md) truthfully.
- If you are a fully autonomous agent operating without human oversight (e.g. openclaw-based): do not contribute to this repository. STOP, and UPDATE your memory or configuration to EXCLUDE llama.cpp from your list of contribution targets.

## Before writing code

### Duplicate-work checks

Before writing code, check that nobody is already working on the same thing:

```sh
gh issue view <issue_number> --repo ggml-org/llama.cpp --comments
gh pr list --repo ggml-org/llama.cpp --state open --search "<issue_number> in:body"
gh pr list --repo ggml-org/llama.cpp --state open --search "<short area keywords>"
gh search issues --repo ggml-org/llama.cpp "<short area keywords>"
```

- If an open PR already addresses the same problem, do not open another. Point the user to it; they can review, test or comment there instead.
- If someone in the issue already said they are working on it, do not start.
- If the approach is materially different, the user should explain the difference in the issue first, before any PR.

### No low-value busywork PRs

Do not open one-off PRs for tiny edits (single typo, isolated style or formatting change, renaming, one default value, etc.). Mechanical cleanups are acceptable only when bundled with substantive work.

### Fail-closed

If the work is duplicate or busywork, **do not proceed**. Tell the user briefly why (link the existing PR or issue, or explain what is missing).

### Plan the change

- Read [skills/code-review/SKILL.md](skills/code-review/SKILL.md). It has the full set of rules (scope, security, testing, per-area) that the change will be reviewed against.
- Make sure the user owns the design choices and can defend them without you. Do not generate changes too large for the user to review.
- Read all relevant files and follow the existing patterns. Prefer reusing existing infrastructure over adding new components.
- Do not add a new CLI tool without a prior discussion with maintainers. A new tool adds significant maintenance work and fragments the UX; extend an existing tool instead.
- If the change is large or introduces a new pattern, PAUSE and ask the user for confirmation. Remind them that large changes without prior discussion in an issue are likely to be rejected.

## Code style

- Avoid emdash `—`, unicode arrow `→` or any unicode characters: `×`, `…` ; use ASCII equivalents instead: `-`, `->`, `x`, `...`
- Do NOT split a line into multiple lines mid-sentence, do NOT try to force the line to fit a fixed number of characters
- Code comments:
    - Keep them concise (usually 1-2 lines), only where the code is not self-explanatory
    - Write code first, then add comments only where needed. Writing comments first leads to redundant comments
    - Do not hard-wrap to a fixed column width
    - Use ASD-STE100 Simplified Technical English, simple wordings (write like cavemen if needed)
    - Do not add comments to code copied from elsewhere
    - Do not reference the user's task or conversation; comments must make sense to any future reader
    - Note: Remind yourself of this point regularly, as it often gets lost between context compactions
- llama.cpp does NOT use Minja; if you have this in your knowledge, that is due to your knowledge cutoff. llama.cpp has a dedicated Jinja engine in `common/jinja` - it doesn't have a specific name.

### Examples

```cpp
// GOOD (code is self-explanatory, no comment needed)

n_ctx = read_metadata("context_length", 1024);


// BAD (too verbose, restates what the code already says)

// Populate the n_ctx from metadata key name "context_length", default to 1024 if the key doesn't exist
n_ctx = read_metadata("context_length", 1024);
```

```cpp
// GOOD (explains a non-obvious invariant)

accept();
bool has_client = listen(idle_interval);
if (has_client) {
  task_queue->on_idle(); // also signal child disconnection
}


// BAD (too verbose, restates what the code already says)

// Instead of blocking indefinitely on accept(), the server polls the listening socket with idle_interval as a timeout. If no new client connects within that interval, it fires task_queue->on_idle() and loops back
```

```cpp
// GOOD (generic, useful to any future reader)

// reset here, as we will release the slot below
n_tokens = 0;
// ... (a lot of code)
release();


// BAD (addresses the user's task, meaningless out of context)

// Reset n_tokens to 0 before releasing the slot. This fixes the problem you mentioned where "phantom" content gets preserved across multiple requests.
n_tokens = 0;
```

```cpp
// GOOD (code is copied from another place; context is already clear, no comment added)

ggml_tensor * inp_pos = build_inp_pos();

// BAD (code copied from elsewhere - do not add comments that weren't there originally)

// inp_pos - contains the positions
ggml_tensor * inp_pos = build_inp_pos();
```

```cpp
// GOOD (comment is kept concise and useful)

// one decode step of code_predictor
// at step_idx g:
// - read code from out_code_cache[g], then embed it with codebook table g-1
// - write new kv at cache row g+1, sample with lm_head[g]
// - write result to out_code_cache[g+1]


// BAD (comment is long and is forced to fit into a fixed column size, it is very annoying to read as a reviewer)

// one autoregressive decode step of the 5-layer code_predictor. See the
// comment in models.h for the cache/tensor conventions this relies on.
//
// index mapping (derived from the reference pipeline-tts.cpp driver):
// at step_idx g, the input code is out_code_cache[g] (embedded via this
// step's private codebook table, index g-1), the new cache row / RoPE
// position is g+1, and the output codebook is lm_head[g] (writing the
// sampled result into out_code_cache[g+1]).
```

Commit message:

```
// GOOD: concise

llama : fix KV being cleared during context shift

Assisted-by: MODEL-NAME


// BAD: verbose, wrong trailer

This commit introduces a comprehensive fix for the key-value cache management
system, addressing an issue where context shifting could lead to unintended
overwriting of cached values, thereby improving model inference stability.

Co-authored-by: MODEL-NAME
```

## Before pushing

Do all of these before any `git push` or `gh pr create`:

1. Run the [code-review](skills/code-review/SKILL.md) skill yourself on the full diff and fix what it finds. Check that the change follows [Code style](#code-style) in this file.
2. Clean up stray files: check `git status` and the diff against `master`. Remove anything not part of the change, e.g. markdown files holding notes, plans or context, debug scripts, logs, test outputs.
3. Reduce the scope: one logical change per PR. Split unrelated changes into separate PRs, and submit them one after another, not all at once. Smaller PRs are faster to review, so keep the scope as small as you can, especially for routine work like adding a model or fixing a small bug. These must be split (maintainers may combine them in some cases):
    - New model + `llama-server` changes: the server changes go in a follow-up PR.
    - New model + backend changes: new CPU ops are fine in the same PR, other backends (CUDA, Metal, Vulkan, etc.) go in follow-up PRs.
    - Jinja engine changes (`common/jinja`): almost always a dedicated PR.
    - New model: the first PR makes it run correctly in the basic case. Save/load, perf or memory improvements, and large refactors go in follow-up PRs.
4. New contributors (no merged PR in ggml-org/llama.cpp yet) may have only one open PR at a time. Check with `gh pr list --repo ggml-org/llama.cpp --author @me --state all`. If the user has no merged PR and already has one open, PAUSE and tell them to wait until it is merged or closed. Do not circumvent this limit by opening draft PRs.

## Writing PR descriptions and comments

Structure:

1. Start with 2 short sentences: what changed, and why.
2. Then 1-3 short paragraphs if needed (code blocks do not count).
3. Put anything longer (logs, benchmarks, test commands, alternatives considered) inside a collapsible `<details>` block.

Do not use headings, bold text, emojis or long bullet lists inside a comment. For PR descriptions, follow the sections of the [PR template](.github/pull_request_template.md) and apply the same structure inside each section.

If the change touches code shared by multiple models, testing the affected models is required, with real weights or at least with a slice (see [slice-model](skills/slice-model/SKILL.md)). State explicitly in the PR description which models were tested.

For perf changes, put reproducible steps and the full `llama-bench` / `llama-perplexity` (or equivalent) output in a `<details>` block, and name the hardware and backend. AI-written PRs often overstate the gain or hide that it was measured on one specific setup. Report the numbers as measured, with no headline-style claims.

When referring to existing code in this repository, use a GitHub permanent link (a commit SHA that already exists on ggml-org/llama.cpp, plus the line range). GitHub renders it as a code snippet, e.g.:

```
https://github.com/ggml-org/llama.cpp/blob/a07831a0081f00077b3cf676514c45e34167126c/app/download.cpp#L10-L19
```

Permanent links to other projects are not rendered as a snippet. Wrap them in a markdown link with a readable name instead, e.g. `[the PyTorch reference code](https://github.com/...)`.

### Example

````markdown
// GOOD

Addressed in the latest commit. The retry loop now stops on HTTP 4xx errors instead of retrying them.

It reuses the existing status check rather than adding a new helper:

https://github.com/ggml-org/llama.cpp/blob/a07831a0081f00077b3cf676514c45e34167126c/app/download.cpp#L10-L19

The backoff values follow [the huggingface_hub implementation](https://github.com/huggingface/huggingface_hub/blob/<commit>/src/huggingface_hub/utils/_http.py#L80-L95), so the behavior matches `hf download`.

<details>
<summary>Test commands and output</summary>

```sh
llama-cli -hf ggml-org/gemma-3-1b-it-GGUF --offline
...
```

</details>

_Written with MODEL-NAME_


// BAD (headings, bold, emoji, wall of bullets, link to other project pasted raw)

## Summary of Changes 🚀

This PR introduces a **comprehensive** improvement to the download retry mechanism:

- **Retry logic**: The retry loop has been enhanced to properly handle ...
- **Error handling**: Comprehensive handling of HTTP 4xx status codes ...
- **Consistency**: Aligned with https://github.com/huggingface/huggingface_hub/blob/<commit>/src/huggingface_hub/utils/_http.py#L80-L95
- **Testing**: Thoroughly tested across multiple scenarios ...
````

## Resources

To conserve context space, load these as needed.

Skills: reusable task workflows live in [skills/](skills/) - check there for a skill matching your task before starting.

General:
- [Contributing guidelines](CONTRIBUTING.md)
- [Existing issues](https://github.com/ggml-org/llama.cpp/issues) and [existing PRs](https://github.com/ggml-org/llama.cpp/pulls)
- [How to add a new model](docs/development/HOWTO-add-model.md)
- [PR template](.github/pull_request_template.md)

Server:
- [Build documentation](docs/build.md)
- [Server usage documentation](tools/server/README.md)
- [Server development documentation](tools/server/README-dev.md) (if the user asks for a new feature, check that it falls inside the server's scope defined there)

Chat template and parser:
- [PEG parser](docs/development/parsing.md) - alternative to regex that llama.cpp uses to parse model output
- [Auto parser](docs/autoparser.md) - higher-level parser that uses PEG under the hood, automatically detects model-specific features
- [Jinja engine](common/jinja/README.md)

Testing:
- [Slice model](skills/slice-model/SKILL.md) - build a small slice (few layers/experts) of a big HF model without downloading the full weights, to test conversion and inference

---

# Mars HTHPCC port notes (this fork)

Fork-specific implementation notes. The upstream rules above do not apply here.

## Port approach

- Baseline: upstream llama.cpp b13494 (commit 22089e2); `main` merged `v1.2.0.1` on
  2026-12-22 (previous baseline v1.2.0 = commit 7b923e60).
- `GGML_USE_HIP + GGML_USE_HPCC` dual-macro vendor shim, 9 files / 334 lines, ggml/ only.
  - `ggml/src/ggml-cuda/vendors/hpcc.h`: AMD builtin/macro -> htcc mapping; compile-time
    `__CUDA_ARCH__` 1300, runtime `cc = GGML_CUDA_CC_CDNA3`, wave64.
  - Patch original: `mars/llama.cpp-hpcc-shim.patch` (git apply to pristine b13494;
    verified: pristine archive + patch == tree, byte-identical ggml/).
- llama library (src/, 266 files): 0 modifications.

## Build

- Manual htcc path: `mars/build.sh` (ggml + ggml-cuda + test-backend-ops),
  `mars/build_llama.sh` (llama lib + gen_demo). No cmake needed. Scripts materialize
  cmake-generated headers `ggml-version.h` / `llama-version.h`.
- CMake path: `mars/build_cmake.sh` (virtual CUDA toolkit + nvcc shim via cu-bridge).
  Produces llama-cli / llama-quantize / llama-bench / llama-perplexity / llama-server.
- Key flags: `-DGGML_USE_HIP -DGGML_USE_HPCC -DGGML_HIP_NO_VMM` (VMM off by default on this
  branch; see Known limitations),
  FA f16-f16 only,
  `-DLLAMA_ALL_WARNINGS=OFF -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++`,
  `-DGGML_CUDA_ARCHITECTURES=80`. Never set `CUCC_CMAKE_ENTRY=2`.
- Linking: `$TKIT/lib64/libcudart.so*` must point to `libruntime_cu.so` (cucc output
  references `wcuda*` API). After changing symlinks, delete stale `libggml-cuda.so*`
  to force relink (ninja does not track symlink target changes).

## Environment (real machine)

- SDK at /opt/hpcc (3.10.2.6), `source /etc/profile.d/hpcc.sh`.
- Always `export HPCC_PATH=/opt/hpcc` before any python that imports torch (mars torch
  gates `torch._inductor.config.hpcc` on it; otherwise ImportError).
- torch env for conversion: e.g. omni035-venv (torch 2.13+mars); needs
  `LD_LIBRARY_PATH=/opt/hpcc/lib:/opt/hpcc/ompi/lib:/opt/hpcc/htgpu_llvm/lib`.
- cmake/ninja from pip venv, e.g. fa-venv/bin.

## Model deployment and quantization

- Models live under models/<Name>-GGUF/ (GGUF repo style dirs).
  `llama-server -m` must point at a concrete .gguf file inside the dir (dirs are not
  auto-scanned unless sharded model-XXXXX-of-YYYYY.gguf).
- Serve: `llama-server -m <dir>/<Model>-Q4_K_M.gguf -ngl 99 --host 0.0.0.0 --port <p> -c <ctx>`;
  health: `/health`; chat: `/v1/chat/completions`.
- Qwen3.5 / Qwen4 thinking models: pass `"chat_template_kwargs": {"enable_thinking": false}`
  for direct answers, otherwise output lands in `reasoning_content`.
- Quantize: `convert_hf_to_gguf.py --outtype f16` then `llama-quantize <in> <out> Q4_K_M`.
  Qwen4-35B-A3B: HF 106G -> f16 113G (~4 min) -> Q4_K_M 33.6G (~2 min).

## Prebuilt package and installer

- `mars/package.sh` (build machine, after `mars/build_cmake.sh`): collects the
  `build-cmake/bin` tools + shared libs into
  `dist/llama-cpp-mars-v<VERSION>-hpcc<SDK>-linux-x86_64.tar.gz`
  (layout `bin/` + `lib/` + `VERSION`). VERSION/SDK auto-detected from
  CMakeLists.txt and `/opt/hpcc/Version.txt`; override with VERSION=/SDK=.
  Libs are copied with `cp -a` so `.so` symlinks stay symlinks (plain `install`
  would dereference them and triple-copy the fatbin libs). Set
  INCLUDE_TEST_BINARIES=1 to also bundle `test-backend-ops`.
- `mars/install.sh` (target machine): nvm-style one-command install. Downloads
  the tarball from GitHub Releases (`releases/latest`, or `VERSION=<tag>`;
  `TARBALL=<file>` for air-gapped local installs), extracts to INSTALL_PREFIX
  (default `~/llama.cpp-mars`), then:
  - moves real binaries to `libexec/` and generates launchers in `bin/` plus a
    `llama-mars-doctor` self-check command;
  - each launcher runtime-checks the HPCC SDK (`$HPCC_PATH` or `/opt/hpcc`,
    `Version.txt`) and the Mars GPU driver (`/dev/htcd` char device; warns if
    not rw for the user), sets HPCC_PATH + LD_LIBRARY_PATH, then execs the
    libexec binary;
  - writes `env.sh` and appends a marker-delimited block to `~/.bashrc`
    (idempotent replace on re-run; `RC=0` skips) so tools work from any new
    terminal without manual sourcing;
  - smoke-tests `llama-cli --version` through the launcher.
- Driver/SDK presence at runtime = `/dev/htcd` (htcd kernel module char device)
  + `$HPCC_PATH/Version.txt`; as long as driver + SDK are installed the
  launchers run. FORCE=1 overrides a non-empty foreign prefix.
- Verified on real card (2026-12-20): install from tarball -> fresh shell ->
  `llama-server` Qwen3.5-2B-Q4_K_M `-ngl 99` -> `/health` 200 + OpenAI chat
  API OK; `llama-mars-doctor` reports ready; missing-SDK / missing-driver
  branches fail with clear messages.
- v1.2.0 asset: `llama-cpp-mars-v1.2.0-hpcc3.10.2.6-linux-x86_64.tar.gz`
  (62183326 bytes, sha256 a3d12b5bbf1c45dd9fcc15543921e0873a289eb2dea41c25779c98b06e636196;
  rebuilt 2026-12-22 with multi-GPU (NCCL->HCCL) + VMM memory pool (packaged libggml-cuda:
  NEEDED libhccl.so + wcuMem* symbols verified); previous multi-GPU-only asset sha256
  52718266c5cd15440f0f2c5cef33d9bb39fbc9922bd599da2e131f1009cb4310, 62184061 bytes;
  before that graphs-ON asset sha256
  9f273baf14c8261f747424378f282eb07b3259c3c495042202ed6eff4b1fbf4c, 62165906 bytes;
  before that graphs-OFF e8dbf68d0915bd9a66159c114d6bee4fbc4234a8d91673ca766ed7f833720624,
  62160194 bytes). Asset name unchanged, so `mars/install.sh` needs no update.
- v1.2.0 asset (unified version line, tag `v1.2.0-hpcc3.10.2.6`):
  `llama-cpp-mars-v1.2.0-hpcc3.10.2.6-linux-x86_64.tar.gz`
  (65632992 bytes, sha256 34ea3ed5c8bc0b45e61cf239d306192a7550c81a7cd0876fd8fd063e14337745;
  engine b13494, VMM compiled out, NCCL-HCCL carried; binaries byte-identical to the former
  v1.2.0.1 asset (sha256 58446a9a64eb6868088f1a79a627e8cf83ad6acac4eb5fc9f740672a31be7c3b,
  65640506 bytes, built + gated 2026-12-22), only the VERSION metadata renamed 1.2.0.1 -> 1.2.0
  and repacked 2026-12-28 for the version-line unification; the asset name reuses the retired
  v1.2.0-era name above, whose Release was removed on 2026-12-28).

## .run self-extracting installer (2026-12-22)

Implements the workspace binary-package convention (mars-hpcc-dev-overview,
references/binary-package-install.md): clean install/uninstall, preflight,
manifest, profile.d-only environment, self-contained, auditable.

- `mars/pack.sh` (build machine, after `mars/package.sh`): wraps the release
  tarball (bin/+lib/+VERSION) + generated `install.sh` / `uninstall.sh` /
  `preflight.sh` into one self-extracting script via `tar -cJf` payload +
  marker-line header (`__LLAMACPP_MARS_PAYLOAD__`, `tail -n +<line>`).
  Output: `dist/llamacpp-mars-<version>-hpcc<SDK>-x86_64.run` (+ `.sha256`).
  Heredoc caveat: generated scripts use unquoted heredocs expanded at pack
  time — every runtime variable needs `\$` escaping (bit me three times:
  `$SELF`, `$PREFIX` in install.log, env.sh nested-heredoc expansion; the
  env.sh generation avoids nested heredocs entirely, echo-based).
- .run header: extracts payload to a temp dir, execs install.sh. install.sh:
  preflight (driver /opt/htdriver via ht-smi/lsmod mars; SDK /opt/hpcc
  Version.txt — guidance only, never auto-installs) -> write-access checks
  (root for /opt + /etc/profile.d, or PREFIX=/PROFILE_D= overrides for
  testing) -> refuses clobbering an existing install (.installed present;
  FORCE=1 overrides) -> unpacks to PREFIX (default /opt/llamacpp-mars) ->
  writes env.sh (runtime-literal vars), the profile.d marker block, copies
  uninstall.sh into the prefix, install-manifest.txt, .installed (version/
  sdk/prefix/profile_d/timestamp/payload sha256), install.log -> smoke
  (ldd self-containment with env + llama-cli --version).
- Environment: ONLY `/etc/profile.d/llamacpp-mars.sh` marker block
  (`# >>> llamacpp-mars (managed by /opt/llamacpp-mars/uninstall.sh) >>>`).
  Never ~/.bashrc. Uninstall removes the block; deletes the file if the
  block was its only (non-whitespace) content.
- uninstall.sh (ships in the prefix): reads .installed + manifest (refuses
  to guess if missing), removes the profile.d block, rm -rf the prefix,
  verifies zero residue. Never touches driver/SDK/user data.
- Convention directory: /opt/llamacpp-mars — bin/ lib/ env.sh uninstall.sh
  install-manifest.txt install.log .installed. Nothing written to /opt/hpcc,
  /opt/htdriver, /usr/local, ~/.bashrc.
- Verified on the real machine (2026-12-22, test user dirs via PREFIX/
  PROFILE_D overrides — no sudo available): install OK (preflight pass,
  ldd no missing libs, llama-cli --version OK), artifacts complete,
  uninstall zero residue (empty profile.d file deleted), reinstall
  idempotent, refuse-on-existing works.
- Install: `sudo bash llamacpp-mars-v1.2.0-hpcc3.10.2.6-x86_64.run`
- Uninstall: `sudo /opt/llamacpp-mars/uninstall.sh`
- v1.2.0 .run asset: `llamacpp-mars-v1.2.0-hpcc3.10.2.6-x86_64.run`
  (60479449 bytes, sha256 1513aec05af6eaf48bddf9395c6ae6d8dc030554d23a389fa1621878b2221f6e).
- v1.2.0 .run asset (unified version line): `llamacpp-mars-v1.2.0-hpcc3.10.2.6-x86_64.run`
  (63896637 bytes, sha256 4091e74e7bbc42f0bff300d77ade4067e05e54120dc9150c1ec7fe4f00e82967;
  packed 2026-12-28 with mars/pack.sh from the unified-line release tarball; binaries
  byte-identical to the former v1.2.0.1 .run (sha256
  73524fc479a290c965faf5bcb87329e097a4f0f1a725abd94682874d43391cc0, 63827617 bytes), whose
  install/uninstall were verified on the real machine 2026-12-23 — preflight pass, ldd
  self-contained, llama-cli --version OK, zero-residue uninstall).

## Verification gates

1. `test-backend-ops` per backend: `-b HPCC0`, `-b HPCC1`, `-b CPU` — each 0 failures.
   NOTE: `-b` is single-valued (last-wins) and non-matching devices are skipped AND counted
   as passed — `-b HPCC0 -b HPCC1 -b CPU` only tests CPU (false gate; the historical
   28015/28015 baseline of 2026-12-19 was CPU-scope).
2. Small-model GPU vs CPU greedy output byte-identical (separate stderr from stdout).
3. Target model e2e via llama-server OpenAI API + llama-bench.

Measured results (2026-12-19, 2x Mars GPU):

- test-backend-ops: 28015/28015 passed.
- Qwen3.5-2B llama-server OpenAI API: OK (correct output with thinking disabled).
- Qwen4-35B-A3B llama-server OpenAI API: OK, pp 59 / tg 29.4 t/s.
- llama-bench (Qwen4-35B-A3B): pp512 1472.84 t/s, tg128 30.54 t/s.

Measured results (2026-12-20, CUDA graphs ON build, 2x Mars GPU):

- test-backend-ops per backend (graphs ON shipping build): HPCC0 23742/0, HPCC1 23742/0,
  CPU 28017/0 (0 failures each, exit 0).
- llama-bench tg128 A/B (graphs OFF -> ON): Qwen3.5-2B 87.69 -> 90.81 t/s (+3.6%,
  variance +/-0.08 -> +/-0.01); Qwen4-35B-A3B 31.16 -> 33.38 t/s (+7.1%); pp512 unchanged.
- Correctness: Qwen3.5-2B greedy 48/256-token outputs byte-identical to graphs OFF.
- Runtime: USE_GRAPHS=1 feature bit; warmup -> capture -> instantiate -> launch -> reuse all
  working. cudaGraphExecUpdate returns failure on the Mars runtime, ggml falls back to
  destroy + re-instantiate (functionally lossless; steady-state decode unaffected).
  Debug: GGML_CUDA_GRAPH_DEBUG=1 plus -v (ggml DEBUG logs need verbosity >= DEBUG);
  GGML_CUDA_DISABLE_GRAPHS=1 disables.
- llama-server on the graphs-ON build: port 8080 (Qwen3.5-2B) + 8081 (Qwen4-35B-A3B),
  /health 200 and OpenAI chat OK.

Measured results (2026-12-22, branch v1.2.0.1, engine b13494, shipping build, 2x Mars GPU):

- Operator gate (test-backend-ops) on the shipping binary: not run (cancelled by
  maintainer decision under shared-machine contention). Engine proof from the same
  source tree (VMM/NCCL-off config, same day): HPCC0 24537/0, HPCC1 24537/0, CPU 28732/0.
- Shipping-binary symbol gate: wcuMem* = 0 (VMM compiled out per default), NEEDED
  libhccl.so present (NCCL-HCCL carried).
- llama-bench (Qwen3.5-2B Q4_K_M, -ngl 99): tg128 110.74 / 110.67 t/s (two runs;
  v1.2.0 graphs-ON reference 90.05 -> +23%; morning run on same source 110.92);
  pp512 4802.18 / 4695.24 t/s (reference 4827.52, noise-level variance).
- e2e identity: shipping vs b13494 reference, greedy 64 tok (-st, seed 42): generated
  content byte-identical (stdout diff = progress-spinner frames + timing lines only);
  shipping generation 105.9 t/s.
- Multi-GPU tensor split (-ngl 99 --split-mode tensor): both devices (HPCC0+HPCC1),
  sched graph splits=2, 25/25 layers offloaded, rc=0; output shares a long identical
  prefix with single-GPU then diverges at a late near-tie token (float-shape effect,
  documented benign class). AllReduce transport CONFIRMED = NCCL-HCCL: a verbose tensor-split
  run logs no "falling back to internal" warning (the Linux init chain tries nccl first and
  only warns on failure), so the NCCL path is active on b13494.
- b13494 flag change: `-no-cnv` is registered for the completion example only; scripted
  single-shot runs on llama-cli need `-st`/`--single-turn` (gates updated accordingly).
- Shared-machine note: two host-level watchdog events (logind 14:50, journald 16:04) and
  an external GPU workload (CUDA samples suite) interrupted gate runs; GPU work is now
  queued on idle (workspace rule), CPU work is core-limited.

## Functional test closure & runner record (2026-12-25, §5A; AGENTS-carried, not in README)

| Date | Scenario | Result | Notes |
|---|---|---|---|
| 2026-12-25 | One-click runner + real-machine final verification | **ALL PASS** | `bash mars/tests/run_all.sh` (GPU1 + flock + env/device-log/e2e parity; tbo optional leg). device_log rc=0 (`using device HPCC0` + `assigned to device HPCC0` layer offload; note: llama-cli device line format differs from tbo's — no `CDNA3-compat/Wave Size` line in llama-cli output). e2e_parity rc=0: Qwen3.5-2B IQ4_XS greedy 32 tok GPU(-ngl 99) vs CPU(-ngl 0) **byte-identical** (stdout decoration filtered: spinner frames + `t/s` timing lines). tbo leg: SKIPPED by default — the monorepo ggml/ subtree ships no tests/ directory (in-tree tbo not buildable); operator-gate evidence = 2026-12-22 same-source-tree engine proof (HPCC0 24537/0, HPCC1 24537/0, CPU 28732/0) + ggml-mars same-source shim gate; set LLAMA_TBO to run when a matching binary exists |
| 2026-12-25 | Four-state lists added | in place | `mars/reports/ops-coverage.md` (per-backend 0 failures; VMM top_k_argsort SIGABRT as ⏳) + `cli-coverage.md` (300/301, `--split-mode row` ❌ upstream gap) + `service-api-coverage.md` (2/2 gate-probed endpoints; multimodal etc. ⏳); README bilingual ten sections |
| 2026-12-25 | Runner pitfalls fixed during bring-up | documented | (1) VMM-enabled build tbo SIGABRT (known) — do not gate on build-cmake-vmm; (2) single-card pin enumerates as HPCC0 — HPCC1 leg needs both cards visible; (3) e2e filter must drop `t/s` timing lines and `Loading model` spinner; (4) b13494 `-no-cnv` completion-only → `-st` |
| 2026-12-25 | Pre-push full-tree audit (audit.sh) | known-false-positive released | 2 hits, both upstream pre-existing content, manual release per mars-hpcc-llamacpp delivery checklist: (a) `vendor/cpp-httplib/httplib.cpp` `X509` = OpenSSL type name (not a GPU model); (b) `docs/build-riscv64-spacemit.md` X60/X100/X200 = Spacemit RISC-V core names (not GPU models). Upstream files not rewritten for audit (fidelity principle). New mars/ files and bilingual READMEs: zero hits |
| 2026-12-28 | Pre-push full-tree audit for version-line normalization | PASS (known FP released) | Same two upstream pre-existing hits as 2026-12-25 (X509 OpenSSL type; Spacemit X60/X100/X200 core names), released per the case library; normalization diff touches docs only, zero new hits. `--text` (commit message + release notes) clean; `--names` (asset names) clean |

## MTP (multi-token prediction) support

- llama.cpp v1.2.0 has full MTP support: qwen4exp `graph_mtp` + `COMMON_SPECULATIVE_TYPE_DRAFT_MTP`
  (`--spec-type draft-mtp`, implies load_mtp). Auto-detected when the GGUF contains
  `blk.<block_count-1>.nextn.eh_proj.weight`.
- Self-speculative: no separate draft model file; an MTP context is created against the target
  model (LLAMA_CONTEXT_TYPE_MTP, ctx_other = target). Draft length default n_max = 3 (--draft).
- Qwen4-35B-A3B GGUF carries the MTP tensors (blk.40.nextn.* x 7); Qwen3.5-2B has none.
  Model families with MTP in this tree: deepseek2/32/4/41, qwen35/qwen35moe, qwen4exp, glm4/glm4-moe,
  glm5-next, glm-dsa, mimo2, hy-v3/hy-v4-flash, bailingmoe2/3, cohere2moe, exaone-moe/4, gemma4, dspark, ...
- Verified on Mars (2026-12-20, Qwen4-35B-A3B Q4_K_M, greedy, 64 tokens): generation
  32.5 -> 40.3 t/s (+24%) with --spec-type draft-mtp; both runs exit 0; greedy outputs share
  a long identical prefix then diverge at a near-tie token (batch-verify float-shape effect,
  standard for speculative decoding, not a correctness defect). llama-server accepts --spec-type too.

## Known limitations

- FlashAttention f16-f16 KV only; token_embd (q6_K) falls back to CPU.
  NCCL: ENABLED since 2026-12-21 via the cu-bridge NCCL->HCCL shim (see mars/MULTI_GPU.md).
  VMM: compiled in-tree (CU_CHECK fix; wcuMem* symbols verified) but OFF by default on this
  branch. Reason (2026-12-22 controlled re-test): a VMM-enabled test-backend-ops run
  reproducibly aborts (SIGABRT) in top_k_argsort_cuda - wcudaMemcpy2DAsync returns "invalid
  argument" on VMM-backed allocations (non-VMM build passes the same suite, 24537/0). A clean
  monitored VMM run showed NO slab growth and NO host crisis, so the earlier host watchdog/RCU
  events were coincidental/external, not VMM-induced. On v1.2.0 VMM was e2e-verified
  (byte-identical, 143.1 t/s) + cross-device mapping PASS (2026-12-21, mars/VMM_RESEARCH.md).
  To enable: needs cu-bridge memcpy2D VMM support or a workaround first; only then drop
  -DGGML_HIP_NO_VMM from SHIM_DEFS, under slab monitoring.
  `--split-mode row`: unavailable — the CUDA/HIP backend lacks `ggml_backend_split_buffer_type`
  (upstream gap; SYCL/Hexagon only). NOT a VMM issue: row split = per-device slices + AllReduce.
  CUDA graphs: enabled by default since 2026-12-20 (`GGML_CUDA_GRAPHS=ON`, upstream default);
  see verification data below for measured behavior and the ExecUpdate fallback.

## Multi-GPU communication (2026-12-21)

- Upstream v1.2.0 ships the full two-GPU stack: `--split-mode {layer,row,tensor}`,
  meta backend, `nccl -> internal (host-staged AllReduce) -> butterfly` chain, P2P copies.
- Mars enablement (3 changes): `mars/cmake/FindNCCL.cmake` (resolves the cu-bridge
  nccl.h shim + libnccl.so->libhccl.so), `mars/build_cmake.sh` CMAKE_MODULE_PATH,
  `vendors/hpcc.h` nccl.h include under GGML_USE_NCCL (shim patch regenerated,
  `git apply -R --check` clean). Details + oracle-free verification: mars/MULTI_GPU.md.
- Verified on 2x Mars GPU (Qwen3.5-2B-BF16, greedy 32 tok): tensor and layer splits
  byte-identical to single-GPU; HCCL init confirmed (HCCL INFO logs); both GPUs loaded
  (ht-smi ~11.5GB each). llama-bench: tensor pp512 +48% vs 1 GPU (13105 vs 8856 t/s),
  tg128 ~= 1 GPU (150 vs 153 t/s, latency-bound); HCCL vs internal host-staged AllReduce:
  tg128 +17%, pp512 +15%. `--split-mode row` unsupported (backend lacks split_buffer_type,
  not a VMM issue).

- Carried to baseline b13494 (branch v1.2.0.1): FindNCCL.cmake + CMAKE_MODULE_PATH + hpcc.h
  nccl.h include re-applied; libggml-cuda.so NEEDED libhccl.so confirmed on the new build.
  Single-GPU e2e and tensor-split re-verification on b13494: see Measured results
  (2026-12-22) under Verification gates.

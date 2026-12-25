# vllm-ai0

The vLLM build behind ai0's vLLM modes (`~/src/ai-server-modes`, `etc/ai-server/vllm/*.env`).
As of 2026-12-12 this build runs on **ai0** and will continue to do so; it previously ran on ai1:

upstream vLLM at `BASE`, plus the patches in `patches/`, with vLLM's precompiled CUDA extensions,
running on two CMP 170HX cards (sm_80).

| Path | What it is |
|---|---|
| `BASE` | upstream vLLM commit that the patches apply to |
| `patches/` | every source change, applied in order (0001 to 0028) |
| `requirements.lock` | exact Python packages in `.venv` (`uv pip freeze`, vLLM itself excluded) |
| `SOURCES` | third-party repos to clone, each with the commit it's pinned to |
| `local/recipe-local.patch` | local edits to the `recipe/` clone (`vllm-swift15` runs `recipe/serve/serve.sh`) |
| `templates/qwen-asgard-v1.jinja` | chat template for the Qwen3.8 modes (from `templates/repo`, see `.commit`) |
| `optimization/ple_ssd_io.so` | native helper for PLE SSD offload (patch 0005); its source is `src/vllm/models/qwen4_exp/nvidia/ple_ssd_io.c` |

Not committed, because they get rebuilt: `src/`, `.venv/`, the third-party clones and the logs.

Current layout (move from `08873303` to `BASE` 487a5a42): the live tree is `src-new/` and `.venv` links to
`.venv-new`; `src/`, `.venv-08873303` and the `*-08873303` files (`BASE-08873303`, `patches-08873303/`,
`requirements.lock-08873303`) are the previous base, kept for rollback.

## Rebuild

```sh
cd ~/src/vllm
# 1. upstream vLLM at BASE, plus the patches
git clone https://github.com/vllm-project/vllm src
git -C src checkout -b local-patches "$(cat BASE)"
for p in patches/*.patch; do git -C src apply --index "$PWD/$p"; done
git -C src commit -qm "ai0 patches 0001-0028"

# 2. venv: precompiled CUDA extensions for BASE, then the pinned packages
uv venv .venv -p 3.12
VLLM_USE_PRECOMPILED=1 uv pip install --python .venv -e src
uv pip install --python .venv -r requirements.lock \
    --extra-index-url https://download.pytorch.org/whl/cu132 --index-strategy unsafe-best-match
uv pip install --python .venv --no-deps -e vllm_looped_qwen38   # Looped Qwen plugin (qwen4-35b-looped)

# 3. third-party clones
while read -r dir url commit; do
  case "$dir" in ''|\#*) continue ;; src) continue ;; esac
  git clone -q "$url" "$dir" && git -C "$dir" checkout -q "$commit"
done < SOURCES
git -C recipe apply "$PWD/local/recipe-local.patch"
```

If `wheels.vllm.ai` no longer hosts the precompiled wheel for `BASE`, step 2 fails. In that
case, build the CUDA extensions from source instead: drop `VLLM_USE_PRECOMPILED=1` and set
`TORCH_CUDA_ARCH_LIST=8.0`. That takes hours.

If `optimization/ple_ssd_io.so` is lost, rebuild it from the C source in the patched tree
(it links only against libc):
`gcc -O2 -shared -fPIC -o optimization/ple_ssd_io.so src/vllm/models/qwen4_exp/nvidia/ple_ssd_io.c`

## After changing vLLM

Commit in `src`, then regenerate the patch for that commit, so that `patches/` still rebuilds
`src` exactly:
```sh
git -C src format-patch -1 HEAD --start-number 22 -o ../patches
uv pip freeze --python .venv | grep -v '^-e \|^vllm' > requirements.lock   # if packages changed
```
Check: apply `patches/` to a clean checkout of `BASE` (as in step 1) and compare it with `src`'s
HEAD: `git diff --cached --quiet <src HEAD>` should succeed.

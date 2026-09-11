#!/usr/bin/env bash
# Run a theoryDev Julia script with the repo's Julia environment.
#
#   ./run_julia.sh scale_test.jl          # run a script in this directory
#   ./run_julia.sh /abs/path/foo.jl       # or an absolute path
#   JULIA_ENV=/path/to/env ./run_julia.sh foo.jl   # override the environment
#
# Scripts resolve `include("criterion.jl")` relative to the *script* directory,
# so they must be invoked in place (Julia does not search the CWD for includes).
#
# Environment resolution, in order:
#   1. $JULIA_ENV if set;
#   2. the WSL-native env at ~/.julia/environments/bnc (full
#      BindingAndCatalysis stack, built with `Pkg.develop(path="<repo>")`),
#      whenever a native `julia` is on PATH;
#   3. the Windows Julia fallback, which needs sandbox escalation and reads the
#      depot over the slow /mnt/c 9p mount.
#
# The environment is addressed by absolute path on purpose: the "@bnc" string
# form is resolved relative to the current directory, so it silently creates a
# stray ./@bnc environment when run from an unexpected cwd.
set -euo pipefail

script="${1:?usage: run_julia.sh <script.jl> [julia args...]}"
shift || true
case "$script" in
  /*) ;;
  *) script="$PWD/$script" ;;
esac
[ -f "$script" ] || { echo "no such script: $script" >&2; exit 1; }

export PATH="$HOME/.juliaup/bin:$PATH"

if command -v julia >/dev/null 2>&1; then
  env_path="${JULIA_ENV:-$HOME/.julia/environments/bnc}"
  echo "[run_julia] native julia $(julia --version 2>/dev/null | awk '{print $3}')  env=$env_path"
  echo "[run_julia] script=$script"
  exec julia --startup-file=no --project="$env_path" "$script" "$@"
fi

# --- Windows fallback ---
WIN_JULIA="${JULIA_BIN:-/mnt/c/Users/wuxia/.julia/juliaup/julia-1.12.4+0.x64.w64.mingw32/bin/julia.exe}"
[ -x "$WIN_JULIA" ] || { echo "no usable Julia found (native missing, $WIN_JULIA not executable)" >&2; exit 1; }
export JULIA_DEPOT_PATH="${JULIA_DEPOT_PATH:-C:\\Users\\wuxia\\.julia}"
win_project="${JULIA_PROJECT:-/tmp/bnc_theory}"
echo "[run_julia] WARNING: falling back to Windows Julia; needs sandbox escalation and is slow over 9p."
echo "[run_julia] bin=$WIN_JULIA  depot=$JULIA_DEPOT_PATH  project=$win_project"
echo "[run_julia] script=$script"
exec "$WIN_JULIA" --startup-file=no --project="$win_project" "$script" "$@"

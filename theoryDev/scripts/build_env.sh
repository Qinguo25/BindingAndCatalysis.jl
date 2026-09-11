#!/usr/bin/env bash
# Build the WSL-native Julia environment used by the theoryDev scripts.
#
#   ./build_env.sh
#
# Creates (idempotently) the environment at $HOME/.julia/environments/bnc with
# the repository `Pkg.develop`-ed, so the package's full dependency stack
# (Makie, Symbolics, OrdinaryDiffEq, Polyhedra, CDDLib, JuMP, Clarabel, ...)
# resolves transitively. The repo is not modified: no Manifest.toml is written
# into it. Expect ~10 minutes and ~3.6 GB of depot on a cold depot.
#
# Requires juliaup; if `julia` is missing, install it first:
#   curl -fsSL https://install.julialang.org | sh -s -- --yes --default-channel 1.12
set -euo pipefail
export PATH="$HOME/.juliaup/bin:$PATH"
export JULIA_NUM_THREADS="${JULIA_NUM_THREADS:-8}"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENVDIR="$HOME/.julia/environments/bnc"

echo "=== julia ==="; julia --version
echo "=== repo  === $REPO"
echo "=== env   === $ENVDIR"

# NOTE: pass the environment by absolute path. The "@bnc" string form is
# resolved relative to the current directory, so activating it from an
# unexpected cwd silently creates a stray ./@bnc environment in the repo.
#
# The extra packages below are needed as DIRECT dependencies even though some
# are already transitive deps of BindingAndCatalysis: Julia only lets a project
# load packages it declares itself, so `using Polyhedra` in a script fails with
# "not found in current path" if the environment merely inherits it.
julia -e "
import Pkg
Pkg.activate(\"${ENVDIR}\")
Pkg.develop(path=\"${REPO}\"; preserve=Pkg.PRESERVE_ALL)
for extra in (\"StatsBase\", \"Graphs\", \"Polyhedra\", \"JuMP\", \"Clarabel\", \"MathOptInterface\")
    haskey(Pkg.project().dependencies, extra) || Pkg.add(extra)
end
Pkg.status()
"

echo "=== precompile (long step) ==="
julia --project="${ENVDIR}" -e 'import Pkg; Pkg.precompile()'

echo "=== DONE ==="
du -sh "$HOME/.julia" 2>/dev/null || true

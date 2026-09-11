# theoryDev environment (WSL-native Julia)

How to run the scripts in this folder, and what the setup actually verified.
Last verified: 2026-09-11.

## Where things live

| item | path | size |
|---|---|---|
| Julia (juliaup channel 1.12) | `~/.juliaup/bin/julia` → `julia 1.12.7` | ~1.5 GB |
| Package depot | `~/.julia` | ~3.6 GB |
| Project environment | `~/.julia/environments/bnc` | — |

The environment `~/.julia/environments/bnc` was built with

```julia
Pkg.develop(path="/home/xiaoyu/Github/BnC"; preserve=Pkg.PRESERVE_ALL)
Pkg.add(["StatsBase", "Graphs", "Polyhedra", "JuMP", "Clarabel", "MathOptInterface"])
```

which pulls the package's **full** dependency stack transitively (Makie,
Symbolics, OrdinaryDiffEq, Polyhedra, CDDLib, JuMP, Clarabel, …): 467 packages
precompiled in ~9 minutes. The extra `Pkg.add` line matters even for packages
that are already transitive dependencies — Julia only lets a project `using` a
package it declares itself, so `using Polyhedra` fails with "not found in
current path" otherwise. The repo itself is **not** modified by this: no
`Manifest.toml` is written into it.

To rebuild from scratch (idempotent):

```bash
theoryDev/scripts/build_env.sh
```

### Pitfall: address the environment by absolute path

`Pkg.activate("@bnc")` resolves the name **relative to the current
directory**, not against `~/.julia/environments`. Run from an unexpected cwd it
silently creates a stray `./@bnc` environment inside the repo. Always use the
absolute path, as `run_julia.sh` does.

## Running scripts

```bash
cd theoryDev/scripts
./run_julia.sh scale_test.jl        # any script in this directory
./run_julia.sh xcheck_package.jl
```

Two things `run_julia.sh` handles that are easy to get wrong by hand:

1. **Scripts must be invoked in place.** They call
   `include("criterion.jl")`, and Julia resolves that relative to the *script*
   directory, not the cwd — so running a copy from `/tmp` fails.
2. **`julia` is not on the non-interactive `PATH`.** juliaup only edits
   `~/.bashrc`/`~/.profile`, so the runner prepends `~/.juliaup/bin` itself.

The runner falls back to the Windows Julia install
(`/mnt/c/Users/wuxia/.julia/juliaup/...`) if no native `julia` is found; that
path is slower (9p mount) and needs a sandbox escalation to execute.

## Script dependencies

- **Self-contained** (22 scripts): `criterion.jl` + `LinearAlgebra` /
  `Random` / `StatsBase`. These implement Theorem A directly
  (`fulldim`, `anydim`, `cycle_analysis`) and need no package code.
- **Package-backed** (22 scripts): `using BindingAndCatalysis`, often with
  `Polyhedra` / `JuMP` / `Clarabel` / `Graphs` for independent LP checks —
  `validate_theory.jl`, `catalog_n4.jl`, `n4_flipgraph.jl`,
  `stacking_*.jl`, `pkg_n5*.jl`, `explore_n2_n3.jl`, …

## Verification status of this environment

`xcheck_package.jl` (added with this note) checks the theory's predictions
against the package's own enumeration, independently of the package's internal
LP. All checks passed:

| n | raw configs | theory admissible | package perms | set equality | theory full-dim | package nullity multiset |
|---|---|---|---|---|---|---|
| 3 | 27 | 25 | 25 | ✅ | 16 | `[9, 16]` |
| 4 | 256 | 218 | 218 | ✅ | 61 | `[3, 90, 125]` |
| 5 | 3125 | 2451 | 2451 | ✅ | 228 | `[75, 1080, 1296]` |

This reproduces Corollary B1 (package perms = configurations with no
choice cycle of length ≥ 3) and Corollary B2 (nullity = number of disjoint
choice 2-cycles) of `report.md` on the native toolchain.

`scale_test.jl` (the closed induction) also reproduces `MATCH=true` against
brute force at every level, with level counts in the documented range
(`4, 16, 61, 228, 850, …` for the seed in that script — these vary with the
random K, so compare *within* a run, never across runs with different seeds).

Observed timings here: n ≤ 6 finishes in seconds, but the n=7→8 level was
**still running after 23 minutes** and was abandoned. The documented 216 s
figure for that level came from an arm64 Mac, so this VM is several times
slower on that step. This changes nothing algorithmic — it just makes the
`2^k` repair bottleneck (see `recurrence_method.md` §9) more painful, and it
means any n ≥ 8 timing work should wait for the poly-size mask family rather
than a faster machine.

## Still Windows-only

Nothing required by the theory work. The Windows install at
`/mnt/c/Users/wuxia/.julia` (8.8 GB, including 5.5 GB of stale precompile
cache) is now redundant for this repo and can be left alone or reclaimed.

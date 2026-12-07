# Maintaining BindingAndCatalysis.jl

Inspect the working diff before editing. Preserve uncommitted work; use a
separate checkout to verify a different revision. One maintainer owns the
change from implementation through verification.

## Review and testing

- Start with the affected public call and run its existing tests on the
  workstation. From the repository root, for example:

  ```sh
  julia --project=. -t 2 -e 'include("test/support/setup.jl"); include("test/bnc_regime/catalysis_updates.jl")'
  ```

  Run the relevant example when its documented API changes. Add a regression
  case when existing examples and tests would miss the failure.
- For changes to a solver, mathematical convention, cache, or public API,
  ask an independent reviewer to check the integrated diff and its numerical
  evidence. Check callers, coordinate order, singular cases and exact versus
  floating-point behavior where relevant. Record the migration for a breaking
  API change.
- Use the [architecture reference](Architecture.md) for implemented module
  boundaries and the [fiber/chamber design](docs/fiber_chamber_design.md) for
  its geometric contract and planned work. Update the affected description
  when its contract changes.
- Use the full suite on the integration candidate. GitHub covers the supported
  Julia versions and single- and multithreaded execution. To reproduce locally,
  run `julia --project=. -t 2 -e 'using Pkg; Pkg.test()'`. Report which
  checks ran and any unverified result.

## Roles

Bring in a role when the task needs its expertise:

| Role | Responsibility |
| --- | --- |
| `implementation` | Implement the supported behavior and run its focused tests. Split independent work by file ownership when useful. |
| `architecture` | Check module boundaries, dispatch, caches and obsolete paths. |
| `code_review` | Review the integrated diff for correctness, duplication and a simpler implementation. |
| `documentation` | Keep public workflows runnable and check provenance before publishing material. |
| `test_release` | Maintain regression cases and version compatibility; coordinate verification for an integration or release candidate. |

## Publishing

Public documentation covers supported behavior, reproducible examples,
compatibility and design decisions for contributors. Before publishing a
notebook, check its inputs, outputs and metadata for private data, credentials
or unpublished work; ask its owner when publication rights are unclear.

At release time, compare the candidate with the previous tag and align
[Project.toml](Project.toml), [changelog.md](changelog.md) and the intended tag.
Obtain the repository owner's authorization to tag, register or publish.

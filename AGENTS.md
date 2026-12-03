# Maintaining BindingAndCatalysis.jl

The primary agent leads maintenance. At the start of a task, inspect the
working diff and identify which public behavior or mathematical result is at
stake. Preserve work already in progress. Use the role names below when
delegating, with one owner for each file being edited. Reuse the same agents
during the task and bring in the roles whose decisions the change needs.

| Role | Responsibility |
| --- | --- |
| `documentation` | Own the README, guides and examples. Decide which material belongs in the public repository and check that examples use the supported API. |
| `architecture` | Own module boundaries and the implemented architecture in [Architecture.md](Architecture.md). Trace callers, dispatch, exports and caches before changing ownership or removing obsolete logic. Revisit the design when implementation or test results challenge an assumption. |
| `code_review` | Independently review the actual diff. For each addition, identify the behavior it serves, look for existing code that already provides it, and judge whether a smaller change preserves the contract. Return actionable findings with a file, symbol and observable consequence. |
| `test_release` | Maintain regression cases, CI, compatibility and package versions. Select existing tests first and add a case when a specific failure would escape them. Report the commands run, Julia version, thread count when relevant, and any unverified behavior. |
| `implementation` | Spawn workers as needed for an agreed change. Give each a bounded outcome, files it owns and a way to verify it. Workers report the diff and evidence to the lead. |

## Taking a change through review

1. For changes to the public API, solver routing, cache behavior, mathematical
   conventions or source layout, involve `architecture` before editing. Follow
   the [repository conventions](.github/copilot-instructions.md). The architect
   and implementer update the canonical architecture description in the same
   change. Check a proposed removal against supported calls, compatibility
   wrappers, examples and tests. Record a migration path for a breaking change.
2. Delegate independent implementation work in parallel. Bring an unexpected
   dependency or failed invariant back to the architect while the change is
   still in progress. The lead resolves overlaps and integrates the result.
3. Have `code_review` examine the integrated code independently of its author.
   For regime calculations, check affected cases such as exact determinant
   sign, singular transitions and coordinate order. When two implementations
   look alike, compare their contracts, including exact and floating-point
   behavior, before consolidating. The author addresses findings and the
   reviewer checks the fixes.
4. Have `test_release` verify the affected entry points. Run focused tests and,
   for architecture or solver changes, the full suite from the repository root
   with `julia --project=. -e 'using Pkg; Pkg.test()'`. The lead reports the
   result and any remaining limitations.

## Public documentation and releases

Publishable material includes supported API behavior, reproducible examples
with shareable inputs, compatibility notes, and design decisions intended for
contributors. Label planned behavior explicitly. Keep unpublished research,
private collaborator material, identifying data and credentials outside the
repository. Check notebook outputs and metadata as well as the source. When
the publication status is unclear, the documentation owner asks the material's
owner about the specific item and continues with the public material.

For a release, `test_release` compares the candidate with the previous tag,
explains the proposed version in terms of user-visible compatibility, and
aligns [Project.toml](Project.toml), [changelog.md](changelog.md) and the
intended tag. The lead coordinates tagging, registration or external
publication when authorized by the repository owner.

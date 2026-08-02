# Invariant hypothesis navigation pilot v0.1

Evidence label: **simulated, same-instrument held-out pilot**

Public disposition: **`deltax_competitive_no_edge`**

## Question

Under the same four-call budget, can a bounded recurrent DeltaX-style
hypothesis field identify or reject held-out numerical spacetime equivalence
classes better than transparent ordinary sequential policies?

This pilot moves DeltaX upstream from scalar sensor filtering. DeltaX does not
solve the geometry. It carries a finite field of candidate explanations,
chooses the next allowed diagnostic, receives an immutable numerical result,
and applies a bounded successor-only correction.

## Public numerical instrument

The experiment used `warpax` 1.3.0 at commit
`c8f3f11206009f11c8067803781c14a672428749` on the CPU JAX backend with
64-bit mode enabled.

`warpax` built the reference models and returned held-out observations. It was
external to every compared policy, but it was the same instrument on both
sides. The result is therefore not an independent confirmation of a GR
calculation and cannot exclude a shared solver error.

## Frozen model field and probes

The represented equivalence classes were Minkowski, Schwarzschild,
Alcubierre spherical top-hat shift, Natario, and Rodal. A terminal
`none_of_the_known_families` decision handled open-set cases.

The Lentz-L2 control was scored as Alcubierre-equivalent under the frozen
observables. Development unknowns used Garattini and WarpShell. Evaluation
unknowns used the disjoint Lentz-L1 and Van Den Broeck constructions.

Raw metric components were excluded to reduce fixed-coordinate fingerprinting.
Eligible diagnostics were curvature/stress contractions at four points,
Eulerian energy-condition margins at two wall points, and one observer-robust
energy-condition check. Coordinates were fixed in the public library's
geometric-unit convention at:

- inner: `(t,x,y,z) = (0, 0.55, 0.20, 0)`;
- axial wall: `(0, 1.00, 0.25, 0)`;
- off-axis wall: `(0, 0.75, 0.75, 0)`; and
- far field: `(0, 2.00, 0.40, 0)`.

This is a fixed-time numerical comparison. No spacetime evolution was run.

## Compared methods

- fixed-order diagonal-Gaussian Bayes;
- five frozen random-order Bayesian policies;
- greedy top-two selection;
- active Bayesian selection;
- bounded recurrent DeltaX with the same acquisition information as active
  Bayes;
- bounded DeltaX with fixed probes; and
- a true no-consequence-memory DeltaX ablation.

Every eligible arm received four non-repeating calls. Declared normalized
costs were 2 for curvature, 3 for Eulerian energy conditions, and 6 for the
observer-robust diagnostic. These expose work choices but are not wall-clock
measurements.

## Result

| Method | Correct | Macro accuracy | Unknowns detected | Mean normalized cost |
|---|---:|---:|---:|---:|
| Fixed Bayes | 13/13 | 1.000 | 2/2 | 9.00 |
| Active Bayes | 12/13 | 0.917 | 1/2 | 13.08 |
| DeltaX recurrent | 12/13 | 0.917 | 1/2 | 12.77 |
| DeltaX fixed probes | 12/13 | 0.944 | 2/2 | 9.00 |
| DeltaX without consequence memory | 6/13 | 0.500 | 2/2 | 13.00 |
| Ineligible seven-probe oracle | 13/13 | 1.000 | 2/2 | 20.00 |

The five random policies ranged from 0.667 to 1.000 macro accuracy, with a
mean of 0.844.

All 16 development/post-run checks passed. Every eligible trace passed
semantic replay and hash-chain validation. Every DeltaX component correction
remained inside the declared one-log-weight bound.

## The miss that matters

Recurrent DeltaX identified every represented class correctly. Its one error
was the held-out Van Den Broeck unknown, which it classified as Alcubierre.
Active Bayes and greedy top-two made the same error. Their acquisition rules
optimized separation among known candidates, which did not guarantee a probe
set that exposed this unknown.

The cheap fixed Bayesian order achieved 13/13. Therefore this pilot does not
establish a DeltaX advantage. It does show that consequence memory carried
useful information: the matched no-memory ablation fell from 12/13 to 6/13.

## What follows from the result

Adding more static families is not the strongest next test. The next public
research target is a time-indexed, multi-sensor software proxy with clean
periods, gradual drift, bounded corruption/dropout, disagreement, recovery,
and genuine regime changes. DeltaX should then be compared with forgetting
Bayes, change-point/HMM filtering, and particle filtering on recovery time,
false-change rate, calibration, and normalized cost.

That proposed proxy remains separate from Einstein-equation time evolution and
from physical sensor or hardware claims.

## Reproducibility and public-export boundary

The machine-readable aggregate is in [RESULT_SUMMARY.json](RESULT_SUMMARY.json).
It binds the exact case manifest, public solver commit/tree, as-run source
hashes, outcome digest, and validation status without publishing machine-local
filesystem paths.

The exact frozen Python source, one-shot runner, and development/post-run tests
are preserved in [original_source](original_source/). The detailed frozen
method is in [PROTOCOL.md](PROTOCOL.md), and the human-readable as-run report is
in [RESULT_REPORT.md](RESULT_REPORT.md). These files are audit evidence: their
original checkout-layout assertions are intentionally unchanged. They are not
presented as a turnkey portable harness.

[requirements-v0_1.txt](requirements-v0_1.txt) pins the public numerical
dependency and observed top-level numerical versions. A portable reproduction
wrapper that accepts an arbitrary Warpax checkout path remains follow-up work;
it must be kept separate from the content-addressed as-run source.

The 6.9 MB local trace artifact is not included in this first public summary.
It contains machine-specific runtime provenance and thousands of redundant
per-transition reference statistics. Its canonical result digest is preserved
in the summary so a later curated trace release can be checked byte-for-byte at
the semantic-result level.

## Claim boundary

This result is a small deterministic numerical classification pilot. It does
not establish algorithmic novelty, an independent GR result, a better solver,
population-level performance, general scientific reasoning, Einstein time
evolution, physical realizability, propulsion, or hardware behavior.

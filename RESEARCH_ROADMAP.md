# Public research roadmap

This roadmap is a queue of falsifiable questions, not a promise of physical
capability.

## R0 — Inspectable analytic baseline

Status: included in the initial candidate.

- Implement the Alcubierre shape function and analytic energy-density
  diagnostic.
- Test symmetry, finite output, sign, repeatability, and configuration bounds.
- Emit deterministic, machine-readable summaries.

Exit condition: a clean checkout passes the standard-library test suite and
reproduces the same canonical result digest.

## R1 — Resolution and quadrature study

Status: open.

- Compare grid sizes without changing physical parameters.
- Quantify convergence of minimum density and integrated negative magnitude.
- Separate boundary truncation error from grid-spacing error.

Exit condition: a documented convergence table with a declared region of
interest and error estimate.

## R2 — Independent numerical verifier

Status: proposed.

- Define a typed adapter contract for an independent GR solver.
- Preserve raw solver bytes and provenance before deriving diagnostics.
- Compare against the analytic reference and Minkowski negative control.
- Fail closed on missing tools, unsupported inputs, non-convergence, or hash
  drift.

Exit condition: two independently implemented paths agree within a frozen
tolerance on a predeclared grid hierarchy.

## R3 — Bounded hypothesis field

Status: proposed.

- Represent metric, shape-function, coordinates, solver, and observer choices
  as explicit hypotheses.
- Keep rejected alternatives and their reasons.
- Prevent aggregate scores from compensating for a failed hard constraint.

Exit condition: deterministic replay of a complete hypothesis-selection trace,
including a safe no-transition outcome.

## R4 — Dynamic software proxy

Status: proposed and explicitly separate from GR time evolution.

- Declare a reduced-order temporal model as synthetic.
- Freeze development and held-out cohorts before comparison.
- Compare bounded recurrent selection with transparent baselines.
- Report tail failures and noninferiority, not only mean improvement.

Exit condition: a reproducible software-method result whose claim remains
strictly inside the declared proxy.

## Not on this roadmap

Physical actuation, negative-energy generation, propulsion tests, autonomous
hardware control, and claims of a working warp drive are outside this public
repository's authorized scope.

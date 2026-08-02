# Evidence and claim boundary

Every public result in this project should say what it establishes, what it
suggests, and what remains unresolved.

## Evidence labels

- **Analytic** — obtained directly from a stated mathematical expression.
- **Simulated** — produced by code from a declared model and configuration.
- **Model-inferred** — derived from simulated or analytic outputs under stated
  assumptions.
- **Observed runtime** — a property of software execution, such as duration or
  deterministic replay.
- **Instrument-derived** — measured by a named physical instrument with a
  calibration and uncertainty record.
- **Unresolved** — not established by the available evidence.

## Current ceiling

This repository currently supports analytic and simulated software evidence
only. It does not support claims of:

- a physically realizable stress-energy distribution;
- generated negative energy or exotic matter;
- propulsion or faster-than-light travel;
- Einstein-equation time evolution;
- experimental validation;
- physical control or actuation; or
- safety, readiness, or deployment.

The presence of a metric, a negative value in a calculation, a stable software
trace, or a passing test does not raise that ceiling.

## Current published software evidence

The invariant hypothesis-navigation v0.1 result is a simulated,
same-instrument held-out classification pilot. Its recurrence ablation is
evidence about behavior inside that finite task only. The disposition
`deltax_competitive_no_edge` does not establish a DeltaX advantage and does not
raise the physical or time-evolution claim ceiling above.

## Required result note

Any published result should include:

1. question and hypothesis;
2. source equations or model version;
3. coordinate system, observer frame, units, and boundary conditions;
4. exact configuration and code commit;
5. comparison or negative control;
6. numerical error or uncertainty;
7. outcome and failed checks; and
8. one explicit claim boundary.

If any required element is missing, label the result `exploratory_unverified`.

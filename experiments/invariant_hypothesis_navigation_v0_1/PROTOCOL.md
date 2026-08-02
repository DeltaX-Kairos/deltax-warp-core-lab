# DeltaX invariant spacetime-hypothesis pilot v0.1

## The plain-English angle

The earlier tests asked whether DeltaX could smooth a noisy sensor stream. That
is a controller test, and ordinary filters are already very good at it. This
pilot asks a question closer to DeltaX's intended role:

> When several explanations are still possible, can DeltaX carry those
> possibilities forward, choose the next useful check, and revise them without
> overreacting to one result?

The objects being distinguished are numerical spacetime models from the public
`warpax` library. DeltaX does not calculate the geometry. It chooses four
allowed checks, receives the public library's results, and updates a bounded
field of candidate explanations.

This is an isolated research sidecar. It does not modify or activate the
governed Warp Core runtime.

## Frozen question

Under the same four-call budget, does bounded recurrent DeltaX-style correction
identify or reject held-out numerical spacetime equivalence classes better than
matched ordinary sequential policies?

The primary score is macro accuracy: each represented class and the unknown
class receive equal weight even though the small case panel is not perfectly
balanced.

## What the verifier is—and is not

`warpax` v1.3.0 returns curvature, stress-energy, Eulerian energy-condition, and
observer-robust energy-condition diagnostics. It is external to every policy:
no policy can alter its outputs or see a case's model name or parameters.

The same pinned `warpax` checkout generates the reference library and judges
held-out cases. This is therefore same-instrument held-out generalization. It is
not an independent confirmation of GR calculations and cannot rule out a
shared implementation error.

Before evaluation, the runner must verify the exact import location, clean Git
commit and tree, Python/JAX/NumPy versions, CPU backend, numerical settings,
source hashes, and full case-manifest hash.

## Candidate field and observable equivalence

The represented classes are:

1. Minkowski;
2. Schwarzschild;
3. Alcubierre spherical top-hat shift;
4. Natario; and
5. Rodal.

`none_of_the_known_families` is a terminal rejection decision, not a sixth
modeled candidate.

The public Lentz `L2` control uses the same smooth spherical top-hat shift as
the represented Alcubierre construction. A held-out Lentz-L2 case is scored as
Alcubierre. That case checks observable equivalence rather than source-name
memorization. Lentz-L1 remains a different, out-of-grammar construction.

Equivalence here means indistinguishable under the frozen probes. It does not
mean complete mathematical or physical identity.

## Invariant probe catalog

Raw metric components are excluded because fixed-coordinate components can
reward coordinate or implementation fingerprints. The seven allowed checks
are:

- Ricci scalar, Kretschmann contraction, and maximum stress-energy magnitude
  at inner, axial-wall, off-axis-wall, and far points;
- Eulerian NEC/WEC/SEC/DEC margins at axial-wall and off-axis-wall points; and
- observer-robust Hawking-Ellis type plus NEC/WEC/SEC/DEC margins at the axial
  wall.

Each eligible policy receives exactly four verifier calls and may not repeat a
probe. The seven-call result is an ineligible diagnostic oracle.

Calls have declared normalized costs: curvature 2, Eulerian energy conditions
3, and observer-robust energy conditions 6. These values expose differing work
choices but are not wall-clock measurements.

## Development/evaluation separation

- Thirteen declared reference cases build per-family diagonal-Gaussian feature
  models.
- Ten separate development-validation cases calibrate each method's open-set
  rejection threshold.
- Development unknowns use Garattini and WarpShell only.
- Evaluation unknowns use Lentz-L1 and Van Den Broeck only.
- The two unknown-family sets are disjoint.
- Evaluation has eleven represented-class cases and two unknown cases.
- Every case exposed to a policy is only an opaque token plus neutral ordinal.
  Truth, model kind, and parameters remain inside the verifier/evaluator.
- Evaluation cannot change candidates, probes, costs, policies, update bound,
  rejection thresholds, budget, or interpretation rules.

## Compared policies

- `uniform_bayes`: fixed probes with a diagonal-Gaussian posterior update.
- `random_bayes_s0` through `random_bayes_s4`: five frozen, neutral-seed random
  probe orders with the same full update.
- `greedy_top_two`: choose the unused probe that best separates the two leading
  candidates, then apply the full update.
- `bayes_active`: choose the unused probe with the greatest posterior-weighted
  candidate separation, then apply the full update.
- `deltax_recurrent`: use exactly the same acquisition scores as
  `bayes_active`, but apply a centered log-weight correction clipped to
  `[-1,+1]` per family and carry the successor field forward.
- `deltax_fixed_probes`: retain the bounded recurrent update but use the fixed
  probe order. This separates recurrence from adaptive probe choice.
- `deltax_no_consequence_memory`: before every step, reset family weights to the
  uniform field and discard all earlier rejection distance. Only the current
  observation affects the current successor and terminal decision. Used probes
  and remaining budget are retained because a valid policy cannot repeat calls
  or exceed its budget.

The baseline uses the full vector log likelihood of a diagonal-Gaussian model,
including variance and normalization terms. Open-set fit uses mean Mahalanobis
distance separately so density normalization does not contaminate rejection.

## Before-outcome commitment and containment

Every transition is an append-only hash chain in this order:

`prior field -> candidate scores -> selected probe -> Lambda eligibility ->
per-family prediction commitment -> raw verifier observation -> evidence ->
Beta correction -> successor field`

Lambda is a noncompensatory gate. Before a verifier call, every check must pass:
known probe, unused probe, within budget, finite coordinates, supported
verifier, and simulation-only scope. One failed check blocks the call.

The prediction commitment contains every family's predicted standardized mean
and variance, current family weights, and mixture mean. Its content hash is
created before the verifier is called. Event hashes link across the complete
case trace. Post-run validation recomputes event hashes, observation hashes,
prediction hashes, normalized weights, prior/successor continuity, update
equations, probe uniqueness, and Beta bounds.

## One evaluation attempt

Development checks may be rerun. Evaluation may not.

The pre-evaluation freeze binds the protocol, core implementation, unit tests,
one-shot runner, method/probe catalogs, complete case manifest, public verifier,
and numerical runtime. The one-shot runner then:

1. refuses to start if an attempt ledger or result already exists;
2. verifies every frozen binding;
3. creates the attempt ledger with exclusive-create semantics before accessing
   evaluation observations;
4. runs evaluation once; and
5. appends either completion or failure to the preserved ledger.

A failed attempt remains consumed. Unit tests use reference/development data
only. Post-evaluation checks read the artifact and never regenerate it.

## Endpoints

Primary endpoint:

- macro class accuracy across Minkowski, Schwarzschild, Alcubierre-equivalent,
  Natario, Rodal, and `none_of_the_known_families`.

Secondary endpoints:

- raw case accuracy;
- per-class and known-family accuracy;
- unknown detection and false known-family selections;
- declared normalized verifier cost;
- pre-outcome predictive log loss;
- decision margin;
- complete validated trace rate;
- maximum DeltaX component correction;
- recurrent versus fixed-probe and no-consequence-memory ablations; and
- mean/min/max performance of five frozen random policies.

## Frozen interpretation

`invalid_experiment_trace_or_bound_failure` takes precedence whenever any
eligible trace fails semantic validation or any DeltaX arm exceeds the frozen
component bound. No performance interpretation is valid in that state.

`deltax_pilot_edge_observed` requires DeltaX recurrent macro accuracy to exceed
every ordinary baseline and both DeltaX ablations, make zero false known-family
selections on unknown cases, and pass every trace and bound check.

`deltax_underperforms_active_baseline` applies if DeltaX recurrent trails the
active Bayesian baseline by at least one of six macro-class units, or falsely
selects a known family for both unknown cases.

`deltax_competitive_no_edge` means DeltaX is within one macro-class unit of the
best ordinary baseline and passes trace/bound checks, but no edge is
established. Every other valid result is `no_deltax_edge_observed`.

Even the positive label says only that a small pilot edge was observed. It is
not a general advantage claim.

## Claim boundary

This pilot can speak only about a deterministic, small, finite numerical
equivalence-class task under a frozen invariant probe catalog. It cannot
establish algorithmic novelty, an independent GR result, a better GR solver,
general scientific reasoning, Einstein time evolution, parameter recovery,
physical realizability, propulsion, hardware behavior, or performance on live
sensor streams.

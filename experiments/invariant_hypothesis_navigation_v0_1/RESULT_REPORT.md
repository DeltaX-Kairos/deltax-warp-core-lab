# Invariant hypothesis-navigation pilot v0.1 — plain-English result

## Bottom line

DeltaX recurrence mattered, but a DeltaX advantage was not observed.

Recurrent DeltaX correctly handled 12 of 13 held-out cases. That tied active
Bayes and trailed the cheapest fixed Bayesian policy, which handled all 13.
Removing consequence memory dropped DeltaX to 6 of 13. This says the recurrent
state carried useful information, but the bounded DeltaX update and adaptive
probe choice did not outperform ordinary methods on this small static task.

Frozen disposition: `deltax_competitive_no_edge`.

## Scorecard

| Method | Correct | Macro accuracy | Unknowns detected | Mean normalized cost |
|---|---:|---:|---:|---:|
| Fixed Bayes | 13/13 | 1.000 | 2/2 | 9.00 |
| Active Bayes | 12/13 | 0.917 | 1/2 | 13.08 |
| DeltaX recurrent | 12/13 | 0.917 | 1/2 | 12.77 |
| DeltaX fixed probes | 12/13 | 0.944 | 2/2 | 9.00 |
| DeltaX without consequence memory | 6/13 | 0.500 | 2/2 | 13.00 |
| Ineligible seven-probe oracle | 13/13 | 1.000 | 2/2 | 20.00 |

The five frozen random Bayesian policies ranged from 0.667 to 1.000 macro
accuracy, with a mean of 0.844.

All eligible traces passed semantic and hash-chain validation. Every DeltaX
component correction stayed inside the frozen bound of one log-weight unit.

## What DeltaX got wrong

The recurrent DeltaX arm correctly identified every represented family. Its
only miss was the held-out Van Den Broeck unknown (`EVAL-013`), which it labeled
Alcubierre.

The chosen probes were:

1. observer-robust axial-wall energy conditions;
2. axial-wall Eulerian energy conditions;
3. far-field curvature; and
4. axial-wall curvature.

Those observations made the unknown look close to Alcubierre. Its open-set fit
statistic was 0.056, well below DeltaX's development-frozen rejection threshold
of 4.884, so the rejection gate did exactly what had been frozen—but the
development unknowns did not teach it that this particular unknown could sit
inside the known-class envelope.

Active Bayes and greedy top-two made the same Van Den Broeck mistake. The cheap
fixed Bayesian order did not. This points to an open-set acquisition problem:
choosing probes that separate known candidates is not necessarily the same as
choosing probes that expose an unknown.

## What we learned

1. **Consequence memory was useful.** Recurrent DeltaX scored 12/13; the true
   no-consequence-memory ablation scored 6/13.
2. **Bounded recurrence was not sufficient for an edge.** Fixed Bayes reached
   13/13 at lower declared cost.
3. **Adaptive probing can chase the wrong objective.** The active methods spent
   more normalized verifier work and still missed the same unknown.
4. **This static task underuses DeltaX.** Four observations of one unchanging
   case reward straightforward evidence accumulation. They do not test whether
   a recurrent field can stabilize and revise itself through changing,
   contradictory sensor evidence.

## Better next angle: streaming world-tube revision

The next pilot should use time-indexed public simulation data rather than one
static case. A sensor follows a world tube through a modeled field while the
evidence changes in four declared phases:

1. stable clean observations;
2. gradual parameter drift;
3. bounded sensor bias, dropout, and cross-sensor disagreement; and
4. recovery or a genuine regime change.

DeltaX should be compared with strong public baselines under the same sensor
and computation budget: a Bayesian filter with forgetting, a hidden Markov or
change-point model, and a particle-filter baseline.

The primary outcomes should be recovery time after perturbation, false-change
rate during sensor corruption, calibration through ambiguity, and normalized
verification cost. Final classification accuracy should be secondary.

The hypothesis becomes concrete:

> DeltaX's bounded recurrent consequence field will remain stable during short
> sensor conflicts yet revise faster after persistent, multi-sensor evidence of
> a real change, compared with matched public streaming baselines.

That is closer to the claimed strength of DeltaX and is meaningfully different
from ordinary static model selection.

## Claim boundary

This result is a deterministic, small, same-instrument numerical pilot. It is
not an independent GR confirmation, a population-level performance estimate,
a physical warp-drive claim, or evidence about live hardware.

Embedded result SHA-256:
`5841d455ad8603e6507fa99b0b523911f8307d556d9509c683f62f326aa84aa0`

# DeltaX Warp Core Lab

An open research sandbox for reproducible questions at the intersection of
general-relativity diagnostics, bounded hypothesis exploration, and governed
decision systems.

> [!IMPORTANT]
> This repository does **not** demonstrate a warp drive, propulsion, negative
> energy generation, physical spacetime engineering, or Einstein-equation time
> evolution. The included code evaluates an analytic diagnostic associated
> with the Alcubierre metric. It is research software, not hardware authority.

## Why this repository exists

“Warp core” is the project name and the motivating thought experiment. The
scientific work is narrower: state assumptions explicitly, run bounded and
reproducible calculations, preserve failed tests, and separate numerical
outputs from physical conclusions.

This public preview now provides:

- the standard Alcubierre top-hat shape function;
- its analytic radial derivative;
- an analytic Eulerian energy-density diagnostic on a Cartesian sample grid;
- deterministic JSON summaries;
- tests for symmetry, sign, finite output, and repeatability; and
- a public roadmap for later independent numerical-verifier adapters; and
- a sanitized result, protocol, and exact audit-source snapshot for the first
  invariant hypothesis-navigation pilot.

The diagnostic is intentionally small enough to inspect in one sitting. It is
not a numerical-relativity solver and does not evolve a spacetime through time.

## Quick start

Requires Python 3.11 or newer and has no runtime dependencies.

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
warp-core-lab sample --config examples/baseline_config.json
```

To save a result locally:

```bash
warp-core-lab sample \
  --config examples/baseline_config.json \
  --output results/baseline.json
```

Generated result JSON is ignored by default. If a result should become public
evidence, open a pull request that includes its configuration, software commit,
validation status, and claim boundary.

## What the calculation means

The sampler uses the Alcubierre shape function

```text
f(r) = [tanh(sigma(r + R)) - tanh(sigma(r - R))]
       / [2 tanh(sigma R)]
```

and evaluates the corresponding analytic Eulerian energy-density expression
used as a reference diagnostic in our local calibration work. Values are
reported in SI units when SI inputs are supplied.

The calculation can help check implementation details, parameter sensitivity,
symmetry, sampling support, and reproducibility. It cannot establish that the
required stress-energy is physically realizable.

## Research lanes

| Lane | Current public status | Meaning |
|---|---|---|
| Analytic GR diagnostics | Included | Closed-form reference calculations |
| Independent numerical verification | Proposed | Compare analytic results with a separate solver |
| Dynamic reduced-order proxy | Proposed | Software-only control-method experiment |
| Root-stage hypothesis navigation | Pilot included; no edge observed | Bounded, typed comparison of model hypotheses |
| Physical experiment or actuation | Out of scope | No authority or capability is claimed |

See [CLAIM_BOUNDARY.md](CLAIM_BOUNDARY.md) before interpreting results and
[RESEARCH_ROADMAP.md](RESEARCH_ROADMAP.md) for contribution-sized questions.

## Latest bounded experiment

The [invariant hypothesis-navigation pilot](experiments/invariant_hypothesis_navigation_v0_1/)
compared recurrent DeltaX with fixed, random, greedy, and active Bayesian
policies under the same four-call simulated diagnostic budget.

Recurrent DeltaX scored 12/13 and the true no-consequence-memory ablation
scored 6/13, showing that recurrent state carried useful information. A cheap
fixed Bayesian policy scored 13/13, so the frozen public disposition is
`deltax_competitive_no_edge`. This is a finite, same-instrument numerical pilot,
not a general performance or physics claim.

## How to participate

Good contributions make one bounded claim easier to test. Examples include:

- independent derivations or reference comparisons;
- convergence and discretization tests;
- unit, coordinate, or observer-frame checks;
- negative controls and falsification cases;
- adapters that preserve raw solver output separately from interpretation; and
- documentation that makes a limitation clearer.

Start with [CONTRIBUTING.md](CONTRIBUTING.md). Speculative ideas are welcome
when they are labeled as hypotheses and paired with a test that could reject
them.

## References

- Miguel Alcubierre, “The warp drive: hyper-fast travel within general
  relativity,” *Classical and Quantum Gravity* 11 (1994), L73–L77.
  <https://doi.org/10.1088/0264-9381/11/5/001>
- Warp Factory documentation, a MATLAB framework for numerical analysis of
  warp spacetimes: <https://applied-physics.gitbook.io/warp-factory>

DeltaX Warp Core Lab is independent research and is not affiliated with the
authors or maintainers of those works.

## License

Copyright 2026 Dominick Francisco Noval. Released under the
[Apache License 2.0](LICENSE).

## Project status

Public preview. Current scientific dispositions are:

`analytic_reference_only_no_physical_or_dynamic_claim`

`invariant_hypothesis_navigation_v0.1: deltax_competitive_no_edge`

# Contributing

Thank you for helping make speculative research more testable and less vague.

## Before opening a pull request

1. State one bounded research question.
2. Label each input and output as analytic, simulated, model-inferred, observed
   runtime, instrument-derived, or unresolved.
3. Add a falsification or negative-control test.
4. Preserve raw evidence separately from derived interpretation.
5. Run `python -m unittest discover -s tests -v`.
6. Describe what the change does **not** establish.

## Pull-request scope

Prefer small changes that can be reviewed independently. Do not include:

- credentials, private datasets, personal records, or proprietary material;
- unverifiable performance or physical-capability claims;
- generated result files without configuration and provenance;
- third-party code without its license and attribution; or
- code that performs physical actuation or bypasses a protected stop.

## Research proposals

Use the research-proposal issue form. A useful proposal includes equations or
references, units and frames, required evidence, rejection criteria, expected
cost, and a clear stop condition.

## Community standard

Challenge claims and methods, not people. Good-faith skeptical review is part
of the project. See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

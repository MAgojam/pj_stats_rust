# Development roadmap

Current baseline: library 1.1.0. This remains an unfinished private project.

## Current work

- Independent repository, build/test tooling and private native Apple CI.
- Keep Windows and Ubuntu 26.04 WSL2 compilation local.
- Preserve the existing Python API and independent numerical reference tests.
- Stage only verified platform binaries into Pj; keep source and build caches out of JMOs.

## Future work requiring design and validation

- Extend statistical coverage according to real Pj and other consumer needs.
- Review numerical stability, performance and input validation against independent oracles.
- Consider mixed-model approaches for incomplete repeated measures, uneven measurement
  times and time-varying covariates. These are proposals, not implemented LMM features.
- Maintain classical repeated-measures assumptions and clear interpretation in the manuals.
- Version API/catalog changes explicitly and test both Pj interpreters and service callers.

No dates or unimplemented capabilities are promised. Model extensions need an agreed
statistical specification and reference implementation before coding.

# Project status

Last updated: 2026-12-03

## Current state

- The cross-horizon comparison is still in protocol alignment; existing single-horizon
  analyses are preliminary and should not be treated as the final joint benchmark.
- Data preparation and evaluation work is ongoing outside this repository.
- This public repository is for code and documentation. Licensed market data, credentials,
  local caches, and row-level research artifacts must remain outside it.

## Decisions to finalize

- Horizon definitions and the common training, validation, and out-of-sample periods.
- A forward-looking, midpoint-based label with consistent window boundaries and session
  close handling.
- The prediction score used for all reported metrics and the treatment of zero labels.
- Round-trip spread accounting, applicable fees and taxes, and execution assumptions.

## Next steps

1. Record the shared protocol and verify it against each horizon's implementation.
2. Validate authorized datasets and manifests outside Git; use access-controlled storage
   for any course-restricted data transfer.
3. Re-evaluate each horizon and dataset with the same protocol and out-of-sample dates.
4. Publish only reviewed, license-compliant aggregate results.

This status note contains no market data or performance figures.

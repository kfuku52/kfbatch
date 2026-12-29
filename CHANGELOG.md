# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and releases use
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.26] - 2026-12-29

### Added

- Write gzip-compressed TSVs when the path for `--out_nodes`, `--out_jobs`, or
  the legacy `--out` alias ends in `.gz`.

## [0.4.25] - 2026-12-26

- Add a square project logo for software listings.

## [0.4.24] - 2026-12-14

- Dependabot dependency update (automated metadata).

## [0.4.23] - 2026-12-07

- Dependabot dependency update (automated metadata).

## [0.4.22] - 2026-12-02

### Fixed

- Skip whole-node memory conversion when all Slurm reservations are partial.
  This fixes a pandas 2.3 error while preserving per-node memory uncertainty.

## [0.4.21] - 2026-12-02

### Fixed

- Keep unknown per-node RAM visible across partition aliases for partial Slurm
  reservations. Preserve known CPU counts, explicit memory amounts, and node totals.
- Rank pending Slurm associations only when the account is identifiable. Keep
  missing priority factors distinct from zero and include compute partitions
  whose names start with `login` in the compact table and launch ceilings.
- Use the AGE/UGE `qfree` running-slot total for the group and label the
  per-user breakdown as observed users. Group queued and failed slots show `?`.
- Report skipped quota data rows, honor provider units, and reject ambiguous
  numeric grace columns. Protect node and job TSVs from colliding output paths.
- Preserve missing resource values, validate scheduler input and Slurm hostlists,
  and handle Grid Engine JSON job envelopes. Consolidate job aggregation and
  resource rendering. Exercise installed packages outside the checkout and
  generate the release SBOM from an isolated wheel installation.

## [0.4.20] - 2026-11-16

- Dependabot dependency update (automated metadata).

## [0.4.19] - 2026-11-09

- Dependabot dependency update (automated metadata).

## [0.4.18] - 2026-11-02

- Dependabot dependency update (automated metadata).

## [0.4.17] - 2026-10-26

### Changed

- Simplify tests around scheduler input validation and observable report behavior;
  remove speculative internal input cases and implementation-specific assertions.
- Retain synthetic regressions for repeated job counts, partition resource ceilings,
  unknown memory, and tied-node display order with ordinary scheduler values.

## [0.4.16] - 2026-10-23

### Changed

- Reuse repeated job states, partition fields, memory validation, and Grid Engine
  text array ranges with bounded per-call caches for large scheduler reports.
- Index queue rows once for compact tables and Slurm launch ceilings, and convert
  node memory only for maximum-CPU launch candidates in large queues.
- Select top-node candidates before sorting and format large selections without
  per-row Series creation, preserving ties, numeric coercion, and display order.
- Skip unused Grid Engine resource attributes earlier and precompile the unchanged
  memory expression for unique-token column conversion.
- Add synthetic benchmarks, allocation measurements, and compatibility regressions
  for report values, metadata, missing data, and conversion side effects.

## [0.4.15] - 2026-10-15

### Changed

- Avoid repeated topology-metadata copies in Slurm rendering and launch ceilings,
  preserving the caller's metadata and reservation accounting.
- Defer unused embedded Grid Engine job parsing and validate JSON job fields once.
- Expand reservations from plain records, reuse wildcard targets, and deduplicate
  qfree group members with an order-preserving set.
- Reuse repeated memory, time, and sshare tokens with bounded snapshot-local caches;
  keep mostly unique memory columns on the direct path and preserve scalar rounding.
- Wait for POSIX pipe readiness instead of sleeping between reads, and decode LF
  output without retaining a second full binary-line list. All capture limits and
  timeout/descendant cleanup remain in place.
- Prefer PR merge checks over duplicate branch-push checks, run Python 3.12 tests
  once with coverage, and publish the distributions already validated by tag CI.
- Add synthetic hot-path benchmarks and compatibility regressions for these changes.

## [0.4.14] - 2026-10-15

### Changed

- Aggregate group jobs and normalize Grid Engine job states directly from columns,
  avoiding per-row Series construction and cell lookups on large reports.
- Index Slurm FairShare associations and deduplicate pending job associations
  before ranking, while retaining missing-share and multiple-account semantics.
- Batch Grid Engine snapshot status updates and Slurm request-memory conversion
  while preserving conservative resource ceilings and existing output schemas.
- Install only runtime and test dependencies in the five Python-version CI jobs;
  retain full development tooling in the quality/package job.
- Add repeatable synthetic report benchmarks with output checksums, separate
  wall-time and allocation measurements, and a documented performance audit.
- Remove an interpreter-startup race from the detached-child capture regression
  while retaining its outer timeout and pipe-cleanup assertions.

## [0.4.13] - 2026-10-13

- Notify the central Dependabot controller after prepared updates finish CI.

## [0.4.12] - 2026-10-02

### Fixed

- Apply whole-node Slurm reservations using each node's capacity rather than
  distributing aggregate core counts over heterogeneous nodes.
- Convert partial reservation core counts to Slurm CPU units using node topology;
  suppress affected resource ceilings when parsed topology is unknown.
- Recognize Slurm's normal no-reservations response and reservations of only
  licenses or burst buffers without suppressing unrelated CPU/RAM capacity.
- Reject Grid Engine JSON jobs with missing or invalid required count, owner,
  or state fields and label their all-user results degraded.
- Bound output-capture cleanup when detached descendants retain inherited pipes;
  report incomplete capture instead of hanging or returning a partial success.
- Wait for exiting process-group leaders before retrying macOS cleanup signals so an
  output-limit/exit race retains the correct failure diagnostic.

## [0.4.11] - 2026-09-22

### Fixed

- Preserve fractional file counts until after quota header scaling (for example,
  `0.5 kfiles` now reports 500 files instead of zero).
- Keep Grid Engine group running totals unknown when any qfree queue lacks slot
  data, and require a discovered group identity even with an explicit group ID.
- Treat oversized output lines from optional commands as degraded data, matching
  fixture-file and other command-limit failures instead of aborting the report.

## [0.4.10] - 2026-09-22

### Changed

- Share compact table column sizing and row printing between Slurm and Grid Engine
  summaries, preserving existing output formatting and scheduler calculations.

## [0.4.9] - 2026-09-22

### Fixed

- Preserve inode counts when an aligned quota table has one numeric grace value
  and one empty grace field, including wrapped filesystem rows. Reject ambiguous
  unaligned numeric rows with a diagnostic instead of silently shifting columns.

## [0.4.8] - 2026-09-22

### Changed

- Align installation prerequisites, CLI help, job-count semantics, quota input,
  and TSV interpretation/write behavior with the current implementation.
- Add an offline usage reference with complete Grid Engine and quota examples;
  include it in source distributions. Scheduler behavior is unchanged.

## [0.4.7] - 2026-09-22

### Changed

- Consolidate development setup and verification guidance in CONTRIBUTING, with
  change-specific tests and separate offline, network, and CI validation scopes.
- Add repository-specific agent guidance and a fixture verification skill using
  the existing test suite, without changing scheduler behavior or dependencies.

## [0.4.6] - 2026-09-22

### Fixed

- Preserve Grid Engine job rows regardless of indentation, report partial parses,
  and keep unknown Slurm account data from becoming zero group totals.
- Use one exclusive Slurm state classification for personal, group, and cluster
  totals, including STOPPED and STAGE_OUT aliases.
- Parse empty quota grace columns and scaled inode counts, retain valid POSIX
  quota output on over-limit exits, and match the /home mount itself.
- Preserve zero effective CPUs and exact memory tokens across repeated snapshots.
- Suppress uncertain reservation capacity across all aliases of a physical node
  and bound hostlist range and Cartesian-product expansion.

### Changed

- Separate scheduler parsers and table rendering from orchestration while
  preserving the existing stat module's importable functions and TSV schemas.
- Track parser completeness and command exit diagnostics explicitly.
- Require the full reusable validation workflow before tag publication; cancel
  superseded branch/PR validation without interrupting release publication.

## [0.4.5] - 2026-09-22

### Changed

- Consolidate overlapping CLI, parser, and resource-summary tests around observable
  behavior; remove redundant mock forwarding and configuration-format assertions.

## [0.4.4] - 2026-09-07

### Fixed

- Update CodeQL initialization and analysis together to 4.37.9, and group
  future CodeQL Dependabot updates to prevent incompatible action versions.

## [0.4.2] - 2026-07-31

### Fixed

- Parse SHIROKANE `lfsq` `Gbytes` and `kfiles` columns at their declared scales,
  including comma-separated limits, and distinguish an unrecognized successful
  response from a command failure that may require `qlogin`.

## [0.4.1] - 2026-07-31

### Fixed

- Auto-detect `qstat -F` as the default batch status command when `squeue` is
  unavailable, so bare `kfbatch batch` works on SHIROKANE and other
  AGE/UGE/SGE-only login nodes.

## [0.4.0] - 2026-07-31

### Added

- Add explicit `batch` and `quota` subcommands while preserving bare `kfbatch`
  and its existing options as the batch compatibility interface.
- Add `overview`, `self`, `group`, and `all` batch scopes plus optional per-user
  group breakdowns.
- Discover Slurm groups from `sshare` account associations and AGE/UGE group
  members from `qfree`, with an explicit `--group-id` override.
- Add provider-independent personal/group disk-quota records, standard
  `quota`/`lfs quota` and normalized wrapper parsers, `lfsq`/POSIX auto-detection,
  captured fixture support, and filesystem/owner filtering.

### Changed

- Show group job totals in the default overview when authoritative membership
  data is available, and label the view unavailable instead of inferring it from
  incomplete job data.
- Keep shared group disk usage and limits visually distinct from personal usage.
- Retain Slurm association rows without a FairShare value for group discovery
  while excluding them from FairShare ranks.

### Security

- Never start an interactive `qlogin` automatically; failed SHIROKANE `lfsq`
  queries provide an actionable retry message instead.

## [0.3.0] - 2026-07-31

### Added

- Add an explicit `--current_user` override for remote schedulers and fixture runs.
- Add structured command failures, bounded stdout/stderr and line handling, process
  group termination, and regression coverage for hostile or malformed scheduler
  output.
- Add type checking, wheel-content and metadata validation, subprocess coverage,
  installed-wheel fixture smoke tests, and a tag-driven release workflow with
  checksums, an SBOM, and build provenance attestations.

### Changed

- Require pandas 2.2.2 or newer and test the real minimum without pinning NumPy
  below version 2.
- Interpret Grid Engine lowercase memory suffixes as decimal and uppercase suffixes
  as binary; treat unitless Slurm `%m` request memory as ambiguous rather than GiB.
- Classify all known Slurm job and node states conservatively, preserve `R/Q/X/O`
  totals, and suppress launch ceilings whenever capacity or reservation metadata
  cannot be resolved safely.
- Bound Grid Engine sampling to 100 snapshots and 300 seconds, make repeated
  reservation adjustment idempotent, and pre-index launch heuristic inputs.
- Preserve existing TSV permissions during atomic replacement.

### Fixed

- Reject non-regular fixture inputs without blocking, cap scheduler output without
  deadlocking on full pipes, terminate inherited descendants on timeout, sanitize
  `SQUEUE_*` environment overrides, and avoid exposing command arguments in errors.
- Reject non-empty unrecognized scheduler output and invalid numeric/time fields
  instead of silently reporting zero or free resources.
- Resolve the effective local user independently of spoofable environment variables
  and label FairShare account selection consistently.
- Include every supported Slurm state in job summaries and retain the requested
  number of top rows when the primary metric is unknown.

### Security

- Expand fixture privacy validation to emails, IPv4/IPv6 addresses, absolute paths,
  scheduler identities, and recursively discovered capture-like files.
- Document a private email fallback for vulnerability reports.

## [0.2.1] - 2026-07-30

### Changed

- Parse AGE queue instances and Slurm node blocks in a single pass and retain only
  the documented fixed node schema.
- Build job and node tables from fixed-width tuple records, reuse repeated
  scheduler labels, and replace hot-path array-expression regular expressions
  with direct numeric parsing.
- Spool large command output to disk after 1 MiB and decode it incrementally,
  reducing simultaneous raw-byte and decoded-text retention.
- Add a reproducible synthetic benchmark for large AGE and Slurm parser inputs.

## [0.2.0] - 2026-07-30

### Added

- Compact AGE/UGE/SGE output aligned with the Slurm partition table.
- SHIROKANE AGE and `qfree -c` parsing support.
- Slurm association FairShare and pending-association ranks.
- Explicit scheduler override, module entry point, and `--version`.
- Atomic and schema-separated node/job TSV outputs.
- Synthetic AGE and Slurm regression fixtures with privacy enforcement.

### Changed

- Treat missing partition, reservation, memory, and multi-snapshot data
  conservatively instead of reporting it as available capacity.
- Apply Slurm reservations across every partition alias of a physical node and
  combine user, group, account, QOS, and partition access restrictions.
- Use an explicit stable `sprio` format and label launch values as CPU/RAM-only
  ceilings rather than immediate-start predictions.
- Interpret scheduler memory suffixes as binary units and display GiB.
- Validate positive iteration/display counts and finite command timeouts.

### Fixed

- AGE array-task and modern job-row parsing.
- AGE queue visibility when `qstat` and `qfree` report different queue sets.
- Slurm state classification, hostlist expansion, reservation wildcards, and
  multi-account FairShare labeling.
- Non-zero failure behavior when required Slurm node data is unavailable.

### Security

- Removed live scheduler captures from the maintained tree and added fixture
  checks that reject non-synthetic identities and private network addresses.

[0.4.2]: https://github.com/kfuku52/kfbatch/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/kfuku52/kfbatch/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/kfuku52/kfbatch/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/kfuku52/kfbatch/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/kfuku52/kfbatch/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/kfuku52/kfbatch/releases/tag/v0.2.0

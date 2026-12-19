<!-- BEGIN KF AGENT POLICY: source=https://github.com/kfuku52/kf-agent-policy; version=14; sha256=797b50c1d11bb656731d0e3ea2f4d5f47d56bd715badc5aabe89fe00d8f36369 -->
# Common agent policy

Repository-specific instructions refine or override these defaults.

## Goal and deliverables

Identify the requested outcome, deliverables and observable acceptance criteria.
Use relevant examples and contracts to choose a check that could fail. For a review,
investigation or plan, deliver that analysis. For implementation, keep working
through verification within the authorized scope. Resolve routine choices
without asking for approval of intermediate steps.

## Execution and verification

- Choose the simplest approach that meets the criteria. For long work, check
  progress against them and resume unfinished items after interruptions.
- Exercise affected behavior in the actual target. Use the repository's checks
  for the change and phase. On failure, diagnose the cause, correct it within
  scope and rerun affected checks. Change approach if progress stalls. Never
  weaken checks or hide errors to get a pass.
- If a decision, permission or dependency blocks one part, finish independent
  work. Verify the outcome of an uncertain external write before retrying.
  Stop at verified completion, an explicit limit or a concrete blocker
  with no authorized way forward.
- Finish by checking each deliverable and reviewing the diff. Report results,
  evidence and any unmet criteria, including skipped checks and blockers.

## Repository constraints

- Inspect the worktree and preserve unrelated edits. Keep the task branch or
  use the default branch for new work unless directed otherwise.
- Preserve public APIs, formats and saved data unless a breaking change is
  authorized. Update affected consumers, tests and docs together.
- Validate at trust boundaries and after relevant mutation. Reuse internal
  guarantees. Add runtime checks for concrete failure modes or requirements.
  Keep one-off audits out of normal runs.
- Require demonstrated incompatibility for library pins or upper bounds.
  Keep reproducibility locks separate.

Use the matching skill in `.agents/skills/` for the work in scope.

| Work | Skill | Acceptance |
| --- | --- | --- |
| GitHub push or release | `prepare-github-push` | Version bumped for push, protections and scope preserved |
| Software performance | `benchmark-performance` | Comparable measurements and equivalent results |
| GitHub Actions | `optimize-github-actions` | Required coverage retained, no untrusted PR code on self-hosted runners |
<!-- END KF AGENT POLICY -->

# Working in kfbatch

- Start with the README's usage, output, and accuracy sections, then
  [CONTRIBUTING.md](CONTRIBUTING.md) for setup and verification. Check the worktree
  before edits. Commands run from the repository root in its activated development
  environment; `pyproject.toml` is the tool/dependency configuration.
- Entry points: `kfbatch/cli.py` dispatches batch to `stat.py` and quota to
  `quota.py`; scheduler parsers and rendering are separated as described in
  CONTRIBUTING. `command.py` owns subprocess bounds and failure handling.
- Use CONTRIBUTING's **Local verification** table to select tests, and its
  **Delivery checks** before push. It contains the exact pytest, lint, type,
  security, and build commands; do not invent a second check runner. For reusable
  fixture-based validation use
  [.agents/skills/verify-kfbatch-change/SKILL.md](.agents/skills/verify-kfbatch-change/SKILL.md).
- Preserve CONTRIBUTING's correctness invariants and the README's unit semantics:
  unknown data is not free capacity, additional snapshots cannot increase
  availability, and Slurm launch ceilings are not scheduling predictions. Keep
  site defaults and resource assumptions unchanged unless the task requests them.
- Preserve bare CLI invocation as `batch`, `--out` as the node-output alias,
  separate node/job TSV schemas, and existing imports through `kfbatch.stat`.
- Keep fixtures synthetic. Do not edit/commit live captures, private site settings,
  generated TSVs, coverage output, build artifacts, or local environments. There is
  no checked-in research dataset or separate analysis configuration to tune.
- At completion report changed behavior/files, executed checks and results,
  static-only checks, and environment-dependent omissions. Before publication use
  `prepare-github-push`; follow the existing version/changelog scheme and report
  the destination and commit. Do not create a release tag unless requested.

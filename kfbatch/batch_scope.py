"""Group-aware job aggregation shared by Slurm and Grid Engine reports."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import repeat

from kfbatch.job_states import slurm_bucket as _slurm_bucket, uge_bucket as _uge_bucket


@dataclass(frozen=True)
class JobTotals:
    running: int = 0
    queued: int = 0
    failed: int = 0
    other: int = 0

    def format(self, scheduler):
        if scheduler == "slurm":
            return f"R/Q/X/O={self.running}/{self.queued}/{self.failed}/{self.other}"
        counts = f"R/Q/F={self.running}/{self.queued}/{self.failed}"
        return f"{counts} other={self.other}" if self.other else counts


def _job_bucket_getter(scheduler, row_count):
    """Reuse pure string states within this report, with a bounded vocabulary."""
    is_slurm = scheduler == "slurm"
    cache: dict[str, str] | None = {} if row_count >= 128 else None

    def classify(state, queue):
        nonlocal cache
        if cache is None or type(state) is not str or (not is_slurm and type(queue) is not str):
            return _slurm_bucket(state) if is_slurm else _uge_bucket(state, queue)
        bucket = cache.get(state)
        if bucket is None:
            bucket = _slurm_bucket(state) if is_slurm else _uge_bucket(state, "")
            if len(cache) < 128:
                cache[state] = bucket
            else:
                cache = None
        # An assigned queue changes only an otherwise unclassified UGE state.
        return "running" if not is_slurm and bucket == "other" and queue.strip() else bucket

    return classify


def _job_contributions(frame, scheduler):
    states = frame.get("state", repeat("", len(frame)))
    queues = frame.get("queue_name", repeat("", len(frame)))
    slot_counts = frame.get("total_slots", repeat(0, len(frame)))
    classify = _job_bucket_getter(scheduler, len(frame))
    for state, queue, value in zip(states, queues, slot_counts, strict=True):
        try:
            slots = int(value)
        except (TypeError, ValueError, OverflowError):
            slots = 0
        yield classify(state, queue), max(slots, 0)


def aggregate_jobs(frame, scheduler):
    counts: dict[str, int] = defaultdict(int)
    if frame is not None:
        for bucket, slots in _job_contributions(frame, scheduler):
            counts[bucket] += slots
    return JobTotals(**counts)


def _print_totals(label, totals, scheduler):
    print(f"jobs  {label}:{totals.format(scheduler)}")


def _print_user_breakdown(frame, scheduler, users=None):
    totals_by_user: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    if frame is not None and "user" in frame:
        names = frame["user"].fillna("").astype(str)
        for user, (bucket, slots) in zip(names, _job_contributions(frame, scheduler), strict=True):
            if user:
                totals_by_user[user][bucket] += slots
    for user in sorted(set(users or ()) | totals_by_user.keys()):
        if user:
            print(f"      {user}:{JobTotals(**totals_by_user[user]).format(scheduler)}")


def _slurm_groups(share_frame, current_user, explicit_group):
    if explicit_group:
        members = []
        if share_frame is not None and share_frame.shape[0] > 0:
            members = (
                share_frame.loc[share_frame["account"] == explicit_group, "user"]
                .dropna()
                .astype(str)
                .tolist()
            )
        return [(explicit_group, members)]
    if share_frame is None or share_frame.shape[0] == 0:
        return []
    accounts = (
        share_frame.loc[share_frame["user"].fillna("") == current_user, "account"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )
    groups = []
    for account in accounts:
        members = (
            share_frame.loc[share_frame["account"] == account, "user"].dropna().astype(str).tolist()
        )
        groups.append((account, members))
    return groups


def _print_slurm_group_summary(
    frame,
    share_frame,
    current_user,
    explicit_group,
    by_user,
):
    groups = _slurm_groups(share_frame, current_user, explicit_group)
    if not groups:
        print("jobs  group: unavailable (no Slurm account association was discovered)")
        return False
    if "account" not in frame.columns or (
        not frame.empty and frame["account"].fillna("").str.strip().eq("").any()
    ):
        print("jobs  group: unavailable (squeue output does not contain account data)")
        return False
    for account, members in groups:
        group_frame = frame.loc[frame["account"].fillna("") == account, :]
        _print_totals(f"group[{account}]", aggregate_jobs(group_frame, "slurm"), "slurm")
        if by_user:
            _print_user_breakdown(group_frame, "slurm", members)
    return True


def _qfree_group_context(qfree_frame, explicit_group):
    if qfree_frame is None:
        return "", []
    discovered = str(qfree_frame.attrs.get("group_name", "") or "")
    users = [str(user) for user in qfree_frame.attrs.get("group_users", []) if str(user)]
    if not discovered or (explicit_group and explicit_group != discovered):
        return "", []
    return discovered, users


def _print_uge_group_summary(frame, qfree_frame, explicit_group, by_user):
    group_name, members = _qfree_group_context(qfree_frame, explicit_group)
    has_all_users = bool(frame.attrs.get("all_users", False))
    if group_name:
        slots = qfree_frame["group_slots"]
        running = qfree_frame.attrs.get("group_slots_total")
        if "group_slots_total" not in qfree_frame.attrs:
            running = int(slots.sum()) if len(slots) and slots.notna().all() else None
        if running is None:
            running = "?"
        print(f"jobs  group[{group_name}]:R/Q/F={running}/?/?  (qfree running total only)")
        if by_user and members and has_all_users and "user" in frame.columns:
            print("      Observed users in qfree (all-user qstat slots):")
            group_frame = frame.loc[frame["user"].isin(members)]
            _print_user_breakdown(group_frame, "uge", members)
        return True
    if not has_all_users:
        detail = "all-user qstat and qfree group data are unavailable"
    else:
        detail = "qfree did not identify the current AGE/UGE group"
    print(f"jobs  group: unavailable ({detail})")
    return False


def print_group_job_summary(
    frame,
    *,
    scheduler,
    current_user,
    group_id="",
    by_user=False,
    share_frame=None,
    qfree_frame=None,
):
    """Print group totals without guessing a group identity."""

    if scheduler == "slurm":
        printed = _print_slurm_group_summary(
            frame,
            share_frame,
            current_user,
            group_id,
            by_user,
        )
    else:
        printed = _print_uge_group_summary(frame, qfree_frame, group_id, by_user)
    print("")
    return printed

import gzip
import os
import shlex
import signal
import sys
import time
import zlib
from types import SimpleNamespace

import pandas
import pytest

import kfbatch.command as command_module
import kfbatch.stat as stat_module
from kfbatch.command import decode_scheduler_output
from kfbatch.memory import (
    floor_gib,
    grid_engine_memory_text_to_gib,
    memory_text_to_gib,
    slurm_request_memory_gib,
)
from kfbatch.stat import (
    SLURM_SQUEUE_PARSE_FIELDS,
    KFBatchCommandError,
    KFBatchUsageError,
    adjust_ram_unit,
    apply_slurm_reservations,
    get_command_stdout_lines,
    get_df,
    get_qfree_df,
    get_qstat_df,
    get_scheduler_from_command,
    get_scontrol_node_df,
    get_scontrol_reservation_df,
    get_slurm_fairshare_rank_summary,
    get_slurm_launch_heuristic_df,
    get_sprio_df,
    get_squeue_command_for_parsing,
    get_squeue_user_df,
    get_sshare_df,
    get_uge_json_job_df,
    get_user_df,
    mark_unresolved_slurm_reservations,
    print_queued_job_summary,
    print_slurm_compact_summary,
    print_slurm_fairshare_rank_summary,
    print_uge_compact_summary,
)


def test_get_scheduler_from_command_accepts_full_path():
    assert get_scheduler_from_command("/usr/bin/squeue") == "slurm"
    assert get_scheduler_from_command("/opt/sge/bin/qstat -F") == "uge"


def test_get_squeue_command_for_parsing_adds_required_flags():
    command = get_squeue_command_for_parsing("squeue")
    tokens = shlex.split(command)
    assert tokens[0] == "squeue"
    assert "-h" in tokens
    assert "-o" in tokens
    assert SLURM_SQUEUE_PARSE_FIELDS in tokens


def test_get_squeue_command_for_parsing_overrides_explicit_format_equals():
    command = get_squeue_command_for_parsing("squeue -u current_user -p epyc --format=%i")
    tokens = shlex.split(command)
    assert "-h" in tokens
    assert tokens[1:5] == ["-u", "current_user", "-p", "epyc"]
    assert not any(token.startswith("--format=") for token in tokens)
    assert "-o" in tokens
    assert SLURM_SQUEUE_PARSE_FIELDS in tokens


def test_get_squeue_command_for_parsing_overrides_short_o_attached():
    command = get_squeue_command_for_parsing("squeue -o%i")
    tokens = shlex.split(command)
    assert "-h" in tokens
    assert not any(token.startswith("-o") and token != "-o" for token in tokens)
    assert tokens.count("-o") == 1
    assert SLURM_SQUEUE_PARSE_FIELDS in tokens


def test_get_command_stdout_lines_empty_command_allow_failure():
    out = get_command_stdout_lines("", allow_failure=True, quiet_failure=True)
    assert out is None


def test_get_command_stdout_lines_empty_command_raises():
    with pytest.raises(KFBatchCommandError):
        get_command_stdout_lines("", allow_failure=False, quiet_failure=True)


def test_get_command_stdout_lines_missing_example_file_allow_failure(tmp_path):
    out = get_command_stdout_lines(
        "echo hi",
        example_file=str(tmp_path / "missing"),
        allow_failure=True,
        quiet_failure=True,
    )
    assert out is None


def test_get_command_stdout_lines_malformed_command_allow_failure():
    out = get_command_stdout_lines("'", allow_failure=True, quiet_failure=True)
    assert out is None


def test_get_command_stdout_lines_malformed_command_raises():
    with pytest.raises(KFBatchCommandError):
        get_command_stdout_lines("'", allow_failure=False, quiet_failure=True)


def test_get_command_stdout_lines_replaces_invalid_utf8(tmp_path):
    fixture = tmp_path / "invalid-utf8.txt"
    fixture.write_bytes(b"valid\ninvalid-\xff-name\n")
    lines = get_command_stdout_lines(
        "unused",
        example_file=str(fixture),
        command_name="fixture",
    )
    assert lines == ["valid", "invalid-\ufffd-name"]


def test_get_command_stdout_lines_rejects_excessive_output(monkeypatch):
    monkeypatch.setattr(command_module, "MAX_STDOUT_BYTES", 16)
    code = "import sys; sys.stdout.write('first\\n' + 'x' * 64 + '\\nlast')"
    command = f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"
    with pytest.raises(KFBatchCommandError) as captured:
        get_command_stdout_lines(command, command_name="large fixture")
    assert captured.value.output_limited is True


def test_get_command_stdout_lines_rejects_fifo_example_file(tmp_path):
    fifo = tmp_path / "scheduler.fifo"
    os.mkfifo(fifo)
    with pytest.raises(KFBatchCommandError, match="only regular files"):
        get_command_stdout_lines("unused", example_file=str(fifo), timeout_seconds=0.01)


def test_get_command_stdout_lines_kills_descendants_on_timeout(tmp_path):
    marker = tmp_path / "descendant-survived"
    child_code = (
        f"import pathlib,time;time.sleep(0.4);pathlib.Path({str(marker)!r}).write_text('survived')"
    )
    parent_code = (
        "import subprocess,sys,time;"
        f"subprocess.Popen([sys.executable,'-c',{child_code!r}]);"
        "time.sleep(5)"
    )
    command = f"{shlex.quote(sys.executable)} -c {shlex.quote(parent_code)}"
    with pytest.raises(KFBatchCommandError) as captured:
        get_command_stdout_lines(command, timeout_seconds=0.05)
    assert captured.value.timed_out is True
    time.sleep(0.5)
    assert not marker.exists()


@pytest.mark.parametrize("group_exists", [False, True])
def test_cleanup_reaps_exited_leader_and_still_signals_descendants(monkeypatch, group_exists):
    signals = []

    class ExitedProcess:
        pid = 12345

        def wait(self, timeout):
            return 0

    def signal_group(pid, sig):
        signals.append((pid, sig))
        if len(signals) == 1:
            raise PermissionError("exited leader")
        if not group_exists:
            raise ProcessLookupError("group no longer exists")

    monkeypatch.setattr(command_module.os, "killpg", signal_group)
    command_module._signal_process_group(ExitedProcess(), signal.SIGTERM)
    assert signals == [(12345, signal.SIGTERM), (12345, signal.SIGTERM)]


@pytest.mark.parametrize("leader_running", [False, True])
def test_cleanup_does_not_hide_permission_failures(monkeypatch, leader_running):
    class Process:
        pid = 12345

        def wait(self, timeout):
            if leader_running:
                raise command_module.subprocess.TimeoutExpired("fixture", timeout)
            return 0

    def denied_signal(*_):
        raise PermissionError("access denied")

    monkeypatch.setattr(command_module.os, "killpg", denied_signal)
    with pytest.raises(PermissionError, match="access denied"):
        command_module._signal_process_group(Process(), signal.SIGTERM)


@pytest.mark.parametrize("timeout", [-1, float("nan"), float("inf"), "invalid"])
def test_get_command_stdout_lines_rejects_invalid_direct_timeout(timeout):
    with pytest.raises(KFBatchCommandError, match="timeout must be"):
        get_command_stdout_lines("true", timeout_seconds=timeout)


def test_get_command_stdout_lines_does_not_echo_sensitive_argv():
    secret = "PLACEHOLDER_SECRET_9b5f"
    command = (
        f"{shlex.quote(sys.executable)} -c {shlex.quote('raise SystemExit(2)')} --token={secret}"
    )
    with pytest.raises(KFBatchCommandError) as captured:
        get_command_stdout_lines(command, command_name="secret fixture")
    assert secret not in str(captured.value)
    assert captured.value.returncode == 2


def test_get_command_stdout_lines_removes_ambient_squeue_filters(
    tmp_path,
    monkeypatch,
):
    executable = tmp_path / "squeue"
    executable.write_text(
        f"#!{sys.executable}\nimport os\nprint(os.environ.get('SQUEUE_USERS', '<unset>'))\n",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    monkeypatch.setenv("SQUEUE_USERS", "someone_else")
    assert get_command_stdout_lines(str(executable)) == ["<unset>"]


def test_decode_scheduler_output_falls_back_from_unknown_locale(monkeypatch):
    monkeypatch.setattr(command_module.locale, "getpreferredencoding", lambda _do_setlocale: "x")
    assert decode_scheduler_output("日本語".encode()) == "日本語"


def test_decode_scheduler_output_prefers_utf8_over_single_byte_locale(monkeypatch):
    monkeypatch.setattr(
        command_module.locale,
        "getpreferredencoding",
        lambda _do_setlocale: "iso8859-1",
    )
    assert decode_scheduler_output("日本語".encode()) == "日本語"


def test_get_command_stdout_lines_bounds_error_detail(monkeypatch):
    monkeypatch.setattr(command_module, "STDERR_DETAIL_LIMIT_BYTES", 8)
    code = "import sys; sys.stderr.write('0123456789'); raise SystemExit(2)"
    command = f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"
    with pytest.raises(KFBatchCommandError, match=r"01234567\n\[stderr truncated\]"):
        get_command_stdout_lines(command, command_name="failed fixture")


def test_get_squeue_user_df_parses_literal_backslash_t():
    lines = [
        r"2001_[106-239%239]\tepyc\tanalysis_array\tuser_b\tPD\t0:00\t1\t(Priority)",
        "",
    ]
    df = get_squeue_user_df(lines)
    assert df.shape[0] == 1
    assert df.at[0, "job_id"] == "2001_[106-239%239]"
    assert df.at[0, "partition"] == "epyc"
    assert df.at[0, "total_slots"] == 134
    assert bool(df.at[0, "task_count_estimated"]) is False


def test_get_squeue_user_df_marks_truncated_array_as_estimated():
    lines = [
        "2001_[106-239%\tepyc\tanalysis_array\tuser_b\tPD\t0:00\t1\t(Priority)",
    ]
    df = get_squeue_user_df(lines)
    assert df.shape[0] == 1
    assert df.at[0, "total_slots"] == 134
    assert bool(df.at[0, "task_count_estimated"]) is True


def test_get_squeue_user_df_parses_extended_slurm_fields():
    lines = [
        "2002\tepyc\tanalysis_one\tcurrent_user\taccount_a\tPD\t0:00\t1\t1\t1G\t00:05:00\t(Priority)",
    ]
    df = get_squeue_user_df(lines)
    assert df.shape[0] == 1
    assert df.at[0, "account"] == "account_a"
    assert int(df.at[0, "req_cpus"]) == 1
    assert df.at[0, "req_mem"] == "1G"
    assert df.at[0, "time_limit"] == "00:05:00"
    assert df.at[0, "pending_reason"] == "Priority"
    assert bool(df.at[0, "resource_fields_complete"]) is True


def test_get_squeue_user_df_marks_legacy_slurm_fields_as_incomplete():
    lines = [
        "2002\tepyc\tanalysis_one\tcurrent_user\tPD\t0:00\t1\t(Priority)",
    ]
    df = get_squeue_user_df(lines)
    assert df.shape[0] == 1
    assert int(df.at[0, "req_cpus"]) == 0
    assert df.at[0, "req_mem"] == ""
    assert bool(df.at[0, "resource_fields_complete"]) is False


def test_get_squeue_user_df_keeps_legacy_account_empty():
    lines = [
        "15243876\tepyc\twrap\tkfuku\tPD\t0:00\t1\t1\t1G\t00:05:00\t(Priority)",
    ]
    df = get_squeue_user_df(lines)
    assert df.shape[0] == 1
    assert df.at[0, "account"] == ""
    assert df.at[0, "pending_reason"] == "Priority"


def test_get_squeue_user_df_skips_tab_delimited_header():
    df = get_squeue_user_df(
        ["JOBID\tPARTITION\tNAME\tUSER\tACCOUNT\tST\tTIME\tNODES\tCPUS\tMEM\tLIMIT\tNODELIST"]
    )
    assert df.shape[0] == 0
    assert df.attrs["recognized_header"] is True
    assert df.attrs["candidate_rows"] == 0


def test_get_scontrol_node_df_skips_nodes_without_partition_and_marks_reserved():
    lines = [
        "NodeName=n1 Arch=x86_64 CPUAlloc=4 CPUEfctv=16 CPUTot=16 RealMemory=32000 AllocMem=16000 FreeMem=16000 State=IDLE Partitions=p1",
        "NodeName=n2 Arch=x86_64 CPUAlloc=8 CPUEfctv=16 CPUTot=16 RealMemory=32000 AllocMem=24000 FreeMem=8000 State=MIXED+RESERVED Partitions=p1",
        "NodeName=n3 Arch=x86_64 CPUAlloc=0 CPUEfctv=8 CPUTot=8 RealMemory=16000 AllocMem=1000 FreeMem=15000 State=IDLE Partitions=(null)",
    ]
    df = get_scontrol_node_df(lines, partition_state_map={"p1": "UP"})
    assert sorted(df["node_name"].tolist()) == ["n1", "n2"]
    assert df.loc[df["node_name"] == "n1", "status"].iloc[0] == ""
    assert df.loc[df["node_name"] == "n2", "status"].iloc[0] == ""
    marked = mark_unresolved_slurm_reservations(df, pandas.DataFrame())
    assert marked.loc[marked["node_name"] == "n2", "status"].iloc[0] == "reservation_unresolved"


def test_get_scontrol_node_df_marks_inactive_partition_as_abnormal():
    lines = [
        "NodeName=n1 Arch=x86_64 CPUAlloc=4 CPUEfctv=16 CPUTot=16 RealMemory=32000 AllocMem=16000 FreeMem=16000 State=IDLE Partitions=p1",
    ]
    df = get_scontrol_node_df(lines, partition_state_map={"p1": "INACTIVE"})
    assert df.shape[0] == 1
    assert df.at[0, "status"] == "partition_state=INACTIVE"
    assert int(df.at[0, "ncore_available"]) == 0


def test_get_scontrol_node_df_treats_unknown_partition_metadata_as_abnormal():
    lines = [
        "NodeName=n1 Arch=x86_64 CPUAlloc=4 CPUEfctv=16 CPUTot=16 "
        "RealMemory=32000 AllocMem=16000 FreeMem=16000 State=IDLE Partitions=p1",
    ]
    df = get_scontrol_node_df(lines, partition_state_map={})
    assert df.shape[0] == 1
    assert df.at[0, "status"] == "partition_state=UNKNOWN"


def test_get_scontrol_node_df_accepts_case_insensitive_up_with_suffix():
    lines = [
        "NodeName=n1 Arch=x86_64 CPUAlloc=4 CPUEfctv=16 CPUTot=16 RealMemory=32000 AllocMem=16000 FreeMem=16000 State=IDLE Partitions=p1",
    ]
    df = get_scontrol_node_df(lines, partition_state_map={"p1": "up*"})
    assert df.shape[0] == 1
    assert df.at[0, "status"] == ""


def test_get_scontrol_node_df_marks_up_plus_drain_partition_as_abnormal():
    lines = [
        "NodeName=n1 Arch=x86_64 CPUAlloc=4 CPUEfctv=16 CPUTot=16 RealMemory=32000 AllocMem=16000 FreeMem=16000 State=IDLE Partitions=p1",
    ]
    df = get_scontrol_node_df(lines, partition_state_map={"p1": "UP+DRAIN"})
    assert df.shape[0] == 1
    assert df.at[0, "status"] == "partition_state=UP+DRAIN"


def test_get_scontrol_node_df_clips_negative_available_core_count():
    lines = [
        "NodeName=n1 Arch=x86_64 CPUAlloc=20 CPUEfctv=16 CPUTot=16 RealMemory=32000 FreeMem=16000 State=IDLE Partitions=p1",
    ]
    df = get_scontrol_node_df(lines, partition_state_map={"p1": "UP"})
    assert df.shape[0] == 1
    assert int(df.at[0, "ncore_available"]) == 0


def test_get_scontrol_node_df_uses_schedulable_memory_over_free_mem():
    lines = [
        "NodeName=n1 Arch=x86_64 CPUAlloc=4 CPUEfctv=16 CPUTot=16 RealMemory=32000 AllocMem=28000 FreeMem=31000 State=IDLE Partitions=p1",
    ]
    df = get_scontrol_node_df(lines, partition_state_map={"p1": "UP"})
    assert df.shape[0] == 1
    assert df.at[0, "hc:mem_req"] == "4000M"


def test_get_scontrol_node_df_preserves_unknown_memory():
    lines = [
        "NodeName=n1 Arch=x86_64 CPUAlloc=4 CPUEfctv=16 CPUTot=16 State=IDLE Partitions=p1",
    ]
    df = get_scontrol_node_df(lines, partition_state_map={"p1": "UP"})
    assert df.shape[0] == 1
    assert pandas.isna(df.at[0, "hc:mem_req"])
    assert pandas.isna(df.at[0, "hl:mem_total"])
    assert bool(df.at[0, "hc:mem_req_known"]) is False
    assert bool(df.at[0, "hl:mem_total_known"]) is False
    assert "memory_total=UNKNOWN" in df.at[0, "status"]


@pytest.mark.parametrize(
    "state",
    [
        "IDLE*",
        "IDLE+COMPLETING",
        "IDLE+UNKNOWN_NEW_FLAG",
    ],
)
def test_get_scontrol_node_df_suppresses_unavailable_or_unknown_states(state):
    lines = [
        "NodeName=n1 Arch=x86_64 CPUAlloc=0 CPUEfctv=16 CPUTot=16 "
        f"RealMemory=64000 AllocMem=0 FreeMem=64000 State={state} Partitions=p1",
    ]
    df = get_scontrol_node_df(lines, partition_state_map={"p1": "UP"})
    assert df.at[0, "status"] != ""
    assert int(df.at[0, "ncore_available"]) == 0
    assert df.at[0, "hc:mem_req"] == "0M"


@pytest.mark.parametrize(
    ("fields", "expected_status"),
    [
        (
            "CPUAlloc=0 CPUEfctv=16 CPUTot=16 RealMemory=64000 AllocMem=0",
            "node_state=UNKNOWN",
        ),
        (
            "CPUEfctv=16 CPUTot=16 RealMemory=64000 AllocMem=0 State=IDLE",
            "cpu_alloc=UNKNOWN",
        ),
        (
            "CPUAlloc=0 CPUEfctv=16 CPUTot=16 RealMemory=64000 FreeMem=60000 State=IDLE",
            "memory_alloc=UNKNOWN",
        ),
    ],
)
def test_get_scontrol_node_df_suppresses_missing_required_metadata(
    fields,
    expected_status,
):
    df = get_scontrol_node_df(
        [f"NodeName=n1 Arch=x86_64 {fields} Partitions=p1"],
        partition_state_map={"p1": "UP"},
    )
    assert expected_status in df.at[0, "status"]
    assert int(df.at[0, "ncore_available"]) == 0
    assert bool(df.at[0, "hc:mem_req_known"]) is False or df.at[0, "hc:mem_req"] == "0M"


def test_get_scontrol_reservation_df_counts_explicit_core_ids_and_single_node_fallback():
    lines = [
        "ReservationName=r1 StartTime=2026-03-06T12:00:00 EndTime=2026-03-07T12:00:00 Duration=1-00:00:00",
        "Nodes=node20 NodeCnt=1 CoreCnt=8 PartitionName=epyc Flags=IGNORE_JOBS State=ACTIVE TRES=cpu=8,mem=64G,node=1,billing=8",
        "NodeName=node20 CoreIDs=0-2,4,6-8",
        "",
        "ReservationName=r2 StartTime=2026-03-06T12:00:00 EndTime=2026-03-07T12:00:00 Duration=1-00:00:00",
        "Nodes=node21 NodeCnt=1 CoreCnt=6 PartitionName=epyc Flags=IGNORE_JOBS State=ACTIVE",
        "NodeName=node21 CoreIDs=(null)",
    ]
    df = get_scontrol_reservation_df(lines)
    assert df.shape[0] == 2
    assert int(df.loc[df["node_name"] == "node20", "reserved_cores"].iloc[0]) == 7
    assert int(df.loc[df["node_name"] == "node20", "reserved_mem_mb"].iloc[0]) == 65536
    assert int(df.loc[df["node_name"] == "node21", "reserved_cores"].iloc[0]) == 6


def test_get_scontrol_reservation_df_parses_multiline_hostlists_and_access():
    lines = [
        "ReservationName=active_hold StartTime=2026-07-30T09:00:00",
        " Nodes=node[01-02] NodeCnt=2 CoreCnt=16",
        " PartitionName=epyc TRES=cpu=16,mem=32G,node=2",
        " Users=current_user State=ACTIVE",
        "",
        "ReservationName=old_hold Nodes=node03 NodeCnt=1 CoreCnt=4",
        " PartitionName=epyc TRES=cpu=4,mem=4G,node=1",
        " Users=other_user State=INACTIVE",
    ]
    df = get_scontrol_reservation_df(lines, current_user="current_user")
    assert df["node_name"].tolist() == ["node01", "node02"]
    assert df["whole_node"].tolist() == [True, True]
    assert df["reserved_cores"].tolist() == [0, 0]
    assert df["reserved_mem_mb"].tolist() == [0, 0]
    assert df["accessible"].tolist() == [True, True]


def test_get_scontrol_reservation_df_expands_compound_hostlists():
    lines = [
        "ReservationName=compound Nodes=rack[1-2]n[01-02] NodeCnt=4 CoreCnt=8 "
        "PartitionName=p1 Users=other State=ACTIVE",
    ]
    df = get_scontrol_reservation_df(lines, current_user="current_user")
    assert df["node_name"].tolist() == [
        "rack1n01",
        "rack1n02",
        "rack2n01",
        "rack2n02",
    ]
    assert df["whole_node"].all()


def test_reservation_access_requires_every_configured_dimension():
    lines = [
        "ReservationName=restricted Nodes=n1 NodeCnt=1 CoreCnt=4 "
        "PartitionName=p1 Users=ALL Accounts=project_b State=ACTIVE",
    ]
    denied = get_scontrol_reservation_df(
        lines,
        current_user="current_user",
        current_accounts={"project_a"},
    )
    allowed = get_scontrol_reservation_df(
        lines,
        current_user="current_user",
        current_accounts={"project_b"},
    )
    assert denied.at[0, "accessible"] == False  # noqa: E712
    assert allowed.at[0, "accessible"] == True  # noqa: E712


def test_reservation_access_is_conservative_for_specific_qos_and_supports_deny_lists():
    qos_lines = [
        "ReservationName=qos Nodes=n1 NodeCnt=1 CoreCnt=4 "
        "PartitionName=p1 Users=ALL QOS=urgent State=ACTIVE",
    ]
    denied_user_lines = [
        "ReservationName=deny Nodes=n1 NodeCnt=1 CoreCnt=4 "
        "PartitionName=p1 Users=-blocked State=ACTIVE",
    ]
    qos = get_scontrol_reservation_df(qos_lines, current_user="current_user")
    blocked = get_scontrol_reservation_df(denied_user_lines, current_user="blocked")
    allowed = get_scontrol_reservation_df(denied_user_lines, current_user="current_user")
    assert qos.at[0, "accessible"] == False  # noqa: E712
    assert blocked.at[0, "accessible"] == False  # noqa: E712
    assert allowed.at[0, "accessible"] == True  # noqa: E712


def test_get_scontrol_reservation_df_normalizes_null_partition():
    lines = [
        "ReservationName=global Nodes=n1 NodeCnt=1 CoreCnt=4 "
        "PartitionName=(null) Users=other State=ACTIVE",
    ]
    df = get_scontrol_reservation_df(lines, current_user="current_user")
    assert df.at[0, "queue_name"] == ""


def test_get_scontrol_reservation_df_marks_multi_node_null_core_ids_unresolved():
    lines = [
        "ReservationName=r Nodes=n[1-2] NodeCnt=2 CoreCnt=8 "
        "PartitionName=p1 Users=other State=ACTIVE",
        "NodeName=n1 CoreIDs=(null)",
        "NodeName=n2 CoreIDs=(null)",
    ]
    df = get_scontrol_reservation_df(lines, current_user="current_user")
    assert df.shape[0] == 0
    assert df.attrs["warnings"]
    assert df.attrs["unresolved_partitions"] == ["p1"]


def test_unresolved_reservation_partition_suppresses_resource_ceiling():
    df_node = pandas.DataFrame(
        {
            "queue_name": ["p1", "p2"],
            "node_name": ["n1", "n2"],
            "status": ["", ""],
            "ncore_available": [8, 8],
            "hc:mem_req": ["8000M", "8000M"],
            "hc:mem_req_known": [True, True],
        }
    )
    out = stat_module.suppress_slurm_resource_ceiling(
        df_node,
        {"p1"},
        "reservation_state=UNKNOWN",
    )
    assert out["ncore_available"].tolist() == [0, 8]
    assert out["hc:mem_req"].tolist() == ["0M", "8000M"]
    assert out["status"].tolist() == ["reservation_state=UNKNOWN", ""]


def test_apply_slurm_reservations_subtracts_partial_cores_and_marks_missing_memory_unknown():
    df_node = pandas.DataFrame(
        {
            "queue_name": ["epyc"],
            "node_name": ["node20"],
            "ncore_resv": [0],
            "ncore_available": [32],
            "ncore_total": [64],
            "hl:mem_total": ["64000M"],
            "hc:mem_req": ["32000M"],
            "status": [""],
        }
    )
    df_reservation = pandas.DataFrame(
        {
            "queue_name": ["epyc"],
            "node_name": ["node20"],
            "reservation_name": ["r1"],
            "reserved_cores": [6],
        }
    )
    out = apply_slurm_reservations(df_node, df_reservation)
    assert int(out.at[0, "ncore_resv"]) == 6
    assert int(out.at[0, "ncore_available"]) == 26
    assert int(out.at[0, "reservation_cores"]) == 6
    assert pandas.isna(out.at[0, "reservation_mem_mb"])
    assert pandas.isna(out.at[0, "hc:mem_req"])


def test_apply_slurm_reservations_uses_explicit_reserved_memory_when_available():
    df_node = pandas.DataFrame(
        {
            "queue_name": ["epyc"],
            "node_name": ["node20"],
            "ncore_resv": [0],
            "ncore_available": [32],
            "ncore_total": [64],
            "hl:mem_total": ["64000M"],
            "hc:mem_req": ["32000M"],
            "status": [""],
        }
    )
    df_reservation = pandas.DataFrame(
        {
            "queue_name": ["epyc"],
            "node_name": ["node20"],
            "reservation_name": ["r1"],
            "reserved_cores": [6],
            "reserved_mem_mb": [14000],
        }
    )
    out = apply_slurm_reservations(df_node, df_reservation)
    assert int(out.at[0, "reservation_mem_mb"]) == 14000
    assert out.at[0, "hc:mem_req"] == "18000M"
    twice = apply_slurm_reservations(out, df_reservation)
    assert int(twice.at[0, "ncore_available"]) == 26
    assert twice.at[0, "hc:mem_req"] == "18000M"


def test_apply_slurm_reservations_subtracts_from_every_partition_alias():
    df_node = pandas.DataFrame(
        {
            "queue_name": ["p1", "p2"],
            "node_name": ["node20", "node20"],
            "ncore_resv": [0, 0],
            "ncore_available": [32, 32],
            "ncore_total": [64, 64],
            "hl:mem_total": ["64000M", "64000M"],
            "hc:mem_req": ["32000M", "32000M"],
            "status": ["", ""],
        }
    )
    df_reservation = pandas.DataFrame(
        {
            "queue_name": ["p1"],
            "node_name": ["node20"],
            "reservation_name": ["r1"],
            "reserved_cores": [8],
            "reserved_mem_mb": [8000],
            "accessible": [False],
        }
    )
    out = apply_slurm_reservations(df_node, df_reservation)
    assert out["ncore_available"].tolist() == [24, 24]
    assert out["hc:mem_req"].tolist() == ["24000M", "24000M"]


def test_apply_slurm_reservations_expands_all_nodes_within_partition():
    df_node = pandas.DataFrame(
        {
            "queue_name": ["p1", "p1", "p2"],
            "node_name": ["n1", "n2", "n3"],
            "ncore_resv": [0, 0, 0],
            "ncore_available": [8, 8, 8],
            "ncore_total": [8, 8, 8],
            "hl:mem_total": ["8000M", "8000M", "8000M"],
            "hc:mem_req": ["8000M", "8000M", "8000M"],
            "status": ["", "", ""],
        }
    )
    df_reservation = get_scontrol_reservation_df(
        [
            "ReservationName=all_p1 Nodes=ALL NodeCnt=2 CoreCnt=0 "
            "PartitionName=p1 Users=other State=ACTIVE",
        ],
        current_user="current_user",
    )
    out = apply_slurm_reservations(df_node, df_reservation)
    assert out["ncore_available"].tolist() == [0, 0, 8]
    assert out["hc:mem_req"].tolist() == ["0M", "0M", "8000M"]


def test_get_sprio_df_parses_pending_priority_table():
    lines = [
        "          JOBID PARTITION   PRIORITY       SITE        AGE  FAIRSHARE    JOBSIZE  PARTITION",
        "           2002 epyc           12721          0          0       2708         14      10000",
    ]
    df = get_sprio_df(lines)
    assert df.shape[0] == 1
    assert df.at[0, "job_id"] == "2002"
    assert int(df.at[0, "priority"]) == 12721
    assert int(df.at[0, "fairshare"]) == 2708


def test_get_sprio_df_parses_stable_pipe_format():
    df = get_sprio_df(["2002|epyc|12721|0|0|2708|14|10000"])
    assert df.shape[0] == 1
    assert df.at[0, "partition"] == "epyc"
    assert int(df.at[0, "priority"]) == 12721
    assert int(df.at[0, "fairshare"]) == 2708


def test_get_sshare_df_parses_pipe_output_and_skips_account_summary():
    lines = [
        "Account|User|RawShares|NormShares|RawUsage|EffectvUsage|FairShare",
        "general_analysis||1|0.040000|1000000|0.800000|",
        " general_analysis|kfuku|1|0.000429|41192861|0.015753|0.005691",
    ]
    df = get_sshare_df(lines)
    assert df.shape[0] == 1
    assert df.at[0, "account"] == "general_analysis"
    assert df.at[0, "user"] == "kfuku"
    assert float(df.at[0, "fairshare"]) == pytest.approx(0.005691)


def test_get_slurm_fairshare_rank_summary_reports_overall_and_pending_ranks():
    df_job = pandas.DataFrame(
        {
            "job_id": ["1", "2", "3"],
            "user": ["alice", "kfuku", "zeta"],
            "account": ["general_analysis", "general_analysis", "general_analysis"],
            "state": ["PD", "PD", "R"],
        }
    )
    df_share = get_sshare_df(
        [
            "Account|User|RawShares|NormShares|RawUsage|EffectvUsage|FairShare",
            " general_analysis|alice|1|0.1|100|0.001|0.900000",
            " general_analysis|bob|1|0.1|200|0.002|0.500000",
            " general_analysis|kfuku|1|0.1|300|0.003|0.005691",
            " general_analysis|zeta|1|0.1|400|0.004|0.001000",
        ]
    )
    summary = get_slurm_fairshare_rank_summary(
        df_job=df_job, df_share=df_share, current_user="kfuku"
    )
    assert summary["overall_rank"] == 3
    assert summary["overall_total"] == 4
    assert summary["pending_rank"] == 2
    assert summary["pending_total"] == 2


def test_fairshare_summary_discloses_multi_account_selection(capsys):
    df_share = get_sshare_df(
        [
            "Account|User|RawShares|NormShares|RawUsage|EffectvUsage|FairShare",
            " account_a|current_user|1|0.1|10|0.1|0.400000",
            " account_b|current_user|1|0.1|20|0.2|0.600000",
        ]
    )
    summary = get_slurm_fairshare_rank_summary(
        df_job=pandas.DataFrame(),
        df_share=df_share,
        current_user="current_user",
    )
    assert summary["account"] == "account_b"
    assert summary["association_count"] == 2
    print_slurm_fairshare_rank_summary(summary)
    assert "selected=best_of_2_associations" in capsys.readouterr().out


def test_fairshare_summary_labels_distinct_pending_account(capsys):
    df_share = get_sshare_df(
        [
            "Account|User|RawShares|NormShares|RawUsage|EffectvUsage|FairShare",
            " account_a|current_user|1|0.1|10|0.1|0.900000",
            " account_b|current_user|1|0.1|20|0.2|0.400000",
            " account_b|other|1|0.1|30|0.3|0.800000",
        ]
    )
    df_job = pandas.DataFrame(
        {
            "job_id": ["1", "2"],
            "user": ["current_user", "current_user"],
            "account": ["account_a", "account_b"],
            "state": ["R", "PD"],
        }
    )
    summary = get_slurm_fairshare_rank_summary(
        df_job=df_job,
        df_share=df_share,
        current_user="current_user",
    )
    assert summary["account"] == "account_a"
    assert summary["pending_account"] == "account_b"
    print_slurm_fairshare_rank_summary(summary)
    out = capsys.readouterr().out
    assert "account=account_a" in out
    assert "pending_account=account_b" in out


def test_fairshare_pending_associations_deduplicate_jobs_and_count_missing_shares():
    shares = pandas.DataFrame(
        {
            "user": ["current_user", "current_user", "user_a", "other_user"],
            "account": ["account_a", "account_b", "account_a", "account_a"],
            "fairshare": [0.7, 0.9, 0.8, float("nan")],
        }
    )
    jobs = pandas.DataFrame(
        {
            "user": ["current_user", "user_a", "other_user", "missing_user"] * 100,
            "account": ["account_b", "", "account_a", ""] * 100,
            "state": ["PENDING"] * 400,
        }
    )
    summary = get_slurm_fairshare_rank_summary(jobs, shares, "current_user")
    assert summary["account"] == "account_b"
    assert summary["overall_total"] == 3
    assert summary["pending_total"] == 2
    assert summary["pending_rank"] == 1
    assert summary["pending_missing"] == 2


@pytest.mark.parametrize("include_account", [False, True])
def test_fairshare_missing_job_accounts_require_unique_association(include_account):
    shares = pandas.DataFrame(
        {
            "user": ["current_user", "other_user", "other_user", "other_user"],
            "account": ["account_a", "account_a", "account_b", "account_b"],
            "fairshare": [0.5, float("nan"), 0.8, 0.1],
        }
    )
    jobs = pandas.DataFrame({"user": ["current_user", "other_user"], "state": ["PD", "PD"]})
    if include_account:
        jobs["account"] = ""
    summary = get_slurm_fairshare_rank_summary(jobs, shares, "current_user")
    assert summary["pending_total"] == 1
    assert summary["pending_rank"] == 1
    assert summary["pending_missing"] == 1


def test_uge_job_summary_uses_rows_with_nonsequential_indices(capsys):
    jobs = pandas.DataFrame(
        {
            "state": ["Rq", "Eqw", "", "h"],
            "queue_name": ["main.q", "main.q", "main.q", ""],
            "total_slots": [2, 3, 4, 5],
            "user": ["current_user"] * 4,
        },
        index=[9, 2, 8, 1],
    )
    stat_module.print_queued_job_summary(jobs, "uge", "current_user")
    assert "self:R/Q/F=4/7/3  all:R/Q/F=4/7/3" in capsys.readouterr().out


@pytest.mark.parametrize("job_count", [1, 300])
def test_multi_partition_priority_blocked_job_keeps_resource_ceiling(job_count):
    df_node = pandas.DataFrame(
        {
            "queue_name": ["epyc"],
            "node_name": ["node04"],
            "status": [""],
            "ncore_available": [67],
            "hc:mem_req": ["925G"],
        }
    )
    df_job = get_squeue_user_df(
        f"{2002 + index}\tmedium,rome,epyc\tjob\tcurrent_user\taccount_a\tPD\t0:00\t1\t1\t1Gn\t00:05:00\t(Priority)"
        for index in range(job_count)
    )
    df_prio = pandas.DataFrame(
        {
            "job_id": ["2002", "topjob"],
            "partition": ["medium,rome,epyc", "epyc"],
            "priority": [12721, 16652],
            "fairshare": [2708, 6634],
        }
    )
    out = get_slurm_launch_heuristic_df(
        df_node=df_node,
        df_job=df_job,
        df_prio=df_prio,
        current_user="current_user",
    )
    assert out.shape[0] == 1
    assert int(out.at[0, "recommended_cores"]) == 67
    assert float(out.at[0, "recommended_mem_gb"]) == 925.0
    assert float(out.at[0, "recommended_mem_gib"]) == 925.0
    assert out.at[0, "status"] == "priority_blocked"
    assert int(out.at[0, "priority_gap"]) == 3931
    assert int(out.at[0, "fairshare_gap"]) == 3926
    assert int(out.at[0, "top_node_cores"]) == 67
    assert int(out.at[0, "blocked_req_cores"]) == 1
    assert float(out.at[0, "blocked_req_mem_gib"]) == 1.0


def test_slurm_launch_groups_only_normal_nodes_in_each_visible_queue():
    nodes = pandas.DataFrame(
        {
            "queue_name": ["short", "main", "main", "dead", "login", "main"],
            "node_name": ["short01", "main01", "main02", "dead01", "login01", "bad"],
            "status": ["", "", "", "DOWN", "", "DOWN"],
            "ncore_available": [4, 8, 8, 64, 128, 128],
            "hc:mem_req": ["16G", "32G", "64G", "128G", "256G", "256G"],
        },
        index=[8, 2, 1, 4, 9, 5],
    )
    nodes.attrs = {"slurm_cpus_per_core": {"main01": 2, "main02": 1}}
    original = nodes.copy(deep=True)

    result = get_slurm_launch_heuristic_df(nodes, None)

    assert result["queue_name"].tolist() == ["dead", "main", "short"]
    assert result["top_node_name"].tolist() == ["", "main02", "short01"]
    assert result["recommended_cores"].tolist() == [0, 8, 4]
    assert result["recommended_mem_gib"].tolist() == [0.0, 64.0, 16.0]
    assert result["status"].tolist() == ["no_normal_nodes", "resource_only", "resource_only"]
    pandas.testing.assert_frame_equal(nodes, original, check_exact=True)
    assert nodes.attrs == original.attrs


def test_squeue_unsuffixed_memory_is_not_treated_as_per_node():
    df_job = get_squeue_user_df(
        ["2002\tepyc\tanalysis\tcurrent_user\taccount_a\tPD\t0:00\t1\t8\t2G\t00:05:00\t(Priority)"]
    )
    df_node = pandas.DataFrame(
        {
            "queue_name": ["epyc"],
            "node_name": ["n1"],
            "status": [""],
            "ncore_available": [16],
            "hc:mem_req": ["64G"],
        }
    )
    out = get_slurm_launch_heuristic_df(
        df_node,
        df_job,
        current_user="current_user",
    )
    assert out.at[0, "status"] == "priority_blocked_ambiguous_memory"
    assert int(out.at[0, "blocked_req_cores"]) == 8
    assert pandas.isna(out.at[0, "blocked_req_mem_gib"])


def test_get_slurm_launch_heuristic_keeps_resource_ceiling_without_zero_sized_request_for_legacy_rows():
    df_node = pandas.DataFrame(
        {
            "queue_name": ["epyc"],
            "node_name": ["node04"],
            "status": [""],
            "ncore_available": [67],
            "hc:mem_req": ["925G"],
        }
    )
    df_job = pandas.DataFrame(
        {
            "job_id": ["2002"],
            "partition": ["epyc"],
            "user": ["current_user"],
            "state": ["PD"],
            "req_cpus": [0],
            "req_mem": [""],
            "time_limit": [""],
            "pending_reason": ["Priority"],
            "resource_fields_complete": [False],
        }
    )
    out = get_slurm_launch_heuristic_df(
        df_node=df_node,
        df_job=df_job,
        current_user="current_user",
    )
    assert out.shape[0] == 1
    assert int(out.at[0, "recommended_cores"]) == 67
    assert pandas.isna(out.at[0, "blocked_req_cores"])
    assert out.at[0, "status"] == "priority_blocked_missing_fields"


def test_get_user_df_counts_uge_array_with_commas_and_ranges():
    lines = [
        "  123 0.555 test user qw 02/12/2026 12:00:00 4 1,2,4-8:2,10-12",
    ]
    df = get_user_df(lines)
    assert df.shape[0] == 1
    # Eight tasks, including stepped and unstepped ranges.
    assert int(df.at[0, "total_slots"]) == 32


def test_get_user_df_handles_no_job_lines():
    df = get_user_df(["queuename qtype", "----"])
    assert df.shape[0] == 0
    assert "total_slots" in df.columns


def test_get_user_df_parses_modern_age_running_rows_with_queue_and_blank_jclass():
    lines = [
        " 1001 0.50004 analysis_a user1 r 07/30/2026 10:08:54 mjobs.q@compute07 20",
        " 1002 0.00000 analysis_b user2 qw 07/30/2026 10:10:43 1",
    ]
    df = get_user_df(lines)
    assert df.shape[0] == 2
    assert df.at[0, "queue_name"] == "mjobs.q"
    assert int(df.at[0, "total_slots"]) == 20
    assert df.at[1, "queue_name"] == ""
    assert int(df.at[1, "total_slots"]) == 1


def test_get_uge_json_job_df_parses_running_pending_and_expanded_tasks():
    lines = [
        '{"queue_info":[{"running jobs":['
        '{"JB_job_number":1,"JAT_prio":0.5,"JB_name":"run","JB_owner":"me",'
        '"state":"r","JAT_start_time":"2026-07-30T10:00:00","queue_name":"mjobs.q@n1","slots":4},'
        '{"JB_job_number":1,"JAT_prio":0.5,"JB_name":"run","JB_owner":"me",'
        '"state":"r","JAT_start_time":"2026-07-30T10:00:00","queue_name":"mjobs.q@n2","slots":4}'
        ']}],"job_info":[{"pending jobs":['
        '{"JB_job_number":2,"JAT_prio":0,"JB_name":"wait","JB_owner":"other",'
        '"state":"hqw","JB_submission_time":"2026-07-30T10:01:00","queue_name":"","slots":2}'
        "]}]}"
    ]
    df = get_uge_json_job_df(lines)
    assert df.shape[0] == 3
    assert int(df.loc[df["state"] == "r", "total_slots"].sum()) == 8
    assert int(df.loc[df["state"] == "hqw", "total_slots"].sum()) == 2
    assert df.loc[df["state"] == "r", "queue_name"].unique().tolist() == ["mjobs.q"]
    assert not df.loc[df["state"] == "r", "task_count_estimated"].any()
    assert df.loc[df["state"] == "hqw", "task_count_estimated"].all()


def test_get_qfree_df_parses_slot_and_memory_summaries():
    lines = [
        "SUMMARY OF RUNNING JOBS",
        "                    me       grp  QUOTA      ALL",
        "        QNAME       JOBS      JOBS  LIMIT     JOBS AVAIL STDBY   TOTAL",
        "------------- -------------------- ------ ----------------------------",
        "      mjobs.q          3        10   1024     3828   120   192    5376",
        "       lmem.q          0         1      0      381   195     0     576",
        "THE NUMBER OF RUNNING JOBS BY USER IN THE GROUP (grp)",
        "        QNAME         me     peer",
        "      mjobs.q          3        7",
        "====================== QUOTA BY MEM_REQ =====================",
        "SUMMARY OF RUNNING JOBS ( MEM_REQ )",
        "                    me       grp  QUOTA      ALL",
        "        QNAME    MEM_REQ   MEM_REQ  LIMIT  MEM_REQ AVAIL STDBY   TOTAL",
        "------------- -------------------- ------ ----------------------------",
        "      mjobs.q          6        20      -    33221   120   192   34330",
        "       lmem.q          0         4      -    30001   195     0   46080",
        "THE NUMBER OF MEM_REQ BY USER IN THE GROUP (grp)",
    ]
    df = get_qfree_df(lines)
    assert df["queue_name"].tolist() == ["mjobs.q", "lmem.q"]
    mjobs = df.loc[df["queue_name"] == "mjobs.q"].iloc[0]
    assert int(mjobs["self_slots"]) == 3
    assert int(mjobs["quota_slots"]) == 1024
    assert int(mjobs["available_slots_2g"]) == 120
    assert int(mjobs["standby_slots"]) == 192
    assert int(mjobs["all_mem_req_gb"]) == 33221
    assert pandas.isna(mjobs["quota_mem_gb"])
    assert df.attrs["group_name"] == "grp"
    assert df.attrs["group_users"] == ["me", "peer"]


def test_get_qstat_df_returns_empty_table_for_unparseable_input():
    df = get_qstat_df(["garbage line", "### comment", r"\thc:mem_req=4G"])
    assert df.shape[0] == 0
    assert "ncore_available" in df.columns
    assert "hc:mem_req" in df.columns
    assert "hl:mem_total" in df.columns


def test_get_qstat_df_clips_negative_available_and_preserves_unknown_memory():
    lines = [
        "epyc.q@node01 BP 2/4/5 0.10 lx-amd64",
        "\thl:mem_total=8.000G",
    ]
    df = get_qstat_df(lines)
    assert df.shape[0] == 1
    assert int(df.at[0, "ncore_available"]) == 0
    assert pandas.isna(df.at[0, "hc:mem_req"])
    assert bool(df.at[0, "hc:mem_req_known"]) is False
    assert df.at[0, "hl:mem_total"] == "8.000G"


def test_get_qstat_df_parses_final_node_from_iterator_and_ignores_noise():
    lines = iter(
        [
            "this is malformed",
            "epyc.q@node01 BP 0/1/2 0.10 lx-amd64",
            r"	hc:mem_req=4.000G",
            "\thl:mem_total=8.000G",
            "\thl:unused_large_resource=123456",
        ]
    )
    df = get_qstat_df(lines)
    assert df["node_name"].tolist() == ["node01"]
    assert int(df.at[0, "ncore_available"]) == 1
    assert df.at[0, "hc:mem_req"] == "4.000G"
    assert "hl:unused_large_resource" not in df.columns


@pytest.mark.parametrize(
    "resource_line",
    [
        "\thc:mem_req =99G",
        "\t hc:mem_req=99G",
        "\t\thc:mem_req=99G",
        "\thc:mem_req_extra=99G",
        "\thc:mem_req",
        "\thl:mem_total =99G",
        "\t hl:mem_total=99G",
        "\t\thl:mem_total=99G",
        "\thl:mem_total_extra=99G",
        "\thl:mem_total",
    ],
)
def test_get_qstat_df_requires_exact_memory_resource_keys(resource_line):
    df = get_qstat_df(
        iter(
            [
                "epyc.q@node01 BP 0/1/2 0.10 lx-amd64",
                "\thc:mem_req=4G",
                "\thl:mem_total=8G",
                resource_line,
            ]
        )
    )
    assert df.at[0, "hc:mem_req"] == "4G"
    assert df.at[0, "hl:mem_total"] == "8G"


def test_get_qstat_df_preserves_last_memory_value_and_embedded_equals():
    df = get_qstat_df(
        [
            "epyc.q@node01 BP 0/1/2 0.10 lx-amd64",
            "\thc:mem_req=4G",
            "\thc:mem_req= unknown=value \r\n",
            "\thl:mem_total=8G",
            "\thl:mem_total= \r\n",
        ]
    )
    assert df.at[0, "hc:mem_req"] == "unknown=value"
    assert bool(df.at[0, "hc:mem_req_known"]) is True
    assert pandas.isna(df.at[0, "hl:mem_total"])
    assert bool(df.at[0, "hl:mem_total_known"]) is False


def test_adjust_ram_unit_converts_memory_to_binary_gib_consistently():
    df = pandas.DataFrame(
        {
            "hc:mem_req": ["500M", "1.5G", "2T"],
            "hl:mem_total": ["1000M", "4G", "1T"],
        }
    )
    out = adjust_ram_unit(df)
    assert out.at[0, "hc:mem_req"] == 500 / 1024
    assert out.at[0, "hc:mem_req_unit"] == "GiB"
    assert out.at[1, "hc:mem_req"] == 1.5
    assert out.at[2, "hc:mem_req"] == 2048.0
    assert out.at[2, "hl:mem_total"] == 1024.0


def test_memory_parser_supports_pebibyte_suffix():
    assert memory_text_to_gib("1P") == 1024.0 * 1024.0


def test_adjust_ram_unit_handles_lowercase_and_invalid_values():
    df = pandas.DataFrame(
        {
            "hc:mem_req": ["500m", "bad", ""],
            "hl:mem_total": ["1t", "2g", None],
        }
    )
    out = adjust_ram_unit(df)
    assert out.at[0, "hc:mem_req"] == 500 / 1024
    assert out.at[0, "hc:mem_req_unit"] == "GiB"
    assert pandas.isna(out.at[1, "hc:mem_req"])
    assert out.at[1, "hc:mem_req_unit"] == ""
    assert out.at[0, "hl:mem_total"] == 1024.0
    assert out.at[1, "hl:mem_total"] == 2.0
    assert pandas.isna(out.at[2, "hl:mem_total"])
    assert out.at[2, "hl:mem_total_unit"] == ""


def test_grid_engine_memory_parser_distinguishes_decimal_and_binary_suffixes():
    assert grid_engine_memory_text_to_gib("1g") == pytest.approx(1000**3 / 1024**3)
    assert grid_engine_memory_text_to_gib("1G") == 1.0
    assert grid_engine_memory_text_to_gib(str(1024**3)) == 1.0


@pytest.mark.parametrize("value", ["12:xx:00", "1:99:00", "1:00:99"])
def test_slurm_time_parser_rejects_malformed_values(value):
    assert pandas.isna(stat_module._slurm_time_to_minutes(value))
    assert stat_module._format_slurm_compact_time_limit(value) == "?"


def test_slurm_time_parser_accepts_case_insensitive_unlimited():
    assert stat_module._slurm_time_to_minutes("unlimited") == float("inf")
    assert stat_module._format_slurm_compact_time_limit("unlimited") == "inf"


def test_slurm_per_cpu_memory_and_display_floor_use_binary_units():
    assert slurm_request_memory_gib("2Gc", req_cpus=6, num_nodes=2) == 6.0
    assert slurm_request_memory_gib("2Gn", req_cpus=6, num_nodes=2) == 2.0
    assert pandas.isna(slurm_request_memory_gib("2G", req_cpus=6, num_nodes=2))
    assert pandas.isna(slurm_request_memory_gib("1Gc", req_cpus="bad", num_nodes=1))
    assert memory_text_to_gib("1535M") == 1535 / 1024
    assert floor_gib(memory_text_to_gib("1535M")) == 1
    assert floor_gib(float("inf")) is None


def test_print_queued_job_summary_slurm_accepts_long_state_names(capsys):
    df_user = pandas.DataFrame(
        {
            "user": ["current_user", "other", "current_user"],
            "state": ["RUNNING", "PENDING", "FAILED"],
            "total_slots": [2, 3, 4],
            "task_count_estimated": [False, False, False],
        }
    )
    print_queued_job_summary(df_user, scheduler="slurm", current_user="current_user")
    out = capsys.readouterr().out
    assert "jobs  self:R/Q/X/O=2/0/4/0  all:R/Q/X/O=2/3/4/0" in out


@pytest.mark.parametrize("repetitions", [1, 64])
def test_print_queued_job_summary_slurm_never_drops_other_or_unknown_states(capsys, repetitions):
    df_user = pandas.DataFrame(
        {
            "user": ["me"] * 6,
            "state": ["S", "RS", "SI", "SO", "CD", "FUTURE_STATE"],
            "total_slots": [1, 1, 1, 1, 1, 1],
            "task_count_estimated": [False] * 6,
        }
    )
    df_user = pandas.concat([df_user] * repetitions, ignore_index=True)
    print_queued_job_summary(df_user, scheduler="slurm", current_user="me")
    out = capsys.readouterr().out
    assert f"self:R/Q/X/O={repetitions}/0/0/{5 * repetitions}" in out
    assert "unknown SLURM job state(s): FUTURE_STATE" in out


def test_print_queued_job_summary_uge_matches_slurm_style(capsys):
    df_user = pandas.DataFrame(
        {
            "user": ["me", "other", "me", "other"],
            "state": ["r", "hqw", "Eqw", "s"],
            "queue_name": ["mjobs.q", "", "", "web.q"],
            "total_slots": [4, 3, 2, 1],
        }
    )
    print_queued_job_summary(df_user, scheduler="uge", current_user="me")
    out = capsys.readouterr().out
    assert "jobs  self:R/Q/F=4/0/2  all:R/Q/F=5/3/2" in out


def test_print_queued_job_summary_uge_treats_rq_and_hrq_as_pending(capsys):
    df_user = pandas.DataFrame(
        {
            "user": ["me", "me", "me", "me"],
            "state": ["Rq", "hRq", "r", "dr"],
            "queue_name": ["", "", "mjobs.q", "mjobs.q"],
            "total_slots": [5, 3, 2, 1],
        }
    )
    print_queued_job_summary(df_user, scheduler="uge", current_user="me")
    out = capsys.readouterr().out
    assert "jobs  self:R/Q/F=2/8/1  all:R/Q/F=2/8/1" in out


def test_print_queued_job_summary_uge_marks_partial_job_source(capsys):
    df_user = pandas.DataFrame(
        {
            "user": ["me"],
            "state": ["r"],
            "queue_name": ["mjobs.q"],
            "total_slots": [4],
        }
    )
    print_queued_job_summary(
        df_user,
        scheduler="uge",
        current_user="me",
        all_users=False,
    )
    out = capsys.readouterr().out
    assert "jobs  observed:R/Q/F=4/0/0  (all-user status unavailable)" in out


def test_current_user_name_ignores_spoofed_login_environment(monkeypatch):
    monkeypatch.setenv("LOGNAME", "reservation_owner")
    monkeypatch.setenv("USER", "reservation_owner")
    assert stat_module.get_current_user_name() != "reservation_owner"


def test_print_slurm_compact_summary_uses_single_row_per_partition(capsys):
    df = pandas.DataFrame(
        {
            "queue_name": ["epyc", "epyc", "rome"],
            "node_name": ["node04", "node17", "node41"],
            "status": ["", "", ""],
            "ncore_available": [14, 0, 103],
            "ncore_used": [178, 81, 25],
            "ncore_total": [192, 81, 128],
            "ncore_resv": [0, 0, 0],
            "hc:mem_req": [5.0, 352.0, 12.0],
            "hl:mem_total": [1548.0, 376.0, 516.0],
        }
    )
    df_launch = pandas.DataFrame(
        {
            "queue_name": ["epyc", "rome"],
            "recommended_cores": [14, 103],
            "recommended_mem_gib": [5.0, 12.0],
            "top_node_name": ["node04", "node41"],
            "top_node_cores": [14, 103],
            "top_node_mem_gib": [5.0, 12.0],
            "priority_gap": [18097, 1701],
            "fairshare_gap": [17960, 1037],
            "blocked_req_cores": [1, 1],
            "blocked_req_mem_gib": [1.0, 1.0],
            "blocked_time_limit": ["5:00", "5:00"],
            "status": ["priority_blocked", "priority_blocked"],
        }
    )
    args = SimpleNamespace(exclude_abnormal_node=True)
    print_slurm_compact_summary(df, df_launch, args)
    out = capsys.readouterr().out
    assert "part" in out
    assert "nodes" in out
    assert "cpu(a/u/t)" in out
    assert "epyc" in out
    assert "node04 14c/5GiB" in out
    assert "node17 0c/352GiB" in out
    assert "<=14c/5GiB PRIO min=1c/1GiB/5m gap=18097 fs=17960" in out
    assert "<=103c/12GiB PRIO min=1c/1GiB/5m gap=1701 fs=1037" in out
    assert (
        "legend: nodes=working/abnormal/total, cpu=available/used/total, ram=available/total" in out
    )


def test_all_tiers_keeps_requested_rows_when_primary_metric_is_unknown():
    df = pandas.DataFrame(
        {
            "node_name": ["n1", "n2"],
            "ncore_available": [8, 4],
            "hc:mem_req": [float("nan"), float("nan")],
        }
    )
    text = stat_module._format_compact_top_nodes(
        df,
        "hc:mem_req",
        "ncore_available",
        SimpleNamespace(ntop=1, all_tiers=True),
    )
    assert text.startswith("n1 8c/?GiB")


@pytest.mark.parametrize(
    ("ntop", "all_tiers", "expected"),
    [
        (1, False, "node10 8c/64GiB"),
        (2, False, "node10 8c/64GiB, node2 8c/64GiB"),
        (1, True, "node10 8c/64GiB, node2 8c/64GiB, node1 4c/64GiB"),
    ],
)
def test_compact_top_nodes_preserves_large_frame_ties_and_name_order(ntop, all_tiers, expected):
    df = pandas.DataFrame(
        {
            "node_name": ["node2", "node10", "node1"] + ["filler"] * 1100,
            "ncore_available": [8, 8, 4] + [0] * 1100,
            "hc:mem_req": [64.0, 64.0, 64.0] + [0.0] * 1100,
        }
    )
    df.index = [0] * len(df)
    original = df.copy(deep=True)

    assert (
        stat_module._format_compact_top_nodes(
            df,
            "hc:mem_req",
            "ncore_available",
            SimpleNamespace(ntop=ntop, all_tiers=all_tiers),
        )
        == expected
    )
    pandas.testing.assert_frame_equal(df, original)


@pytest.mark.parametrize("valid_memory", [False, True])
def test_compact_top_nodes_large_frame_unknown_boundary(valid_memory):
    df = pandas.DataFrame(
        {
            "node_name": ["node2", "node10", "node1"] + ["filler"] * 1100,
            "ncore_available": [8, 8, 4] + [0] * 1100,
            "hc:mem_req": [float("nan")] * 1103,
        }
    )
    if valid_memory:
        df.loc[2, "hc:mem_req"] = 64
    expected = "node1 4c/64GiB, node10 8c/?GiB" if valid_memory else "node10 8c/?GiB, node2 8c/?GiB"
    assert (
        stat_module._format_compact_top_nodes(
            df,
            "hc:mem_req",
            "ncore_available",
            SimpleNamespace(ntop=2, all_tiers=True),
        )
        == expected
    )


def test_compact_top_nodes_lists_all_tied_nodes():
    frame = pandas.DataFrame(
        {
            "node_name": [f"node{index:02}" for index in reversed(range(12))],
            "ncore_available": [8] * 12,
            "hc:mem_req": [32.5] * 12,
        }
    )
    text = stat_module._format_compact_top_nodes(
        frame,
        "ncore_available",
        "hc:mem_req",
        SimpleNamespace(ntop=1, all_tiers=True),
    )
    assert text == ", ".join(f"node{index:02} 8c/32GiB" for index in range(12))


@pytest.mark.parametrize("filename", ["nodes.tsv", "nodes.tsv.gz"])
def test_atomic_write_tsv_preserves_existing_permissions(tmp_path, filename):
    target = tmp_path / filename
    target.write_text("old\n", encoding="utf-8")
    target.chmod(0o640)
    frame = pandas.DataFrame({"node": ["n1", "計算機"], "note": [None, "a\tb"]})

    stat_module._atomic_write_tsv(frame, target, "node TSV")

    assert target.stat().st_mode & 0o777 == 0o640
    data = target.read_bytes()
    if filename.endswith(".gz"):
        data = gzip.decompress(data)
    assert data == 'node\tnote\nn1\t\n計算機\t"a\tb"\n'.encode()


def test_atomic_write_gzip_compression_error_leaves_no_files(tmp_path, monkeypatch):
    def fail_write(self, data):
        raise zlib.error("compression failed")

    monkeypatch.setattr(gzip.GzipFile, "write", fail_write)
    frame = pandas.DataFrame({"node": ["n1"]})
    with pytest.raises(KFBatchCommandError, match="Failed to write node TSV: .*compression failed"):
        stat_module._atomic_write_tsv(frame, tmp_path / "nodes.gz", "node TSV")

    assert not list(tmp_path.iterdir())


def test_atomic_write_gzip_replace_failure_keeps_only_original(tmp_path, monkeypatch):
    target = tmp_path / "jobs.tsv.gz"
    original = gzip.compress(b"job_id\n1\n")
    target.write_bytes(original)

    def fail_replace(source, destination):
        assert destination == target.resolve()
        assert source.parent == destination.parent
        assert gzip.decompress(source.read_bytes()) == b"job_id\n2\n"
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(KFBatchCommandError, match="Failed to write job TSV: .*replace failed"):
        stat_module._atomic_write_tsv(pandas.DataFrame({"job_id": [2]}), target, "job TSV")

    assert target.read_bytes() == original
    assert list(tmp_path.iterdir()) == [target]


def test_print_uge_compact_summary_uses_qfree_queue_filter_and_quota(capsys):
    df = pandas.DataFrame(
        {
            "queue_name": ["mjobs.q", "mjobs.q", "private.q"],
            "node_name": ["n1", "n2", "n3"],
            "status": ["", "d", ""],
            "ncore_available": [12, 0, 8],
            "ncore_used": [4, 0, 0],
            "ncore_total": [16, 16, 8],
            "ncore_resv": [0, 0, 0],
            "hc:mem_req": [32.0, 0.0, 16.0],
            "hl:mem_total": [64.0, 64.0, 32.0],
        }
    )
    df_qfree = pandas.DataFrame(
        {
            "queue_name": ["mjobs.q"],
            "self_slots": [2],
            "group_slots": [10],
            "quota_slots": [1024],
            "available_slots_2g": [12],
            "standby_slots": [16],
            "all_mem_req_gb": [40],
            "total_mem_gb": [100],
        }
    )
    args = SimpleNamespace(exclude_abnormal_node=True)
    print_uge_compact_summary(df, df_qfree, args)
    out = capsys.readouterr().out
    assert "queue" in out
    assert "mjobs.q" in out
    assert "private.q" in out
    assert "1/1/2" in out
    assert "12/4/32" in out
    assert "60/100" in out
    assert "2/10/1024" in out
    assert "12(+16s)" in out
    assert "launch2G=immediate 2G slots (+standby)" in out


def test_get_df_qstat_requires_niter_at_least_one():
    args = SimpleNamespace(stat_command="qstat -F", niter=0)
    with pytest.raises(KFBatchUsageError):
        get_df(args)


def test_get_df_qstat_merges_memory_numerically(monkeypatch):
    first_lines = [
        "epyc.q@node01 BP 0/0/2 0.10 lx-amd64",
        "\thc:mem_req=1200M",
        "\thl:mem_total=2000M",
    ]
    second_lines = [
        "epyc.q@node01 BP 0/0/2 0.10 lx-amd64",
        "\thc:mem_req=1G",
        "\thl:mem_total=2000M",
    ]
    line_sets = [first_lines, second_lines]
    call_index = {"i": 0}

    def fake_get_command_stdout_lines(**kwargs):
        i = call_index["i"]
        call_index["i"] += 1
        return line_sets[i]

    monkeypatch.setattr(stat_module, "get_command_stdout_lines", fake_get_command_stdout_lines)
    args = SimpleNamespace(stat_command="qstat -F", niter=2, example_file="")
    scheduler, df, _ = get_df(args)
    assert scheduler == "uge"
    assert df.shape[0] == 1
    assert grid_engine_memory_text_to_gib(df.at[0, "hc:mem_req"]) == 1.0


def test_merge_qstat_snapshot_marks_disappearing_nodes_unavailable():
    first = get_qstat_df(
        [
            "mjobs.q@node01 BP 0/0/2 0.10 lx-amd64",
            "\thc:mem_req=2G",
            "\thl:mem_total=8G",
            "mjobs.q@node02 BP 0/0/2 0.10 lx-amd64",
            "\thc:mem_req=2G",
            "\thl:mem_total=8G",
        ]
    )
    second = get_qstat_df(
        [
            "mjobs.q@node01 BP 0/1/2 0.10 lx-amd64",
            "\thc:mem_req=1G",
            "\thl:mem_total=8G",
        ]
    )
    merged = stat_module._merge_qstat_iteration_min_availability(first, second)
    node02 = merged.loc[merged["node_name"] == "node02"].iloc[0]
    assert int(node02["ncore_available"]) == 0
    assert pandas.isna(node02["hc:mem_req"])
    assert "missing_in_snapshot" in node02["status"]


def test_merge_qstat_snapshots_preserves_any_abnormal_status_and_unknown_memory():
    first = get_qstat_df(
        [
            "mjobs.q@node01 BP 0/0/2 0.10 lx-amd64 d",
            "\thc:mem_req=2G",
            "\thl:mem_total=8G",
        ]
    )
    second = get_qstat_df(
        [
            "mjobs.q@node01 BP 0/0/2 0.10 lx-amd64",
            "\thl:mem_total=8G",
        ]
    )
    merged = stat_module._merge_qstat_iteration_min_availability(first, second)
    assert "d" in merged.at[0, "status"]
    assert pandas.isna(merged.at[0, "hc:mem_req"])
    assert bool(merged.at[0, "hc:mem_req_known"]) is False


def test_merge_qstat_statuses_follow_node_keys_and_preserve_first_seen_flags():
    first = get_qstat_df(
        [
            "main.q@node01 BP 0/0/8 0 linux",
            "main.q@node02 BP 0/0/8 0 linux",
            "main.q@node03 BP 0/0/8 0 linux",
        ]
    )
    first["status"] = ["a|d|a", "", "E"]
    second = first.iloc[::-1].copy()
    second["status"] = ["d| E |d", "a|a", "d| E |"]
    merged = stat_module._merge_qstat_iteration_min_availability(first, second)
    assert merged["node_name"].tolist() == ["node01", "node02", "node03"]
    assert merged["status"].tolist() == ["a|d|E", "a", "E|d"]
    assert merged["ncore_available"].tolist() == [8, 8, 8]
    assert not merged["hc:mem_req_known"].any()


def test_get_df_qstat_handles_empty_later_iteration(monkeypatch):
    first_lines = [
        "epyc.q@node01 BP 0/0/2 0.10 lx-amd64",
        "\thc:mem_req=2G",
        "\thl:mem_total=8G",
    ]
    second_lines = ["garbage line"]
    line_sets = [first_lines, second_lines]
    call_index = {"i": 0}

    def fake_get_command_stdout_lines(**kwargs):
        i = call_index["i"]
        call_index["i"] += 1
        return line_sets[i]

    monkeypatch.setattr(stat_module, "get_command_stdout_lines", fake_get_command_stdout_lines)
    args = SimpleNamespace(stat_command="qstat -F", niter=2, example_file="")
    with pytest.raises(KFBatchCommandError, match="snapshot 2"):
        get_df(args)


@pytest.mark.parametrize("memory", ["64G", "unknown"])
def test_slurm_launch_large_cpu_ties_keep_lexical_names_and_unknown_memory(memory):
    nodes = pandas.DataFrame(
        {
            "queue_name": ["main"] * 300,
            "node_name": ["node2", "node10"] + ["znode"] * 298,
            "status": [""] * 300,
            "ncore_available": [8] * 300,
            "hc:mem_req": [memory] * 300,
        },
        index=[2] * 300,
    )
    nodes.attrs = {"slurm_cpus_per_core": {"node10": 2}}
    original = nodes.copy(deep=True)

    out = get_slurm_launch_heuristic_df(nodes, None)

    assert out.at[0, "top_node_name"] == "node10"
    assert out.at[0, "recommended_cores"] == 8
    if memory == "unknown":
        assert pandas.isna(out.at[0, "recommended_mem_gib"])
    else:
        assert out.at[0, "recommended_mem_gib"] == 64.0
    pandas.testing.assert_frame_equal(nodes, original, check_exact=True)
    assert nodes.attrs == original.attrs


def test_slurm_launch_large_queue_orders_cpu_then_known_memory_then_name():
    nodes = pandas.DataFrame(
        {
            "queue_name": ["main"] * 300,
            "node_name": ["node2", "node10", "node01", "unavailable"] + ["lower"] * 296,
            "status": ["", "", "", "RESERVED"] + [""] * 296,
            "ncore_available": [8, 8, 8, 128] + [7] * 296,
            "hc:mem_req": ["32G", "32G", "unknown", "128G"] + ["1T"] * 296,
        }
    )

    out = get_slurm_launch_heuristic_df(nodes, None)

    assert out.at[0, "top_node_name"] == "node10"
    assert out.at[0, "recommended_cores"] == 8
    assert out.at[0, "recommended_mem_gib"] == 32.0


@pytest.mark.parametrize(
    ("value", "minutes"),
    [
        ("90:01", 90 + 1 / 60),
        ("1-02", 1560),
        ("1-02:30", 1590),
        ("1-02:30:01", 1590 + 1 / 60),
    ],
)
def test_slurm_time_forms(value, minutes):
    assert stat_module._slurm_time_to_minutes(value) == minutes


def test_hostlist_across_decimal_boundary_uses_first_host_width():
    assert stat_module._expand_slurm_hostlist("node[9-11],node[009-010]") == [
        "node9",
        "node10",
        "node11",
        "node009",
        "node010",
    ]


def test_memory_flags_follow_numeric_conversion():
    rows = get_qstat_df(["q@node01 B 0/0/1 0 arch", "\thc:mem_req=bad", "\thl:mem_total=16G"])
    result = adjust_ram_unit(rows, scheduler="uge").iloc[0]
    assert pandas.isna(result["hc:mem_req"]) and not result["hc:mem_req_known"]
    assert result["hc:mem_req_unit"] == ""
    assert result["hl:mem_total_known"] and result["hl:mem_total_unit"] == "GiB"


def test_ambiguous_fairshare_does_not_count_same_ranked_association_twice():
    shares = pandas.DataFrame(
        {
            "user": ["current_user", "current_user"],
            "account": ["a", "b"],
            "fairshare": [0.8, 0.2],
        }
    )
    jobs = pandas.DataFrame(
        {"user": ["current_user"] * 2, "account": ["", "a"], "state": ["PD"] * 2}
    )
    result = get_slurm_fairshare_rank_summary(jobs, shares, "current_user")
    assert (result["pending_rank"], result["pending_total"], result["pending_missing"]) == (1, 1, 1)


def test_legacy_squeue_with_multiword_pending_reason():
    result = get_squeue_user_df(
        ["1 short job user_a PD 0:00 1 (ReqNodeNotAvail, Reserved for maintenance)"]
    )
    assert result["pending_reason"].tolist() == ["ReqNodeNotAvail, Reserved for maintenance"]
    assert not result.at[0, "resource_fields_complete"]


@pytest.mark.parametrize("job_name", ["jobs.tsv", "jobs.tsv.gz"])
def test_existing_hardlinked_output_paths_are_rejected(tmp_path, job_name):
    nodes = tmp_path / "nodes.tsv"
    nodes.write_text("existing")
    jobs = tmp_path / job_name
    jobs.hardlink_to(nodes)
    with pytest.raises(stat_module.KFBatchUsageError, match="different files"):
        stat_module._resolve_output_paths(SimpleNamespace(out_jobs=jobs, out_nodes=nodes))
    assert jobs.read_text() == "existing"

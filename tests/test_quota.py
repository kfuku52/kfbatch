from argparse import Namespace

import pytest

from kfbatch.errors import KFBatchCommandError
from kfbatch.quota import parse_quota_lines, quota_main


def _args(**overrides):
    values = {
        "scope": "overview",
        "provider": "auto",
        "filesystem": "all",
        "current_user": "user_a",
        "group_id": "",
        "quota_command": "",
        "quota_example_file": "tests/fixtures/quota/normalized.txt",
        "command_timeout": 60.0,
    }
    values.update(overrides)
    return Namespace(**values)


def test_parse_standard_lustre_user_and_group_quota():
    records = parse_quota_lines(
        [
            "Disk quotas for usr user_a (uid 1001):",
            "Filesystem kbytes quota limit grace files quota limit grace",
            "home_user_a 1048576 2097152 3145728 - 120 200 300 -",
            "Disk quotas for grp group_a (gid 2001):",
            "Filesystem kbytes quota limit grace files quota limit grace",
            "home_group_a 4194304 8388608 16777216 3days 400 800 1600 -",
        ],
        "lustre",
    )
    assert [(record.scope, record.owner) for record in records] == [
        ("self", "user_a"),
        ("group", "group_a"),
    ]
    assert records[0].bytes_used == 1024**3
    assert records[1].bytes_hard == 16 * 1024**3
    assert records[1].files_hard == 1600


def test_quota_main_filters_group_owner(capsys):
    quota_main(_args(scope="group", group_id="group_a"))
    out = capsys.readouterr().out
    assert "group_a" in out
    assert "user_a" not in out


def test_quota_main_rejects_empty_filter_result():
    with pytest.raises(KFBatchCommandError, match="No quota records matched"):
        quota_main(_args(scope="group", group_id="missing_group"))


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize(
    "space_grace,file_grace", [("1234567890", ""), ("", "1234567890"), ("0", ""), ("", "0")]
)
def test_numeric_grace_preserves_aligned_inode_columns(wrapped, space_grace, file_grace):
    def row(fields):
        return " ".join(f"{field:>14}" for field in fields)

    lines = [
        "Disk quotas for user user_a (uid 1001):",
        row(
            ["Filesystem", "blocks", "quota", "limit", "grace", "files", "quota", "limit", "grace"]
        ),
    ]
    if wrapped:
        lines.append("/home")
    lines.append(
        row(
            [
                "" if wrapped else "/home",
                "100",
                "200",
                "300",
                space_grace,
                "10",
                "20",
                "30",
                file_grace,
            ]
        )
    )
    record = parse_quota_lines(lines, "posix")[0]
    assert record.filesystem == "/home"
    assert (record.files_used, record.files_soft, record.files_hard) == (10, 20, 30)
    expected = space_grace or f"space=-,files={file_grace}"
    assert record.grace == ("" if "0" in (space_grace, file_grace) else expected)


@pytest.mark.parametrize(
    "row", ["/home 100 200 300 1234567890 10 20 30", "/home 100 200 300 10 20 30 1234567890"]
)
def test_ambiguous_numeric_grace_fails_instead_of_shifting_counts(row):
    with pytest.raises(KFBatchCommandError, match="Ambiguous numeric quota grace"):
        parse_quota_lines(
            [
                "Disk quotas for user user_a (uid 1001):",
                "Filesystem blocks quota limit grace files quota limit grace",
                "/home 100 200 300 - 10 20 30 -",
                row,
            ],
            "posix",
        )


def test_wrapper_byte_units_and_zero_limits_from_an_iterator():
    records = parse_quota_lines(
        iter(
            [
                "scope owner filesystem bytes_used bytes_soft bytes_hard files_soft files_hard",
                "self user_a home 512B 0.0GiB 1 0k 2k",
                "self user_a scratch 0B 0 64KiB 0.0 0",
            ]
        ),
        "custom",
    )
    home, scratch = records
    assert (home.bytes_used, home.bytes_soft, home.bytes_hard) == (512, None, 1024)
    assert (home.files_soft, home.files_hard) == (None, 2000)
    assert (scratch.bytes_used, scratch.bytes_soft, scratch.bytes_hard) == (0, None, 65536)
    assert (scratch.files_soft, scratch.files_hard) == (None, None)


def test_explicit_count_suffix_overrides_header_scale():
    (row,) = parse_quota_lines(
        [
            "Disk quotas for user user_a:",
            "Filesystem Gbytes quota limit grace kfiles quota limit grace",
            "home 1 2 3 - 1.5M 2000 3M -",
        ],
        "lfsq",
    )
    assert (row.files_used, row.files_soft, row.files_hard) == (1500000, 2000000, 3000000)


def test_unknown_identity_does_not_label_other_owners_as_self(monkeypatch, capsys):
    monkeypatch.setattr("kfbatch.quota._effective_user", lambda _explicit: "")
    with pytest.raises(KFBatchCommandError, match="--current-user"):
        quota_main(_args(scope="self"))
    quota_main(_args())
    text = capsys.readouterr().out
    assert "group_a" in text and "user_a" not in text


def test_auto_provider_continues_after_ambiguous_grace(monkeypatch):
    from kfbatch.command import CommandResult
    from kfbatch.quota import _collect_records

    malformed = [
        "Disk quotas for user user_a:",
        "Filesystem blocks quota limit grace files quota limit grace",
        "home 1 2 3 4 5 6 7",
    ]
    valid = ["scope owner filesystem bytes_used", "self user_a home 512B"]
    results = iter([CommandResult(0, malformed, ""), CommandResult(0, valid, "")])
    monkeypatch.setattr("kfbatch.quota.shutil.which", lambda cmd: cmd)
    monkeypatch.setattr("kfbatch.quota.get_command_result", lambda **kwargs: next(results))
    (row,) = _collect_records(_args(quota_example_file=""))
    assert row.provider == "posix" and row.bytes_used == 512


@pytest.mark.parametrize(
    "rows",
    [
        [
            "scope owner filesystem bytes_used",
            "# comment",
            "group group_a fs 1GiB",
            "group group_a fs invalid",
            "too short",
        ],
        [
            "Disk quotas for grp group_a:",
            "Filesystem blocks quota limit grace files quota limit grace",
            "----------------",
            "/missing/values",
            "fs 1G 0 0 - 2 0 0 -",
            "fs invalid 0 0 - 2 0 0 -",
        ],
    ],
)
def test_partial_quota_reports_valid_rows_and_skipped_count(tmp_path, capsys, rows):
    fixture = tmp_path / "quota.txt"
    fixture.write_text("\n".join(rows))
    quota_main(_args(quota_example_file=str(fixture)))
    output = capsys.readouterr()
    assert "group_a" in output.out and "1.0GiB" in output.out
    assert "skipped" not in output.out
    assert "skipped 2 invalid quota data row" in output.err

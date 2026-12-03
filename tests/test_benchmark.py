from pathlib import Path
from transcribe_benchmark import format_duration, parse_args, safe_stem


def test_format_duration() -> None:
    assert format_duration(3807) == "01:03:27"
    assert format_duration(0) == "00:00:00"


def test_safe_stem() -> None:
    assert safe_stem("Reunião comercial 01") == "Reuni-o-comercial-01"


def test_cli_defaults() -> None:
    args = parse_args(["meeting.m4a"])
    assert args.audio == Path("meeting.m4a")
    assert args.model == "small"
    assert args.language == "pt"

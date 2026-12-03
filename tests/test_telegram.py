import os
import time
from app.telegram.bot import find_local_download, safe_title

def test_safe_title() -> None:
    assert safe_title("Reuniao_cliente-20-08.m4a") == "Reuniao cliente 20 08"

def test_safe_title_fallback() -> None:
    assert safe_title(".ogg") == "Reunião"


def test_find_local_download_selects_newest_matching_file(tmp_path) -> None:
    old = tmp_path / "old.m4a"
    newest = tmp_path / "nested" / "new.m4a"
    old.write_bytes(b"audio")
    newest.parent.mkdir()
    newest.write_bytes(b"audio")
    os.utime(old, (time.time() - 10, time.time() - 10))
    newest.touch()
    assert find_local_download(tmp_path, ".m4a", 5) == newest
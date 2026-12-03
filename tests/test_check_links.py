import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_links import broken_links  # noqa: E402


def test_finds_broken_relative_link(tmp_path):
    (tmp_path / "A.md").write_text("[ok](B.md) [bad](missing.md) [web](https://x.org) [anchor](#top) [sec](B.md#part)")
    (tmp_path / "B.md").write_text("# B")
    assert broken_links(tmp_path) == ["A.md: missing.md"]

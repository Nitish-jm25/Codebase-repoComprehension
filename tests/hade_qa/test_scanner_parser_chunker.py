from pathlib import Path

import pytest

from hade_qa.config import HadeQAConfig
from hade_qa.parsing.scanner import scan_repository
from hade_qa.parsing.parser import parse_file
from hade_qa.chunking.chunker import chunk_file


def test_scan_parse_and_chunk_python(tmp_path: Path):
    (tmp_path / "src").mkdir()
    source = tmp_path / "src" / "auth.py"
    source.write_text("def login(user):\n    return authenticate(user)\n", encoding="utf-8")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "ignored.js").write_text("ignored", encoding="utf-8")

    files, stats = scan_repository(tmp_path, HadeQAConfig())
    assert source in files
    assert not any("node_modules" in str(path) for path in files)

    parsed = parse_file(source, tmp_path)
    chunks = chunk_file(parsed, "project")
    assert parsed.language == "python"
    assert parsed.symbols[0].name == "login"
    assert chunks[0].start_line == 1
    assert "authenticate" in chunks[0].content


def test_scanner_filters_generated_large_and_external_symlink_files(tmp_path: Path):
    root = tmp_path / "repository"
    root.mkdir()
    (root / "app.py").write_text("value = 1\n", encoding="utf-8")
    (root / ".env").write_text("API_TOKEN=not-indexed\n", encoding="utf-8")
    (root / "too_large.py").write_text("x" * 100, encoding="utf-8")
    generated = root / "node_modules"
    generated.mkdir()
    (generated / "generated.js").write_text("generated", encoding="utf-8")
    outside = tmp_path / "outside.py"
    outside.write_text("outside = True\n", encoding="utf-8")
    try:
        (root / "linked.py").symlink_to(outside)
    except OSError:
        pass

    files, _ = scan_repository(
        root,
        HadeQAConfig(max_file_size_bytes=32),
    )
    relative = {path.relative_to(root).as_posix() for path in files}
    assert relative == {"app.py"}


def test_scanner_rejects_missing_repository_and_parser_handles_syntax_errors(tmp_path: Path):
    with pytest.raises(ValueError, match="existing directory"):
        scan_repository(tmp_path / "missing", HadeQAConfig())
    malformed = tmp_path / "broken.py"
    malformed.write_text("def unfinished(:\n    return 1\n", encoding="utf-8")
    parsed = parse_file(malformed, tmp_path)
    assert parsed.language == "python"
    assert parsed.content.startswith("def unfinished")
    assert chunk_file(parsed, "project")[0].start_line == 1

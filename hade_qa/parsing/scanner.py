import os
from pathlib import Path
from time import perf_counter

from hade_qa.config import HadeQAConfig

IGNORED_SUFFIXES = {
    ".pyc", ".pyo", ".so", ".dll", ".exe", ".bin", ".png", ".jpg",
    ".jpeg", ".gif", ".pdf", ".zip", ".tar", ".gz", ".lock", ".pem",
    ".key", ".p12", ".pfx", ".sqlite", ".sqlite3", ".db",
}


def scan_repository(root: str | Path, config: HadeQAConfig) -> tuple[list[Path], dict]:
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError("repository_path must be an existing directory")

    start = perf_counter()
    files: list[Path] = []
    repo_size = 0
    errors: list[str] = []
    for current, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if d not in config.excluded_dirs]
        dirs.sort()
        names.sort()
        for name in names:
            path = Path(current) / name
            if name == ".env" or name.startswith(".env."):
                continue
            if path.suffix.lower() in IGNORED_SUFFIXES:
                continue
            try:
                if path.is_symlink():
                    continue
                if not path.resolve().is_relative_to(root):
                    errors.append(f"{path}: skipped path outside repository root")
                    continue
                size = path.stat().st_size
                repo_size += size
                if size > config.max_file_size_bytes:
                    continue
                if repo_size > config.max_repo_size_bytes:
                    raise ValueError("repository size limit exceeded")
                files.append(path)
            except OSError as exc:
                errors.append(f"{path}: {exc}")
            if len(files) >= config.max_files:
                break
        if len(files) >= config.max_files:
            break

    return files, {
        "root": str(root),
        "discovered_files": len(files),
        "repository_bytes": repo_size,
        "elapsed_seconds": perf_counter() - start,
        "errors": errors,
    }

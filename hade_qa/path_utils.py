from pathlib import PurePosixPath


def normalize_repository_path(path: str) -> str:
    value = path.replace("\\", "/").strip()
    while value.startswith("./"):
        value = value[2:]
    return str(PurePosixPath(value)).casefold()

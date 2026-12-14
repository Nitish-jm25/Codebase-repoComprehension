import ast
import re
from hashlib import sha256
from pathlib import Path

from hade_qa.models import ParsedFile, Symbol


EXTENSIONS = {
    ".py": "python", ".js": "javascript", ".jsx": "javascript",
    ".ts": "typescript", ".tsx": "typescript",
    ".md": "markdown", ".json": "json", ".yaml": "yaml", ".yml": "yaml",
    ".sql": "sql", ".toml": "toml", ".ini": "ini", ".cfg": "ini",
    ".xml": "xml", ".html": "html", ".css": "css", ".sh": "shell",
    ".java": "java", ".c": "c", ".cpp": "cpp", ".h": "c",
}


def language_for(path: str) -> str:
    return EXTENSIONS.get(Path(path).suffix.lower(), "text")


def parse_file(path: Path, repository_root: Path) -> ParsedFile:
    content = path.read_text(encoding="utf-8", errors="replace")
    rel = path.relative_to(repository_root).as_posix()
    language = language_for(rel)
    digest = sha256(content.encode("utf-8")).hexdigest()
    symbols: list[Symbol] = []
    imports: list[str] = []

    if language == "python":
        try:
            tree = ast.parse(content)
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    if isinstance(node, ast.Import):
                        imports.extend(alias.name for alias in node.names)
                    elif node.module:
                        imports.append(node.module)
                if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    qual = node.name
                    end = getattr(node, "end_lineno", node.lineno)
                    symbols.append(Symbol(qual, type(node).__name__, node.lineno, end, qual))
        except SyntaxError:
            symbols = fallback_symbols(content)
    elif language in {"javascript", "typescript"}:
        imports.extend(re.findall(r'(?:from\s+|require\()["\']([^"\']+)["\']', content))
        symbols = fallback_symbols(content)
    elif language == "java":
        imports.extend(re.findall(r'^\s*import\s+(?:static\s+)?([^;]+);', content, re.M))
        symbols = fallback_symbols(content)
    else:
        symbols = []

    return ParsedFile(rel, language, content, digest, symbols, tuple(dict.fromkeys(imports)))


def fallback_symbols(content: str) -> list[Symbol]:
    patterns = [
        (r"^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_$][\w$]*)", "function"),
        (r"^\s*(?:export\s+)?class\s+([A-Za-z_$][\w$]*)", "class"),
        (r"^\s*(?:public|private|protected|static|\s)*(?:[\w<>\[\], ?]+)\s+([A-Za-z_$][\w$]*)\s*\([^;]*\)\s*\{", "method"),
        (r"^\s*def\s+([A-Za-z_]\w*)\s*\(", "function"),
    ]
    symbols = []
    for line_no, line in enumerate(content.splitlines(), 1):
        for pattern, kind in patterns:
            match = re.match(pattern, line)
            if match:
                name = match.group(1)
                symbols.append(Symbol(name, kind, line_no, line_no, name))
                break
    return symbols

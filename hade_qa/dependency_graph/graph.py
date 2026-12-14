import re
from pathlib import Path

from hade_qa.models import GraphEdge, ParsedFile


def build_dependency_graph(files: list[ParsedFile]) -> list[GraphEdge]:
    edges: list[GraphEdge] = []
    by_stem: dict[str, list[str]] = {}
    for parsed in files:
        stem = Path(parsed.file_path).stem
        by_stem.setdefault(stem, []).append(parsed.file_path)

    for parsed in files:
        for imported in parsed.imports:
            target = imported.replace(".", "/").strip("./")
            candidates = [path for stem, paths in by_stem.items()
                          if stem in target or target.endswith(stem)
                          for path in paths]
            for path in candidates:
                edges.append(GraphEdge(parsed.file_path, path, "imports",
                                       parsed.file_path, 1, f"imports {imported}"))

        for route_match in re.finditer(r"['\"](/[^'\"]+)['\"]", parsed.content):
            line = parsed.content.count("\n", 0, route_match.start()) + 1
            route = route_match.group(1)
            edges.append(GraphEdge(parsed.file_path, route, "http_route",
                                   parsed.file_path, line, route_match.group(0)))

        if re.search(r"(fetch|axios|requests?)[.(]", parsed.content):
            for call in re.finditer(r"(fetch|axios\.(?:get|post|put|delete)|requests?\.\w+)\s*\([^;\n]{0,120}", parsed.content):
                line = parsed.content.count("\n", 0, call.start()) + 1
                edges.append(GraphEdge(parsed.file_path, "http_call", "http_call",
                                       parsed.file_path, line, call.group(0).strip()))

        if re.search(r"(sqlite|psycopg|postgres|mongodb|mongoose|sequelize|sqlalchemy|SELECT\s|INSERT\s|UPDATE\s)", parsed.content, re.I):
            line_match = re.search(r"(sqlite|psycopg|postgres|mongodb|mongoose|sequelize|sqlalchemy|SELECT\s|INSERT\s|UPDATE\s)", parsed.content, re.I)
            line = parsed.content.count("\n", 0, line_match.start()) + 1
            edges.append(GraphEdge(parsed.file_path, "database", "database_access",
                                   parsed.file_path, line, line_match.group(0)))
    return edges

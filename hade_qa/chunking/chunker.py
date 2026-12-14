from hashlib import sha256

from hade_qa.models import Chunk, ParsedFile


def chunk_file(parsed: ParsedFile, project_id: str, max_chars: int = 12_000) -> list[Chunk]:
    lines = parsed.content.splitlines()
    chunks: list[Chunk] = []

    for symbol in parsed.symbols:
        start = max(1, symbol.start_line)
        end = min(len(lines), symbol.end_line)
        content = "\n".join(lines[start - 1:end])
        if not content.strip():
            continue
        for offset, block in split_block(content, max_chars):
            block_lines = block.count("\n") + 1
            digest = sha256(block.encode("utf-8")).hexdigest()
            chunks.append(Chunk(
                chunk_id=f"{project_id}:{parsed.file_path}:{start + offset}:{digest[:12]}",
                project_id=project_id,
                file_path=parsed.file_path,
                language=parsed.language,
                content=block,
                content_hash=digest,
                start_line=start + offset,
                end_line=start + offset + block_lines - 1,
                symbol=symbol.qualified_name,
                kind=symbol.kind,
                imports=parsed.imports,
                source_hash=parsed.content_hash,
            ))

    if not chunks:
        content = parsed.content
        for offset, block in split_block(content, max_chars):
            digest = sha256(block.encode("utf-8")).hexdigest()
            block_lines = block.count("\n") + 1
            chunks.append(Chunk(
                chunk_id=f"{project_id}:{parsed.file_path}:{offset + 1}:{digest[:12]}",
                project_id=project_id,
                file_path=parsed.file_path,
                language=parsed.language,
                content=block,
                content_hash=digest,
                start_line=offset + 1,
                end_line=offset + block_lines,
                kind="file",
                imports=parsed.imports,
                source_hash=parsed.content_hash,
            ))
    return chunks


def split_block(content: str, max_chars: int):
    if len(content) <= max_chars:
        yield 0, content
        return
    line_start = 0
    offset = 0
    for match in content.splitlines(keepends=True):
        if line_start + len(match) > max_chars:
            block = content[offset:line_start]
            if block.strip():
                yield content.count("\n", 0, offset), block
            offset = line_start
        line_start += len(match)
    tail = content[offset:]
    if tail.strip():
        yield content.count("\n", 0, offset), tail

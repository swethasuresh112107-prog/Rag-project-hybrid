"""Turn the FastAPI Markdown docs and any PDFs into chunks in data/chunks.jsonl."""
import json
import re
from pathlib import Path

REPO = Path("fastapi")
DOCS = REPO / "docs/en/docs"
PDFS = Path("pdfs")  # put PDF files here (subfolders are fine)
# reference/ is generated from docstrings, the others are not technical help
SKIP = {"reference", "release-notes.md", "fastapi-people.md", "external-links.md",
        "_llm-test.md", "translation-banner.md", "agent-banner.md"}
MAX_CHARS = 1500  # shortcut: rough stand-in for 512 tokens, check with the tokenizer in Part 2
INCLUDE = re.compile(r"\{\*\s*(\S+)(.*?)\*\}|\{!>?\s*(\S+?)\s*!\}")
HEADING = re.compile(r"(#{1,6})\s+(.*?)(?:\s*\{\s*#([\w-]+)\s*\})?\s*$")


def read_include(match):
    """Return the source code that an include directive points to."""
    path = (REPO / "docs/en" / (match[1] or match[3])).resolve()
    lines = path.read_text(encoding="utf-8").splitlines()
    ranges = re.search(r"ln\[([\d:,]+)\]", match[2] or "")
    if ranges:
        picked = []
        for part in ranges[1].split(","):
            start, _, end = part.partition(":")
            picked += lines[int(start) - 1 : int(end or start)]
        lines = picked
    return "\n".join(lines)


def expand(line):
    match = INCLUDE.search(line)
    if not match:
        return line
    code = read_include(match)
    # {* *} needs its own code fence; {! !} already sits inside one
    return f"```python\n{code}\n```" if match[1] else code


def sections(text, includes=True):
    """Yield (heading path, anchor, body) for each heading."""
    path, anchor, body, fenced = [], "", [], False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
        heading = None if fenced else HEADING.match(line)
        if heading:
            yield path, anchor, "\n".join(body).strip()
            level = len(heading[1])
            title = heading[2].replace("**", "").strip()  # PDF headings are often bold
            path = path[: level - 1] + [title]
            anchor, body = heading[3] or "", []
        else:
            body.append(expand(line) if includes else line)
    yield path, anchor, "\n".join(body).strip()


def blocks(body):
    """Yield paragraphs and whole code blocks."""
    current, fence = [], ""
    for line in body.splitlines():
        mark = re.match(r"\s*(`{3,})", line)
        if not fence and (mark or not line.strip()):
            if current:
                yield "\n".join(current)
            current = []
        if mark and not fence:
            fence = mark[1]
            current.append(line)
        elif mark and line.strip() == fence:
            current.append(line)
            yield "\n".join(current)
            current, fence = [], ""
        elif fence or line.strip():
            current.append(line)
    if current:
        yield "\n".join(current)


def units(block):
    """Cut an oversized block into parts, keeping code fences balanced."""
    if len(block) <= MAX_CHARS:
        return [block]
    lines, opener, closer = block.splitlines(), "", ""
    if lines[0].startswith("```"):
        opener, closer, lines = lines[0] + "\n", "\n```", lines[1:-1]
    room = MAX_CHARS - len(opener) - len(closer)
    parts, current = [], ""
    for line in lines:
        for start in range(0, max(len(line), 1), room):
            bit = line[start : start + room]
            if current and len(current) + 1 + len(bit) > room:
                parts.append(current)
                current = ""
            current = f"{current}\n{bit}" if current else bit
    return [opener + part + closer for part in parts + [current]]


def split(body):
    """Pack paragraphs and code blocks into pieces of at most MAX_CHARS."""
    body = re.sub(r"</?(?:font|span|div)\b[^>]*>", "", body)  # terminal colouring
    pieces, current = [], ""
    for block in blocks(body):
        for unit in units(block):
            if current and len(current) + 2 + len(unit) > MAX_CHARS:
                pieces.append(current)
                current = ""
            current = f"{current}\n\n{unit}" if current else unit
    return pieces + [current] if current else pieces


def add_chunks(chunks, text, file, url, title="", includes=True):
    """Split one document and append its chunks."""
    for path, anchor, body in sections(text, includes):
        for n, piece in enumerate(split(body)):
            chunks.append({
                "id": f"{file}#{anchor or len(chunks)}:{n}",
                "file": file,
                "section": " > ".join(path) or title,
                "url": url + (f"#{anchor}" if anchor else ""),
                "text": piece,
            })


def add_markdown(chunks):
    if not DOCS.is_dir():
        raise SystemExit(f"{DOCS} not found. Clone the FastAPI repository first.")
    for file in sorted(DOCS.rglob("*.md")):
        rel = file.relative_to(DOCS)
        if rel.parts[0] in SKIP:
            continue
        page = rel.with_suffix("").as_posix().removesuffix("index").rstrip("/")
        url = f"https://fastapi.tiangolo.com/{page}/".replace(".com//", ".com/")
        add_chunks(chunks, file.read_text(encoding="utf-8"), rel.as_posix(), url)


def add_pdfs(chunks):
   
    files = sorted(p for p in PDFS.rglob("*") if p.suffix.lower() == ".pdf")
    if not files:
        return
    import pymupdf4llm  # only needed when there are PDFs

    for file in files:
        rel = "pdfs/" + file.relative_to(PDFS).as_posix()
        before = len(chunks)
        try:
            text = pymupdf4llm.to_markdown(str(file))
            add_chunks(chunks, text, rel, url="", title=file.stem, includes=False)
        except Exception as error:  # one bad PDF should not stop the run
            print(f"WARNING: could not read {rel}: {error}")
            continue
        if len(chunks) == before:
            print(f"WARNING: no text from {rel} (scanned PDF?)")
        else:
            print(f"{rel}: {len(chunks) - before} chunks\n  first: {chunks[before]['text'][:200]!r}")


def chunk_file(path: Path, rel: str | None = None) -> list[dict]:
    """Chunk an uploaded .md, .txt, or .pdf file using the project's chunking rules."""
    file_id = rel or path.name
    ext = path.suffix.lower()
    chunks = []
    if ext in {".md", ".txt"}:
        text = path.read_text(encoding="utf-8", errors="replace")
        add_chunks(chunks, text, file_id, url="", title=path.stem, includes=False)
    elif ext == ".pdf":
        import pymupdf4llm

        text = pymupdf4llm.to_markdown(str(path))
        add_chunks(chunks, text, file_id, url="", title=path.stem, includes=False)
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    return chunks


def main():
    chunks = []
    add_markdown(chunks)
    assert not any(re.search(r"^\s*\{\*\s", c["text"], re.M) for c in chunks), "unexpanded code include"
    add_pdfs(chunks)
    assert chunks, "no chunks produced"
    assert max(len(c["text"]) for c in chunks) <= MAX_CHARS, "chunk too long"
    assert len({c["id"] for c in chunks}) == len(chunks), "duplicate chunk ids"
    Path("data").mkdir(exist_ok=True)
    with open("data/chunks.jsonl", "w", encoding="utf-8") as out:
        out.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks)
    longest = max(len(c["text"]) for c in chunks)
    print(f"{len(chunks)} chunks from {len({c['file'] for c in chunks})} files, longest {longest} chars")
    sample = next((c for c in chunks if c["file"] == "tutorial/first-steps.md" and "```python" in c["text"]), chunks[0])
    print(f"\n{sample['section']}\n{sample['url']}\n\n{sample['text']}")


if __name__ == "__main__":
    main()
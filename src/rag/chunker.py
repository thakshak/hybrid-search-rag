"""Section-aware Markdown chunker with metadata and overlap for the GitLab Handbook."""

from dataclasses import dataclass
from pathlib import Path
import re
import statistics

HANDBOOK_DIR = Path(__file__).resolve().parents[2] / "data" / "handbook"

_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*#*$")
_SHORTCODE_LINE_RE = re.compile(r"^\{\{<.*?>\}\}\s*$", re.MULTILINE)


@dataclass
class Chunk:
    """A single retrievable piece of documentation with source metadata."""

    chunk_id: str  # e.g. "communication/chat.md#003"
    source: str    # relative path under data/handbook/
    title: str     # from YAML frontmatter (fallback: filename)
    section: str   # heading breadcrumb, e.g. "Parent > Child" (fallback: "Intro")
    text: str      # clean chunk body

    @property
    def enriched_text(self) -> str:
        """Include title and section breadcrumb so retrieval sees full context."""
        return f"{self.title} | {self.section}\n\n{self.text}"


def parse_frontmatter(raw: str) -> tuple[str | None, str]:
    """Strip YAML frontmatter (if present), extract title, and remove Hugo shortcodes."""
    lines = raw.splitlines()
    title: str | None = None
    body = raw

    if lines and lines[0].strip() == "---":
        for idx in range(1, len(lines)):
            if lines[idx].strip() == "---":
                for fm_line in lines[1:idx]:
                    if fm_line.startswith("title:"):
                        value = fm_line.split(":", 1)[1].strip()
                        title = value.strip("\"'").strip() or None
                        break
                body = "\n".join(lines[idx + 1 :])
                break

    # Remove standalone Hugo shortcode lines like {{< label name="..." >}}
    body = _SHORTCODE_LINE_RE.sub("", body)
    return title, body.strip()


def split_by_headings(body: str) -> list[tuple[str, str]]:
    """Split Markdown body into (section_breadcrumb, section_text) pairs.

    Tracks fenced code blocks so '#' comments inside code are not treated as headings.
    """
    sections: list[tuple[str, str]] = []
    heading_stack: list[tuple[int, str]] = []
    buffer: list[str] = []
    in_code_block = False

    def flush() -> None:
        text = "\n".join(buffer).strip()
        if text:
            breadcrumb = " > ".join(h for _, h in heading_stack) or "Intro"
            sections.append((breadcrumb, text))
        buffer.clear()

    for line in body.splitlines():
        if line.lstrip().startswith("```"):
            in_code_block = not in_code_block
            buffer.append(line)
            continue

        if not in_code_block:
            match = _HEADING_RE.match(line.strip())
            if match:
                flush()
                level = len(match.group(1))
                heading_text = match.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, heading_text))
                continue

        buffer.append(line)

    flush()
    return sections


def _split_long_line(line: str, max_chars: int) -> list[str]:
    """Slice a single oversized line on whitespace boundaries near max_chars."""
    pieces: list[str] = []
    remaining = line.strip()
    while len(remaining) > max_chars:
        cut = remaining.rfind(" ", 0, max_chars + 1)
        if cut <= 0:
            # No whitespace found before max_chars; force a hard cut to make progress.
            cut = max_chars
        pieces.append(remaining[:cut].rstrip())
        remaining = remaining[cut:].lstrip()
    if remaining:
        pieces.append(remaining)
    return pieces


def _tail_overlap(text: str, overlap: int) -> str:
    """Take up to `overlap` trailing chars, snapping forward to avoid cutting mid-word."""
    if overlap <= 0 or not text:
        return ""
    if len(text) <= overlap:
        return text
    tail = text[-overlap:]
    # Snap forward to the first whitespace boundary so the overlap starts cleanly.
    match = re.search(r"\s+", tail)
    if match and match.end() < len(tail):
        return tail[match.end() :].strip()
    return tail.strip()


def _to_atomic_units(text: str, max_chars: int) -> list[tuple[str, str]]:
    """Break text into (join_separator, unit) pairs, each <= max_chars."""
    units: list[tuple[str, str]] = []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    for p_idx, para in enumerate(paragraphs):
        para_sep = "\n\n" if p_idx > 0 else ""
        if len(para) <= max_chars:
            units.append((para_sep, para))
            continue

        # Paragraph is too large (e.g. long list or table): fall back to lines.
        lines = [ln for ln in para.splitlines() if ln.strip()]
        for l_idx, line in enumerate(lines):
            line_sep = para_sep if l_idx == 0 else "\n"
            if len(line) <= max_chars:
                units.append((line_sep, line))
                continue

            # Single line is still too large: split on whitespace boundaries.
            for w_idx, piece in enumerate(_split_long_line(line, max_chars)):
                word_sep = line_sep if w_idx == 0 else " "
                units.append((word_sep, piece))

    return units


def split_text(text: str, max_chars: int = 1200, overlap: int = 200) -> list[str]:
    """Split text into overlapping chunks bounded by max_chars."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    units = _to_atomic_units(cleaned, max_chars)
    chunks: list[str] = []
    current = ""

    for sep, unit in units:
        if not current:
            current = unit
            continue

        candidate = f"{current}{sep}{unit}"
        if len(candidate) <= max_chars:
            current = candidate
            continue

        # Flush current chunk, then seed the next chunk with tail overlap.
        chunks.append(current.strip())
        ov = _tail_overlap(current, overlap)
        ov_candidate = f"{ov}\n\n{unit}" if ov else unit
        if ov and len(ov_candidate) <= max_chars:
            current = ov_candidate
        else:
            # Drop overlap for this unit so we never stall or exceed max_chars.
            current = unit

    if current.strip():
        chunks.append(current.strip())

    return chunks


def chunk_markdown_file(
    path: Path,
    root: Path = HANDBOOK_DIR,
    max_chars: int = 1200,
    overlap: int = 200,
) -> list[Chunk]:
    """Load and chunk a single Markdown file into Chunk objects."""
    raw = path.read_text(encoding="utf-8")
    source = path.relative_to(root).as_posix()
    frontmatter_title, body = parse_frontmatter(raw)
    title = frontmatter_title or path.stem.replace("-", " ").title()

    chunks: list[Chunk] = []
    for section, section_text in split_by_headings(body):
        for piece in split_text(section_text, max_chars=max_chars, overlap=overlap):
            chunks.append(
                Chunk(
                    chunk_id=f"{source}#{len(chunks):03d}",
                    source=source,
                    title=title,
                    section=section,
                    text=piece,
                )
            )
    return chunks


def load_and_chunk_handbook(
    root: Path = HANDBOOK_DIR,
    max_chars: int = 1200,
    overlap: int = 200,
) -> list[Chunk]:
    """Recursively load and chunk all Markdown files under root."""
    all_chunks: list[Chunk] = []
    for md_path in sorted(root.rglob("*.md")):
        all_chunks.extend(
            chunk_markdown_file(md_path, root=root, max_chars=max_chars, overlap=overlap)
        )
    return all_chunks


if __name__ == "__main__":
    md_files = sorted(HANDBOOK_DIR.rglob("*.md"))
    chunks = load_and_chunk_handbook()
    lengths = [len(c.text) for c in chunks]

    print(f"Total files : {len(md_files)}")
    print(f"Total chunks: {len(chunks)}")
    print(
        f"Chunk chars : min={min(lengths)}, median={int(statistics.median(lengths))}, "
        f"mean={int(statistics.mean(lengths))}, max={max(lengths)}"
    )

    # Pick 3 diverse sample chunks to inspect formatting and metadata.
    sample_sources = [
        "engineering/workflow/strategic-priority-codes.md",
        "communication/confidentiality-levels.md",
        "communication/chat.md",
    ]
    print("\n=== Sample Chunks ===")
    for src in sample_sources:
        matches = [c for c in chunks if c.source == src]
        if not matches:
            continue
        # Pick the second chunk if available to show non-intro breadcrumbs too.
        sample = matches[1] if len(matches) > 1 else matches[0]
        preview = sample.text[:250].replace("\n", " ")
        if len(sample.text) > 250:
            preview += "..."
        print(f"\n[{sample.chunk_id}] ({len(sample.text)} chars)")
        print(f"  title  : {sample.title}")
        print(f"  section: {sample.section}")
        print(f"  preview: {preview}")

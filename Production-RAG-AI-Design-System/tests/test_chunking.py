import random
import re

from chunking import Chunk, chunk_id, chunk_markdown, count_tokens, embedding_text, normalize

REFERENCE = """# Leave Policy
Employees get 24 days of annual leave. Unused leave carries over up to 10 days.

Name: Priya Sharma
Role: HR Business Partner
Email: priya@acme.com

# Travel Policy
Economy class for flights under 6 hours."""


def test_normalize():
    assert normalize("a\r\nb\t c   d\n\n\n\n\ne ") == "a\nb c d\n\n\ne"


def test_reference_example_three_chunks():
    chunks = chunk_markdown("doc1", REFERENCE, max_tokens=350)
    assert len(chunks) == 3
    assert chunks[0].text.startswith("# Leave Policy")
    assert "24 days of annual leave" in chunks[0].text
    record = chunks[1].text
    for line in ("Name: Priya Sharma", "Role: HR Business Partner", "Email: priya@acme.com"):
        assert line in record
    assert "Leave" not in record and "Travel" not in record
    assert chunks[2].section_path == "Travel Policy"
    assert [c.ordinal for c in chunks] == [0, 1, 2]


def test_short_sections_without_record_are_separate_by_heading():
    # A heading always starts a new chunk, so sections never blur into one chunk.
    text = "# A\nalpha text.\n\n# B\nbeta text."
    chunks = chunk_markdown("d", text, max_tokens=350)
    assert [c.section_path for c in chunks] == ["A", "B"]


def test_nested_section_path():
    chunks = chunk_markdown("d", "# A\n\n## B\n\nSome text under B.", max_tokens=350)
    assert chunks[-1].section_path == "A > B"
    assert "## B" in chunks[-1].text


def test_paragraphs_packed_until_limit():
    paras = [f"Paragraph {i} " + "word " * 40 for i in range(6)]  # ~45 tokens each
    chunks = chunk_markdown("d", "\n\n".join(paras), max_tokens=100)
    assert len(chunks) == 3
    assert all(count_tokens(c.text) <= 100 for c in chunks)


def test_no_chunk_exceeds_limit():
    rng = random.Random(7)
    words = ["alpha", "beta", "gamma", "delta", "leave", "policy", "laptop"]
    paras = [" ".join(rng.choice(words) for _ in range(rng.randint(5, 120))) + "." for _ in range(40)]
    huge_sentence = " ".join(rng.choice(words) for _ in range(1000))
    text = "# Big\n\n" + "\n\n".join(paras) + "\n\n" + huge_sentence
    chunks = chunk_markdown("d", text, max_tokens=100)
    assert chunks
    assert all(count_tokens(c.text) <= 100 for c in chunks)
    # no words lost
    original = re.findall(r"\w+", text)
    rebuilt = re.findall(r"\w+", " ".join(c.text for c in chunks))
    assert rebuilt == original


def test_heading_never_last_line():
    text = "# One\n\n" + ("filler sentence here. " * 30) + "\n\n# Two\n\n## Three\n\nbody of three."
    for c in chunk_markdown("d", text, max_tokens=60):
        last = [ln for ln in c.text.splitlines() if ln.strip()][-1]
        assert not last.lstrip().startswith("#"), c.text


def test_chunk_ids_stable_and_content_based():
    paras = [f"# S{i}\n\nThis is paragraph number {i} with content." for i in range(5)]
    a = chunk_markdown("d", "\n\n".join(paras), max_tokens=350)
    b = chunk_markdown("d", "\n\n".join(paras), max_tokens=350)
    assert [c.id for c in a] == [c.id for c in b]
    paras[2] = "# S2\n\nThis paragraph was edited."
    c = chunk_markdown("d", "\n\n".join(paras), max_tokens=350)
    changed = [i for i in range(5) if a[i].id != c[i].id]
    assert changed == [2]
    assert a[0].id == chunk_id("d", a[0].section_path, a[0].text)
    assert len(a[0].id) == 32


def test_embedding_text_headers():
    ch = Chunk(id="x", ordinal=0, section_path="Leave > Maternity", text="26 weeks.", token_count=3)
    assert embedding_text("HR Handbook", ch, headers=True) == "HR Handbook > Leave > Maternity\n\n26 weeks."
    assert embedding_text("HR Handbook", ch, headers=False) == "26 weeks."
    bare = Chunk(id="y", ordinal=0, section_path="", text="hello", token_count=1)
    assert embedding_text("Notes", bare, headers=True) == "Notes\n\nhello"


def test_bold_heading_markers_not_in_section_path():
    chunks = chunk_markdown("d", "# **IT Runbook**\n\n## **Password Reset**\n\nReset at the portal.", 350)
    assert chunks[-1].section_path == "IT Runbook > Password Reset"

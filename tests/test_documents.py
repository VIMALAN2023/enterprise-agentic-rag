from rag.documents import chunk_document, split_sections, window
from tests.conftest import DOCS


def test_split_sections_builds_heading_paths():
    text = (
        "# Policy\n\nIntro.\n\n## Hotels\n\nCaps.\n\n### London\n\nGBP 220.\n\n## Meals\n\nEUR 60."
    )
    title, sections = split_sections(text)
    assert title == "Policy"
    assert sections == [
        ("", "Intro."),
        ("Hotels", "Caps."),
        ("Hotels > London", "GBP 220."),
        ("Meals", "EUR 60."),
    ]


def test_plain_text_without_headings_is_one_section():
    title, sections = split_sections("just some text")
    assert title == ""
    assert sections == [("", "just some text")]


def test_window_respects_size_and_overlaps():
    text = " ".join(f"Sentence number {i}." for i in range(200))
    pieces = window(text, size=300, overlap=50)
    assert len(pieces) > 1
    assert all(len(p) <= 300 for p in pieces)
    # consecutive windows share some text
    assert pieces[0][-20:].split()[-1] in pieces[1]


def test_chunks_never_mix_sections_and_have_stable_ids():
    chunks = chunk_document(DOCS / "travel-expense-policy.md", size=900, overlap=150)
    assert chunks[0].title == "Travel and Expense Policy"
    assert [c.id for c in chunks] == [f"travel-expense-policy.md#{i}" for i in range(len(chunks))]
    hotel = [c for c in chunks if c.section == "Hotels"]
    assert hotel and "GBP 220" in hotel[0].text
    assert all("per diem" not in c.text for c in hotel)

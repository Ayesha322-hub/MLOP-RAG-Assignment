from ingestion.chunking import chunk_paragraphs, count_tokens, point_id
from ingestion.cleaning import clean_pages, is_heading, normalise
from ingestion.common import doc_title_for, policy_type_for
from ingestion.parsing import Page


def _paragraphs(n_pages=4, words=300):
    return [(p, " ".join(f"word{p}_{i}" for i in range(words)), f"SECTION {p}") for p in range(1, n_pages + 1)]


def test_chunks_respect_size_and_overlap():
    chunks = chunk_paragraphs(_paragraphs(), chunk_size=256, overlap_pct=20)
    assert len(chunks) > 3
    assert all(c.token_count <= 256 + 8 for c in chunks)  # edges snap to word boundaries
    # consecutive windows start 256 - 51 tokens apart, so they share text
    assert chunks[0].text[-40:] in chunks[0].text
    assert chunks[1].page_start >= chunks[0].page_start


def test_zero_overlap_loses_no_words_and_never_cuts_words():
    paragraphs = _paragraphs(n_pages=2, words=200)
    chunks = chunk_paragraphs(paragraphs, chunk_size=128, overlap_pct=0)
    words = [w for _, text, _ in paragraphs for w in text.split()]
    chunk_words = [w for c in chunks for w in c.text.split()]
    assert set(words) <= set(chunk_words)          # nothing lost
    assert set(chunk_words) <= set(words)          # no word fragments


def test_chunk_metadata_tracks_pages_and_sections():
    chunks = chunk_paragraphs(_paragraphs(), chunk_size=512, overlap_pct=10)
    assert chunks[0].page_start == 1
    assert chunks[-1].page_end == 4
    assert chunks[0].section == "SECTION 1"


def test_point_ids_are_deterministic_per_collection():
    assert point_id("abc", "c1", 0) == point_id("abc", "c1", 0)
    assert point_id("abc", "c1", 0) != point_id("abc", "c2", 0)
    assert point_id("abc", "c1", 0) != point_id("abc", "c1", 1)


def test_heading_detection():
    assert is_heading("GENERAL EXCEPTIONS")
    assert is_heading("Section II - Liability to Third Parties")
    assert is_heading("CONDITIONS:")
    assert not is_heading("The Company will indemnify the Insured against loss or damage to the vehicle.")
    assert not is_heading("12")


def test_cleaning_removes_headers_page_numbers_and_joins_hyphens():
    header = "UBL INSURERS LIMITED"
    pages = [
        Page(1, f"{header}\nSECTION I\nThe Company will pay for loss or dam-\nage to the vehicle.\n1", "ocr"),
        Page(2, f"{header}\nGENERAL EXCEPTIONS\nThe Company shall not be liable for war risks.\n2", "ocr"),
        Page(3, f"{header}\nCONDITIONS\nNotice must be given in writing.\n3", "ocr"),
    ]
    paragraphs = clean_pages(pages)
    texts = [t for _, t, _ in paragraphs]
    assert header not in texts
    assert not any(t.strip() in {"1", "2", "3"} for t in texts)
    assert any("damage to the vehicle" in t for t in texts)
    war = next(p for p in paragraphs if "war risks" in p[1])
    assert war[2] == "GENERAL EXCEPTIONS" and war[0] == 2


def test_ocr_pipe_read_as_capital_i():
    assert normalise("SECTION | - LOSS OR DAMAGE") == "SECTION I - LOSS OR DAMAGE"
    assert normalise("a || b") == "a || b"


def test_normalise_quotes_and_spaces():
    assert normalise("“Insured’s”   vehicle") == "\"Insured's\" vehicle"


def test_policy_type_from_ubl_filenames():
    assert policy_type_for("Motor-Insurance-Policy-Wording.pdf") == "motor"
    assert policy_type_for("Home-Insurance-Policy-Wording.pdf") == "home"
    assert policy_type_for("Personal-Accident-Insurance-Policy-Wording.pdf") == "personal_accident"
    assert policy_type_for("Domestic-Air-Travel-Policy-Wording.pdf") == "domestic_travel"
    assert policy_type_for("Policy-Wording-ScheduleEx.-Countries.pdf") == "international_travel"
    assert doc_title_for("Policy-Wording-ScheduleEx.-Countries.pdf") == "International Air Travel Policy Wording"


def test_red_print_on_tinted_page_is_recovered_by_ocr(tmp_path):
    """Home policy page 1 is red text on purple paper: grayscale OCR returns nothing."""
    import shutil

    import pytest

    if not (shutil.which("tesseract") and shutil.which("pdftoppm")):
        pytest.skip("tesseract/poppler not installed")
    from PIL import Image, ImageDraw, ImageFont

    from ingestion.parsing import parse_pdf

    image = Image.new("RGB", (1700, 600), (205, 190, 230))
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 44)
    except OSError:
        font = ImageFont.load_default(size=44)
    lines = ["PREMIUM PAYMENT CLAUSE", "The Insured confirms that the premium", "has been paid in full to the Insurers."]
    for i, line in enumerate(lines):
        draw.text((80, 80 + 90 * i), line, fill=(215, 60, 70), font=font)
    pdf = tmp_path / "red.pdf"
    image.save(pdf, resolution=150)
    pages = parse_pdf(pdf)
    assert pages[0].method == "ocr"
    assert "PREMIUM" in pages[0].text.upper()

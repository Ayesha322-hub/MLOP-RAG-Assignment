"""Builds a small *image-only* PDF (like the scanned Home/Motor/PA wordings) for smoke tests.

The text is synthetic and clearly marked as such; it is not UBL policy wording.
It lets the OCR path, chunking, indexing and querying be tested end to end
without the real dataset.

    python tests/fixtures/make_scanned_pdf.py out_dir/
"""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PAGES = [
    [
        "SYNTHETIC TEST DOCUMENT - NOT A REAL POLICY",
        "MOTOR INSURANCE POLICY WORDING",
        "SECTION I - LOSS OR DAMAGE",
        "The Company will indemnify the Insured against loss of or damage to the Motor Vehicle "
        "caused by accidental external means, fire, external explosion, self ignition, lightning, "
        "burglary, house-breaking or theft, riot and strike, malicious act, earthquake, flood, "
        "storm, typhoon, hurricane and inundation.",
        "SECTION II - LIABILITY TO THIRD PARTIES",
        "The Company will indemnify the Insured against legal liability for death or bodily injury "
        "to any person and damage to property caused by the use of the Motor Vehicle.",
    ],
    [
        "SYNTHETIC TEST DOCUMENT - NOT A REAL POLICY",
        "GENERAL EXCEPTIONS",
        "The Company shall not be liable for loss or damage arising while the vehicle is driven by "
        "any person who does not hold a valid driving licence, or while the driver is under the "
        "influence of intoxicating liquor or drugs. War, invasion and nuclear risks are excluded.",
        "CLAIMS PROCEDURE",
        "In the event of any accident or loss the Insured shall give immediate notice in writing to "
        "the Company. The following documents are required: duly filled claim form, copy of the "
        "driving licence, copy of the vehicle registration book, police report in case of theft, "
        "and repair estimates from a workshop approved by the Company.",
    ],
]


def render(lines: list[str]) -> Image.Image:
    image = Image.new("L", (1700, 2200), color=255)  # A4-ish at 200 dpi, greyscale "scan"
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 34)
    except OSError:
        font = ImageFont.load_default(size=34)
    y = 150
    for line in lines:
        for wrapped in textwrap.wrap(line, width=70) or [""]:
            draw.text((140, y), wrapped, fill=0, font=font)
            y += 52
        y += 40
    return image


def main(out_dir: str) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    images = [render(page) for page in PAGES]
    path = out / "Motor-Insurance-Policy-Wording-SYNTHETIC.pdf"
    images[0].save(path, save_all=True, append_images=images[1:], resolution=200)
    return path


if __name__ == "__main__":
    print(main(sys.argv[1] if len(sys.argv) > 1 else "."))

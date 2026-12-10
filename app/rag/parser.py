"""PDF text extraction with PyMuPDF."""

from dataclasses import dataclass
import fitz


@dataclass(frozen=True)
class PageContent:
    page: int
    text: str


def parse_pdf(data: bytes) -> list[PageContent]:
    pages: list[PageContent] = []
    with fitz.open(stream=data, filetype="pdf") as doc:
        for i, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append(PageContent(page=i, text=text))
    return pages

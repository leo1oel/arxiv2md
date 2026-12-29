"""Parse arXiv HTML into metadata and section structure."""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from typing import Iterable

from arxiv2md.markdown import convert_all_mathml_to_latex
from arxiv2md.schemas import SectionNode


try:
    from bs4 import BeautifulSoup
    from bs4.element import NavigableString, Tag
except ImportError as exc:  # pragma: no cover - runtime dependency check
    raise RuntimeError("BeautifulSoup4 is required for HTML parsing (pip install beautifulsoup4).") from exc


_HEADING_RE = re.compile(r"^h[1-6]$")
_EMAIL_RE = re.compile(r"^[\w.+-]+@[\w.-]+\.\w+$")
# Keywords that indicate footnotes or contribution statements (case-insensitive check)
_SKIP_KEYWORDS = {"footnotemark:", "equal contribution", "work performed", "listing order"}
_MAX_AUTHOR_PART_LENGTH = 80  # Filter out long contribution statements


@dataclass
class ParsedArxivHtml:
    """Parsed content extracted from arXiv HTML."""

    title: str | None
    authors: list[str]
    abstract: str | None
    sections: list[SectionNode]
    base_href: str | None = None
    front_html: str | None = None


def parse_arxiv_html(html: str) -> ParsedArxivHtml:
    """Extract title, authors, abstract, and section tree from HTML."""
    soup = BeautifulSoup(html, "html.parser")
    document_root = _find_document_root(soup)

    title = _extract_title(soup)
    authors = _extract_authors(soup)
    abstract = _extract_abstract(soup)
    sections = _extract_sections(document_root)
    base_href = _extract_base_href(soup)
    front_html = _extract_front_html(document_root)

    return ParsedArxivHtml(title=title, authors=authors, abstract=abstract, sections=sections, base_href=base_href, front_html=front_html)


# Front-of-paper blocks that already have their own place in the output
# (title, authors, abstract), are page furniture, or are author footnote text
# LaTeXML hoists out of the author block.
_FRONT_SKIP_CLASSES = {"ltx_title_document", "ltx_authors", "ltx_abstract", "ltx_TOC", "ltx_pagination", "ltx_note"}


def _extract_front_html(root: Tag) -> str | None:
    """Content between the title block and the first section.

    Sections only hold what follows their heading, so anything an author put
    after the abstract and before \\section{Introduction} had no section to
    land in: a teaser figure (Figure 1 of arXiv:2407.06438 and
    arXiv:2502.13923) or a table of project links (arXiv:2406.16860).
    Elements before the title are skipped: LaTeXML puts unexpanded class
    macros there (``\\reportnumber`` in arXiv:2501.12948), not paper content.
    """
    children = [child for child in root.children if isinstance(child, Tag)]
    title = next((child for child in children if "ltx_title_document" in child.get("class", [])), None)
    if title is not None:
        children = children[children.index(title) + 1 :]
    parts: list[str] = []
    for child in children:
        if child.name == "section":
            break
        # A block with a heading of its own (keywords) is already a section.
        if child.name == "nav" or _FRONT_SKIP_CLASSES.intersection(child.get("class", [])) or child.find(_HEADING_RE):
            continue
        parts.append(str(child))
    html = "".join(parts).strip()
    return html or None


def _extract_base_href(soup: BeautifulSoup) -> str | None:
    """Read the document's declared base URL, if it has one.

    arXiv serves every paper with ``<base href="/html/<id>v<n>/">``. That tag is
    how a browser knows a relative ``src="x1.png"`` belongs to the paper's own
    directory, and honouring it is the only way to get the version right: the
    request URL may carry no version at all.
    """
    base = soup.find("base", href=True)
    if not base:
        return None
    href = str(base["href"]).strip()
    return href or None


def _find_document_root(soup: BeautifulSoup) -> Tag:
    root = soup.find("article", class_=re.compile(r"ltx_document"))
    if root:
        return root
    article = soup.find("article")
    if article:
        return article
    if soup.body:
        return soup.body
    return soup


def _extract_title(soup: BeautifulSoup) -> str | None:
    title_tag = soup.find("h1", class_=re.compile(r"ltx_title"))
    if title_tag:
        return title_tag.get_text(" ", strip=True)
    if soup.title:
        return soup.title.get_text(" ", strip=True)
    return None


def _extract_authors(soup: BeautifulSoup) -> list[str]:
    authors_container = soup.find("div", class_="ltx_authors")
    if not authors_container:
        document_root = _find_document_root(soup)
        authors_container = document_root.find("div", class_="ltx_authors")
    if not authors_container:
        return []

    author_nodes = authors_container.find_all(
        lambda tag: tag.name == "span"
        and "ltx_text" in tag.get("class", [])
        and "ltx_font_bold" in tag.get("class", [])
    )
    if not author_nodes:
        author_nodes = authors_container.find_all(class_=re.compile(r"ltx_author|ltx_personname"))

    authors: list[str] = []
    for node in author_nodes:
        for text in _clean_author_text(node):
            if text and text not in authors:
                authors.append(text)
    return authors


def _clean_author_text(node: Tag) -> list[str]:
    """Extract clean author names/affiliations, filtering out emails and footnotes."""
    clone = BeautifulSoup(str(node), "html.parser")
    # Remove superscripts (footnote markers)
    for sup in clone.find_all("sup"):
        sup.decompose()
    # Remove note elements
    for note in clone.find_all(class_=re.compile(r"ltx_note|ltx_role_footnote")):
        note.decompose()

    text = clone.get_text("\n", strip=True)
    parts = [re.sub(r"\s+", " ", part).strip() for part in text.splitlines()]

    cleaned: list[str] = []
    for part in parts:
        if not part:
            continue
        # Strip leading & (author separator in some papers)
        part = part.lstrip("&").strip()
        if not part:
            continue
        # Skip emails
        if _EMAIL_RE.match(part):
            continue
        # Skip pure numbers (footnote references)
        if part.isdigit():
            continue
        # Skip footnote markers and contribution keywords
        part_lower = part.lower()
        if any(marker in part_lower for marker in _SKIP_KEYWORDS):
            continue
        # Skip very long text (likely contribution statements)
        if len(part) > _MAX_AUTHOR_PART_LENGTH:
            continue
        # Skip text that looks like a sentence (contains multiple periods or common sentence patterns)
        if part.count(".") > 1 or (part.endswith(".") and len(part) > 40):
            continue
        cleaned.append(part)
    return cleaned


def _extract_abstract(soup: BeautifulSoup) -> str | None:
    abstract = soup.find(class_=re.compile(r"ltx_abstract"))
    if not abstract:
        return None
    return _text_with_tex(abstract)


def _text_with_tex(tag: Tag) -> str:
    """Text of ``tag`` with each formula as ``$tex$``.

    Raw MathML flattens to its glyphs followed by the TeX annotation. The copy
    keeps ``tag``'s math elements for the section HTML serialized later.
    """
    clone = copy.copy(tag)
    convert_all_mathml_to_latex(clone)
    return clone.get_text(" ", strip=True)


def _extract_sections(root: Tag) -> list[SectionNode]:
    headings = [heading for heading in _iter_headings(root) if not _is_title_heading(heading)]
    sections: list[SectionNode] = []
    stack: list[SectionNode] = []

    for heading in headings:
        level = int(heading.name[1])
        # A title is one line, in both the heading and the Contents list.
        title = " ".join(_text_with_tex(heading).split())
        anchor = heading.get("id") or heading.parent.get("id")
        html = _collect_section_html(heading)

        node = SectionNode(title=title, level=level, anchor=anchor, html=html)

        while stack and stack[-1].level >= level:
            stack.pop()

        if stack:
            stack[-1].children.append(node)
        else:
            sections.append(node)

        stack.append(node)

    return sections


def _iter_headings(root: Tag) -> Iterable[Tag]:
    for heading in root.find_all(_HEADING_RE):
        if heading.find_parent("nav"):
            continue
        if heading.find_parent(class_=re.compile(r"ltx_abstract")):
            continue
        yield heading


def _is_title_heading(heading: Tag) -> bool:
    classes = heading.get("class", [])
    return "ltx_title_document" in classes


def _collect_section_html(heading: Tag) -> str | None:
    section = heading.find_parent("section")
    if not section:
        return None

    parts: list[str] = []
    started = False
    for child in section.children:
        if child == heading:
            started = True
            continue
        if not started:
            continue
        if isinstance(child, Tag) and child.name == "section":
            continue
        if isinstance(child, Tag) and any(
            cls.startswith("ltx_section") or cls.startswith("ltx_subsection") or cls.startswith("ltx_subsubsection")
            for cls in child.get("class", [])
        ):
            continue
        if isinstance(child, NavigableString):
            text = str(child)
            if text.strip():
                parts.append(text)
            continue
        if isinstance(child, Tag):
            parts.append(str(child))
    html = "".join(parts).strip()
    return html or None

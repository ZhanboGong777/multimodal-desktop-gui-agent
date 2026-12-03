"""Build the Week 7 Word report from its Markdown and adjacent PNG charts."""

import argparse
import re
import unicodedata
from pathlib import Path
from urllib.parse import quote, urlsplit

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.image.image import Image
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

CONTENT_WIDTH = 6.3
BODY_EAST_ASIAN = "华文宋体"
HEADING_EAST_ASIAN = "黑体"
MARKDOWN_ESCAPE = re.compile(r"\\([\\`*{}\[\]()#+.!_|-])")
INLINE = re.compile(
    r"(?<!\\)(\[([^\]]+)\]\(([^\n]+?)\)|`([^`]+)`|\*\*([^*]+)\*\*|\*([^*]+)\*)"
)
HEADING = re.compile(r"^(#{1,3})\s+(.+)$")
FIGURE = re.compile(r"^!\[([^\]]*)\]\((.+)\)$")
LIST_ITEM = re.compile(r"^( *)([-+*]|\d+[.)])\s+(.+)$")
TABLE_RULE = re.compile(r"^:?-{3,}:?$")
FENCE = re.compile(r"^```[^\n]*$")
PAGE_BREAK = "<!-- pagebreak -->"
NUMBER = re.compile(r"^[+−-]?\d[\d,.]*(?:\s?[/–−-]\s?\d[\d,.]*)?[%％]?$")


def child(parent, tag, *successors):
    node = parent.find(qn(tag))
    if node is not None:
        return node
    node = OxmlElement(tag)
    qualified = {qn(successor) for successor in successors}
    following = next((element for element in parent if element.tag in qualified), None)
    if following is None:
        parent.append(node)
    else:
        following.addprevious(node)
    return node


def set_font(target, name, east_asian, points, bold=False):
    target.font.name = name
    target.font.size = Pt(points)
    target.font.bold = bold
    target.font.color.rgb = RGBColor(0, 0, 0)
    fonts = target._element.get_or_add_rPr().rFonts
    for attr in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        fonts.attrib.pop(qn(f"w:{attr}"), None)
    for attr, value in (
        ("ascii", name), ("hAnsi", name), ("cs", name), ("eastAsia", east_asian)
    ):
        fonts.set(qn(f"w:{attr}"), value)


def paragraph_style(document, name, size, line, *, before=0, after=0,
                    align=WD_ALIGN_PARAGRAPH.LEFT, heading=False, keep=False,
                    font="Times New Roman"):
    styles = document.styles
    style = styles[name] if name in styles else styles.add_style(
        name, WD_STYLE_TYPE.PARAGRAPH
    )
    set_font(style, font, HEADING_EAST_ASIAN if heading else BODY_EAST_ASIAN, size)
    paragraph = style.paragraph_format
    paragraph.space_before = Pt(before)
    paragraph.space_after = Pt(after)
    paragraph.line_spacing = Pt(line)
    paragraph.alignment = align
    paragraph.keep_together = keep
    paragraph.keep_with_next = keep
    paragraph.widow_control = True
    properties = style._element.get_or_add_pPr()
    for tag in ("w:pBdr", "w:contextualSpacing"):
        element = properties.find(qn(tag))
        if element is not None:
            properties.remove(element)
    return style


def new_document():
    document = Document()
    section = document.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.left_margin = Pt(79.2)
    section.right_margin = Pt(79.2)
    section.top_margin = Pt(72)
    section.bottom_margin = Pt(62)
    section.header_distance = Pt(36)
    section.footer_distance = Pt(27)

    paragraph_style(
        document, "Normal", 12, 23.4, after=6, align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )
    paragraph_style(
        document, "Title", 18, 25, after=17, align=WD_ALIGN_PARAGRAPH.CENTER,
        heading=True, keep=True
    )
    paragraph_style(document, "Heading 1", 15, 21, before=17, after=10,
                    heading=True, keep=True)
    paragraph_style(document, "Heading 2", 13, 19, before=11, after=5,
                    heading=True, keep=True)
    paragraph_style(document, "Week7 Table Text", 10.5, 16)
    paragraph_style(document, "Week7 Caption", 10.5, 16, before=4, after=8,
                    align=WD_ALIGN_PARAGRAPH.CENTER)
    paragraph_style(document, "Week7 Figure", 12, 23.4, before=4,
                    align=WD_ALIGN_PARAGRAPH.CENTER, keep=True)
    document.styles["Week7 Figure"].paragraph_format.line_spacing = None
    paragraph_style(document, "Week7 Code", 9, 15, after=7, font="Courier New")
    paragraph_style(document, "Week7 List", 12, 23.4, after=3)
    paragraph_style(document, "Footer", 12, 16, align=WD_ALIGN_PARAGRAPH.CENTER)
    footer = section.footer.paragraphs[0]
    footer.style = document.styles["Footer"]
    page_field = OxmlElement("w:fldSimple")
    page_field.set(qn("w:instr"), "PAGE")
    page_field.append(footer.add_run("1")._element)
    footer._p.append(page_field)

    metadata = document.core_properties
    metadata.author = ""
    metadata.last_modified_by = ""
    metadata.comments = ""
    return document


def add_link(paragraph, label, destination):
    destination = destination.strip()
    if destination.startswith("<") and destination.endswith(">"):
        destination = destination[1:-1]
    parsed = urlsplit(destination)
    if parsed.scheme.lower() not in ("", "http", "https", "mailto") or not destination:
        paragraph.add_run(label)
        return
    hyperlink = OxmlElement("w:hyperlink")
    if destination.startswith("#"):
        hyperlink.set(qn("w:anchor"), destination[1:])
    else:
        if not parsed.scheme:
            destination = quote(destination, safe="/?#%=&-._~")
        relation = paragraph.part.relate_to(
            destination, RELATIONSHIP_TYPE.HYPERLINK, is_external=True
        )
        hyperlink.set(qn("r:id"), relation)
    run = paragraph.add_run(label)
    run.font.underline = True
    run.font.color.rgb = RGBColor(0, 0, 0)
    hyperlink.append(run._element)
    paragraph._p.append(hyperlink)


def unescape(text):
    return MARKDOWN_ESCAPE.sub(r"\1", text)


def add_inline(paragraph, text):
    position = 0
    for match in INLINE.finditer(text):
        if match.start() > position:
            paragraph.add_run(unescape(text[position:match.start()]))
        _, label, destination, code, bold, italic = match.groups()
        if label is not None:
            add_link(paragraph, unescape(label), destination)
        elif code is not None:
            run = paragraph.add_run(code)
            run.font.name = "Courier New"
        else:
            run = paragraph.add_run(unescape(bold if bold is not None else italic))
            if bold is not None:
                run.bold = True
            else:
                run.italic = True
        position = match.end()
    if position < len(text):
        paragraph.add_run(unescape(text[position:]))


def heading_text(document, text, style):
    paragraph = document.add_paragraph(style=style)
    add_inline(paragraph, text)
    return paragraph


def split_table_row(line):
    line = line.strip()
    line = line.removeprefix("|")
    if line.endswith("|") and not line.endswith(r"\|"):
        line = line[:-1]
    return [cell.strip() for cell in re.split(r"(?<!\\)\|", line)]


def table_start(lines, index):
    if index + 1 >= len(lines) or "|" not in lines[index]:
        return False
    headings = split_table_row(lines[index])
    separators = split_table_row(lines[index + 1])
    return len(headings) == len(separators) and all(
        TABLE_RULE.fullmatch(separator) for separator in separators
    )


def display_width(value):
    # Ignore Markdown syntax and account for full-width Chinese characters.
    value = INLINE.sub(
        lambda match: next(match[index] for index in (2, 4, 5, 6) if match[index]), value
    )
    return sum(2 if unicodedata.east_asian_width(char) in ("W", "F") else 1
               for char in value)


def table_column_sizes(rows):
    weights = []
    for column in zip(*rows):
        widths = sorted(display_width(value) for value in column[1:])
        typical = widths[len(widths) * 3 // 4] if widths else 0
        weights.append(max(7, min(40, max(display_width(column[0]), typical))))
    return [CONTENT_WIDTH * weight / sum(weights) for weight in weights]


def table_alignment(column, separator):
    if separator.startswith(":"):
        return WD_ALIGN_PARAGRAPH.CENTER if separator.endswith(":") else WD_ALIGN_PARAGRAPH.LEFT
    if separator.endswith(":"):
        return WD_ALIGN_PARAGRAPH.RIGHT
    values = [value.strip("` ") for value in column[1:] if value.strip()]
    if values and all(NUMBER.fullmatch(value) or value in {"—", "–", "-", "N/A"}
                      for value in values):
        return WD_ALIGN_PARAGRAPH.CENTER
    return WD_ALIGN_PARAGRAPH.LEFT


def border(borders, edge, width):
    spec = child(borders, f"w:{edge}")
    spec.set(qn("w:val"), "single" if width else "nil")
    if width:
        spec.set(qn("w:sz"), str(width))
        spec.set(qn("w:color"), "000000")


def add_table(document, rows, separators):
    table = document.add_table(rows=len(rows), cols=len(separators))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    properties = table._tbl.tblPr
    width_property = child(properties, "w:tblW")
    width_property.set(qn("w:w"), str(round(CONTENT_WIDTH * 1440)))
    width_property.set(qn("w:type"), "dxa")
    margins = child(properties, "w:tblCellMar", "w:tblLook")
    for edge in ("top", "start", "bottom", "end"):
        margin = child(margins, f"w:{edge}")
        margin.set(qn("w:w"), "80")
        margin.set(qn("w:type"), "dxa")
    borders = child(properties, "w:tblBorders", "w:tblLayout", "w:tblCellMar")
    for edge in ("top", "bottom", "left", "right", "insideH", "insideV"):
        border(borders, edge, 8 if edge in ("top", "bottom") else 0)

    widths = table_column_sizes(rows)
    alignments = [table_alignment(column, sep)
                  for column, sep in zip(zip(*rows), separators)]
    for column, width in zip(table.columns, widths):
        column.width = Inches(width)
    for index, (row, values) in enumerate(zip(table.rows, rows)):
        row_properties = row._tr.get_or_add_trPr()
        child(row_properties, "w:cantSplit")
        if index == 0:
            child(row_properties, "w:tblHeader")
        for cell, value, width, align in zip(row.cells, values, widths, alignments):
            cell.width = Inches(width)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            paragraph = cell.paragraphs[0]
            paragraph.style = document.styles["Week7 Table Text"]
            paragraph.alignment = align
            add_inline(paragraph, value)
            if index == 0:
                paragraph.paragraph_format.keep_with_next = len(rows) > 1
                for run in paragraph.runs:
                    run.bold = True
                borders = child(cell._tc.get_or_add_tcPr(), "w:tcBorders", "w:vAlign")
                border(borders, "bottom", 6)


def add_figure(document, source_dir, caption, reference):
    reference = reference.strip()
    if reference.startswith("<") and reference.endswith(">"):
        reference = reference[1:-1]
    relative = Path(reference)
    path = (source_dir / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(source_dir) or path.suffix.lower() != ".png":
        raise ValueError(f"Figure must be a relative PNG inside the report directory: {reference}")
    if not path.is_file():
        raise ValueError(f"PNG figure does not exist: {path}")
    image = Image.from_file(str(path))
    width_inches = min(CONTENT_WIDTH, 5.45 * image.px_width / image.px_height)
    height_inches = width_inches * image.px_height / image.px_width
    paragraph = document.add_paragraph(style="Week7 Figure")
    picture = paragraph.add_run().add_picture(
        str(path), width=Inches(width_inches), height=Inches(height_inches)
    )
    picture._inline.docPr.set("descr", unescape(caption))
    if caption:
        heading_text(document, caption, "Week7 Caption")
    else:
        paragraph.paragraph_format.keep_with_next = False


def special_line(lines, index):
    line = lines[index].strip()
    return (line == PAGE_BREAK or HEADING.fullmatch(line) or FIGURE.fullmatch(line)
            or LIST_ITEM.fullmatch(lines[index]) or FENCE.fullmatch(line)
            or table_start(lines, index))


def add_list_item(document, item):
    spaces, marker, content = item.groups()
    paragraph = document.add_paragraph(style="Week7 List")
    paragraph.paragraph_format.left_indent = Inches(0.28 + min(len(spaces), 12) * 0.08)
    paragraph.paragraph_format.first_line_indent = Inches(-0.22)
    paragraph.paragraph_format.tab_stops.add_tab_stop(
        paragraph.paragraph_format.left_indent
    )
    paragraph.add_run(("•" if marker in ("-", "+", "*") else marker) + "\t")
    add_inline(paragraph, content)


def build_document(source):
    lines = source.read_text(encoding="utf-8-sig").splitlines()
    start = next((index for index, line in enumerate(lines) if line.strip()), len(lines))
    opening = HEADING.fullmatch(lines[start].strip()) if start < len(lines) else None
    if not opening or opening[1] != "#":
        raise ValueError("The Markdown report must begin with a level-one title.")

    document = new_document()
    document.core_properties.title = unescape(opening[2])
    title = heading_text(document, opening[2], "Title")
    index = start + 1
    if index < len(lines):
        subtitle = HEADING.fullmatch(lines[index].strip())
        if subtitle and subtitle[1] == "#":
            title.paragraph_format.space_after = Pt(0)
            heading_text(document, subtitle[2], "Title")
            index += 1

    while index < len(lines):
        line = lines[index].strip()
        if not line:
            index += 1
            continue
        if line == PAGE_BREAK:
            paragraph = document.add_page_break()
            paragraph.paragraph_format.space_after = Pt(0)
        elif heading := HEADING.fullmatch(line):
            style = "Heading 2" if heading[1] == "###" else "Heading 1"
            heading_text(document, heading[2], style)
        elif figure := FIGURE.fullmatch(line):
            add_figure(document, source.parent, figure[1], figure[2])
        elif item := LIST_ITEM.fullmatch(lines[index]):
            add_list_item(document, item)
        elif FENCE.fullmatch(line):
            first = index + 1
            index = first
            while index < len(lines) and lines[index].strip() != "```":
                index += 1
            if index == len(lines):
                raise ValueError(f"Unclosed code block starting on line {first}.")
            document.add_paragraph("\n".join(lines[first:index]), style="Week7 Code")
        elif table_start(lines, index):
            rows = [split_table_row(line)]
            separators = split_table_row(lines[index + 1])
            index += 2
            while index < len(lines) and "|" in lines[index] and not special_line(lines, index):
                cells = split_table_row(lines[index])
                if len(cells) != len(separators):
                    raise ValueError(f"Unexpected number of table cells on line {index + 1}.")
                rows.append(cells)
                index += 1
            add_table(document, rows, separators)
            continue
        else:
            parts = [line]
            index += 1
            while index < len(lines) and lines[index].strip() and not special_line(lines, index):
                parts.append(lines[index].strip())
                index += 1
            add_inline(document.add_paragraph(), " ".join(parts))
            continue
        index += 1
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("markdown", type=Path)
    parser.add_argument("docx", type=Path)
    arguments = parser.parse_args()
    source, output = arguments.markdown.resolve(), arguments.docx.resolve()
    if source.suffix.lower() != ".md" or output.suffix.lower() != ".docx":
        parser.error("Provide a .md input and a .docx output.")
    try:
        document = build_document(source)
        output.parent.mkdir(parents=True, exist_ok=True)
        document.save(output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(output)


if __name__ == "__main__":
    main()

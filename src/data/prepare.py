from pathlib import Path
import xml.etree.ElementTree as ET
import re


def local_name(tag: str) -> str:
    """Удаляет XML namespace из названия тега."""
    return tag.rsplit("}", 1)[-1]


def normalize_paragraph(text: str) -> str:
    """Нормализует пробельные символы внутри абзаца."""
    return re.sub(r"\s+", " ", text).strip()


def extract_fb2_text(path: str | Path) -> str:
    """Извлекает основной текст FB2, сохраняя границы абзацев."""

    tree = ET.parse(path)
    root = tree.getroot()

    bodies = [
        element
        for element in root
        if local_name(element.tag) == "body"
        and not element.get("name")
    ]

    if len(bodies) != 1:
        raise ValueError("Не удалось однозначно определить основной body")

    body = bodies[0]

    text_tags = {"p", "v", "subtitle", "text-author"}
    paragraphs = []

    for element in body.iter():
        if local_name(element.tag) not in text_tags:
            continue

        text = "".join(element.itertext())
        text = normalize_paragraph(text)

        if text:
            paragraphs.append(text)

    return "\n\n".join(paragraphs)


def save_text(text: str, path: str | Path) -> None:
    """Сохраняет текст в UTF-8."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(text, encoding="utf-8")

def remove_front_matter(text: str) -> str:

    paragraphs = text.split("\n\n")

    for i, paragraph in enumerate(paragraphs[:20]):
        if paragraph.startswith("© ООО «Издательство АСТ»"):
            return "\n\n".join(paragraphs[i + 1:])

    raise ValueError("Конец издательской информации не найден")
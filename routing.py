"""Decide per page whether to keep the Bengali adapter's output or use the base model's, and turn DocLang into Markdown.

The rules are those of the adapter's model card. The thresholds (router.json), the hashed romanized-Bengali word list and
the DocLang repair script come from the downloaded adapter repository.
"""
import hashlib
import importlib.util
import json
import re
import unicodedata
from pathlib import Path

from docling_core.transforms.deserializer.doclang import DocLangDocDeserializer
from docling_core.types.doc import ContentLayer

LATIN_WORD = re.compile(r"[A-Za-z]{2,}")
LAYERS = {ContentLayer.BODY, ContentLayer.FURNITURE}
INVALID = "invalid or unfinished output"


def parse(doclang):
    """the document, or None if the text is not valid DocLang"""
    try:
        return DocLangDocDeserializer().deserialize_str(doclang)
    except Exception:
        return None


def page_text(document):
    """all text on the page: body, page headers and footers, table cells and text inside pictures"""
    parts = []
    for item, _ in document.iterate_items(included_content_layers=LAYERS, traverse_pictures=True):
        cells = getattr(getattr(item, "data", None), "table_cells", None)
        if cells is not None:
            grid = {}
            for c in cells:
                grid.setdefault((c.start_row_offset_idx, c.start_col_offset_idx), c.text)
            parts += grid.values()
        elif getattr(item, "text", None):
            parts.append(item.text)
    return "\n".join(parts)


def bengali_share(text):
    """Bengali letters and vowel signs as a share of all letters"""
    bengali = sum("\u0980" <= ch <= "\u09ff" and unicodedata.category(ch)[0] in "LM" for ch in text)
    other = sum(ch.isalpha() and not "\u0980" <= ch <= "\u09ff" for ch in text)
    return bengali / (bengali + other) if bengali + other else 0.0


class Router:
    def __init__(self, adapter_dir):
        adapter_dir = Path(adapter_dir)
        self.limits = json.loads((adapter_dir / "router.json").read_text())
        self.lexicon = set((adapter_dir / "banglish_lexicon.sha1.txt").read_text().split())
        spec = importlib.util.spec_from_file_location("doclang_repair", adapter_dir / "doclang_repair.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.repair = module.repair

    def base_reason(self, doclang, complete):
        """None to keep the adapter's output, else why the page goes to the base model"""
        document = parse(doclang) if complete else None
        if document is None:
            return INVALID
        text = page_text(document)
        if bengali_share(text) < self.limits["bengali_min_share"]:
            return "not mostly Bengali script"
        words = [w.lower() for w in LATIN_WORD.findall(text)]
        hits = sum(hashlib.sha1(w.encode()).hexdigest() in self.lexicon for w in words)
        if hits >= self.limits["banglish_min_hits"] and hits / len(words) >= self.limits["banglish_min_ratio"]:
            return "romanized Bengali"
        return None

    def to_markdown(self, doclang):
        """(markdown, quality): 'exact', 'repaired' if the DocLang had to be fixed, or 'plain text' if it could not be"""
        for text, quality in ((doclang, "exact"), (self.repair(doclang), "repaired")):
            document = parse(text)
            if document is not None:
                return document.export_to_markdown(), quality
        text = re.sub(r"<!\[CDATA\[|\]\]>", "", doclang)
        return re.sub(r"\n{3,}", "\n\n", re.sub(r"<[^>]+>", "\n", text)).strip(), "plain text"

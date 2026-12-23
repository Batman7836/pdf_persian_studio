import base64
import html
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import markdown as md_lib
import numpy as np
import pymupdf  # PyMuPDF >= 1.24
from google import genai
from google.genai import types
from PIL import Image


# =========================================================
# 1. Regexes, Constants & Data Structures
# =========================================================

DIAGRAM_CALLOUT_RE = re.compile(
    r"^[\s\(\[\{\"'`]*([a-zA-Z]{1,2}[\'′`’]?|[0-9]{1,2}|[IVX]{1,3}|[a-zA-Z],[a-zA-Z])[\s\)\]\}\.,;:\"'`\-]*$"
)
CAPTION_RE = re.compile(r"^\s*(F[Il1i]G\.?|Figure)\s*\d+", re.IGNORECASE)
TOC_LINE_RE = re.compile(r"^(.*?)\s*(?:\.{2,}|…|\s{2,}|\|)\s*(\d{1,3}|[ivxIVX]{1,5})\s*$")
TRAILING_PAGENUM_RE = re.compile(r"^(.*\S)\s+(\d{1,3}|[ivxIVX]{1,5})$")
RUNNING_HEADER_RE = re.compile(
    r"^(\d{1,3}|[ivxIVX]{1,6})?\s*[A-Z\s\.\,\-\'\/]{4,50}\s*(\d{1,3}|[ivxIVX]{1,6})?$"
)

FIG_TAG_RE = re.compile(r"\[\[FIG:\s*([^\]]+?)\s*\]\]")
CAP_TAG_RE = re.compile(r"\[\[CAP\]\]([\s\S]*?)\[\[/CAP\]\]")
TOC_TAG_RE = re.compile(r"^\[\[TOC:\s*(\d+)\s*\|\s*([^\]]*?)\s*\]\]\s*(.+)$")
PAGE_COMMENT_RE = re.compile(r"<!--\s*PAGE\s+(\d+)\s*-->")

# Never include ( or ) here — parentheses must stay in the RTL Persian context so they mirror cleanly
LATIN_RUN_RE = re.compile(
    r"([A-Za-z][A-Za-z0-9\s\.\-,;:'′’/]*[A-Za-z0-9'′’]|[A-Za-z]['′’]?)"
)
PERSIAN_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")

FONT_MIMES = {
    ".ttf": ("font/ttf", "truetype"),
    ".otf": ("font/otf", "opentype"),
    ".woff": ("font/woff", "woff"),
    ".woff2": ("font/woff2", "woff2"),
}


@dataclass
class RawElement:
    page_num: int       # 0-based
    y0: float
    x0: float
    kind: str           # "h1" | "h2" | "p" | "toc" | "caption" | "figure"
    text: str = ""
    toc_page: str = ""
    toc_level: int = 0
    image_file: str = ""


# =========================================================
# 2. Persian Translation Prompts (Flowing Markdown)
# =========================================================

def build_persian_md_system_prompt(keep_latin_terms: bool = True) -> str:
    latin_rule = (
        "3. Preserve standard Latin anatomical terms (BNA nomenclature such as 'foramen magnum', "
        "'os sphenoidale', 'M. latissimus dorsi') in parentheses next to their Persian equivalents, "
        "and keep figure callout letters exact (e.g., 'Fig. 42, e' -> 'شکل ۴۲، e') so they match the illustrations.\n"
        if keep_latin_terms
        else "3. Translate anatomical terms into standard academic Persian while keeping diagram callout letters (a, b, c) exact.\n"
    )
    return (
        "You are an expert academic translator specializing in mammalian anatomy, translating the 1901 textbook "
        "'Anatomy of the Cat' (Reighard & Jennings) into fluent, publication-grade Persian (فارسی معیار دانشگاهی).\n\n"
        "Strict Formatting & Translation Rules:\n"
        "1. Translate all prose, headings, lists, TOC entries, and captions into natural, flowing Persian "
        "with proper half-spaces (نیم‌فاصله / ZWNJ, e.g., 'سرخرگ‌ها', 'می‌شود').\n"
        "2. Silently fix 1901 OCR typos (e.g., 'PELI/1C' -> 'PELVIC', 'FlG.' -> 'FIG.', broken words) while translating.\n"
        f"{latin_rule}"
        "4. KEEP ALL SPECIAL MARKERS EXACTLY INTACT:\n"
        "   - Keep every `[[FIG: filename.png]]` marker EXACTLY as written—never rename, translate, or delete it.\n"
        "   - Keep every `[[CAP]] ... [[/CAP]]` wrapper around translated figure captions.\n"
        "   - Keep every `[[TOC:level|page]]` prefix exact and translate ONLY the title after it.\n"
        "   - Keep Markdown headings (`#`, `##`) and `<!-- PAGE N -->` comments intact.\n"
        "5. If a sentence is still split across a `[[FIG: ...]]` marker, smoothly finish the paragraph first "
        "and place the `[[FIG: ...]]` + `[[CAP]]...[[/CAP]]` block immediately after the paragraph.\n"
        "6. Output ONLY the translated Persian Markdown—no preamble, notes, or outer code fences."
    )


def build_manual_neon_md_prompt(source_md: str, keep_latin_terms: bool = True) -> str:
    sys_prompt = build_persian_md_system_prompt(keep_latin_terms=keep_latin_terms)
    return (
        f"{sys_prompt}\n\n"
        "--- BEGIN SOURCE MARKDOWN ---\n"
        f"{source_md.strip()}\n"
        "--- END SOURCE MARKDOWN ---"
    )


# =========================================================
# 3. OpenCV Illustration Harvester (Clean Transparent Ink)
# =========================================================

def convert_scan_crop_to_clean_rgba(
    bgr_crop: np.ndarray, prose_mask_crop: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Convert yellowed scanned paper into transparent alpha while keeping crisp dark ink.
    Optionally zeroes alpha over erased multi-word prose/caption boxes so clipped English
    caption fragments never bleed onto the edges of harvested figures.
    """
    gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
    bg = cv2.GaussianBlur(gray, (51, 51), 0)
    diff = cv2.subtract(bg, gray).astype(np.float32)
    alpha = np.clip((diff - 14.0) / 82.0 * 255.0, 0, 255).astype(np.uint8)
    if prose_mask_crop is not None:
        alpha[prose_mask_crop > 0] = 0
    ink = np.clip(gray.astype(np.float32) * 0.85, 0, 255).astype(np.uint8)
    return cv2.merge([ink, ink, ink, alpha])


def harvest_figures_on_page(
    page: pymupdf.Page,
    page_num: int,
    raw_text_blocks: list,
    figures_dir: Path,
    dpi: int = 180,
    clean_paper_bg: bool = True,
    min_dim_px: int = 115,
) -> List[Tuple[float, float, str]]:
    scale = dpi / 72.0
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if float(np.mean(gray)) < 90.0:  # Skip dark covers
        return []

    bg = cv2.GaussianBlur(gray, (51, 51), 0)
    diff = cv2.subtract(bg, gray)
    ink_mask = (diff > 24).astype(np.uint8) * 255

    mx, my = int(w * 0.03), int(h * 0.03)
    ink_mask[:my, :] = 0
    ink_mask[h - my :, :] = 0
    ink_mask[:, :mx] = 0
    ink_mask[:, w - mx :] = 0

    # Track multi-word prose/caption boxes to exclude from both detection and final PNG alpha
    prose_mask = np.zeros((h, w), dtype=np.uint8)
    for b in raw_text_blocks:
        for line in b.get("lines", []):
            ltxt = "".join(s.get("text", "") for s in line.get("spans", [])).strip()
            if not ltxt or (len(ltxt) <= 4 and DIAGRAM_CALLOUT_RE.match(ltxt)):
                continue
            x0, y0, x1, y1 = line["bbox"]
            py0, py1 = max(0, int(y0 * scale) - 3), min(h, int(y1 * scale) + 3)
            px0, px1 = max(0, int(x0 * scale) - 3), min(w, int(x1 * scale) + 3)
            ink_mask[py0:py1, px0:px1] = 0
            prose_mask[py0:py1, px0:px1] = 255

    k_size = max(17, int(dpi * 0.14) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_size, k_size))
    merged = cv2.dilate(ink_mask, kernel, iterations=1)

    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < min_dim_px or bh < min_dim_px:
            continue
        if bw > w * 0.94 and bh > h * 0.94:
            continue
        density = float(np.count_nonzero(ink_mask[y : y + bh, x : x + bw])) / max(bw * bh, 1)
        if density < 0.015 or density > 0.65:
            continue
        boxes.append((x, y, bw, bh))

    boxes.sort(key=lambda r: (r[1], r[0]))
    saved: List[Tuple[float, float, str]] = []
    pad = int(dpi * 0.05)

    for idx, (x, y, bw, bh) in enumerate(boxes, start=1):
        cx0, cy0 = max(0, x - pad), max(0, y - pad)
        cx1, cy1 = min(w, x + bw + pad), min(h, y + bh + pad)
        crop = bgr[cy0:cy1, cx0:cx1]
        p_crop = prose_mask[cy0:cy1, cx0:cx1]

        fname = f"fig_p{page_num + 1:03d}_{idx:02d}.png"
        out_path = figures_dir / fname
        if clean_paper_bg:
            bgra = convert_scan_crop_to_clean_rgba(crop, prose_mask_crop=p_crop)
            cv2.imwrite(str(out_path), bgra)
        else:
            cv2.imwrite(str(out_path), crop)

        saved.append((cy0 / scale, cx0 / scale, fname))

    return saved


def rotate_figure_file(fig_path: Path, degrees_cw: int = 90) -> None:
    with Image.open(fig_path) as im:
        im.rotate(-degrees_cw, expand=True).save(fig_path)


# =========================================================
# 4. Flowing Markdown Extractor + Cross-Page Paragraph Stitcher
# =========================================================

def clean_ocr_line(raw: str) -> str:
    return re.sub(r"\s{2,}", " ", raw.replace("\ufffd", "").replace("|", " ").strip())


def clean_ocr_paragraph(lines: List[str]) -> str:
    joined = "\n".join(lines)
    joined = re.sub(r"-\s*\n\s*", "", joined)
    joined = re.sub(r"\s*\n\s*", " ", joined)
    return re.sub(r"\s{2,}", " ", joined.replace("\ufffd", "").strip())


def is_toc_page(raw_blocks: list) -> bool:
    all_lines = []
    for b in raw_blocks:
        for line in b.get("lines", []):
            t = clean_ocr_line("".join(s.get("text", "") for s in line.get("spans", [])))
            if t:
                all_lines.append(t)
    if not all_lines:
        return False
    header_hit = any(k in " ".join(all_lines[:5]).upper() for k in ("CONTENTS", "LIST OF ILLUSTRATIONS"))
    dot_hits = sum(
        1 for ln in all_lines
        if ("..." in ln or TOC_LINE_RE.match(ln) or TRAILING_PAGENUM_RE.match(ln))
    )
    return header_hit or (len(all_lines) >= 6 and dot_hits >= max(4, int(len(all_lines) * 0.45)))


def _ends_unfinished(text: str) -> bool:
    t = text.rstrip()
    if not t:
        return False
    if t.endswith("-"):
        return True
    return t[-1] not in ".!?:;\"”’)]"


def _starts_continuation(text: str) -> bool:
    t = text.lstrip()
    if not t:
        return False
    return t[0].islower()


def stitch_split_paragraphs(elements: List[RawElement]) -> List[RawElement]:
    """
    Merge paragraphs broken across page turns or interrupted by full-page/inline figures.
    Intervening figures & captions are hoisted cleanly right AFTER the completed paragraph.
    """
    stitched: List[RawElement] = []
    i = 0
    n = len(elements)

    while i < n:
        el = elements[i]
        if el.kind != "p":
            stitched.append(el)
            i += 1
            continue

        merged_text = el.text
        deferred_media: List[RawElement] = []
        j = i + 1

        while j < n and _ends_unfinished(merged_text):
            temp_media: List[RawElement] = []
            k = j
            while k < n and elements[k].kind in ("figure", "caption"):
                temp_media.append(elements[k])
                k += 1

            if k < n and elements[k].kind == "p" and (
                _starts_continuation(elements[k].text) or merged_text.rstrip().endswith("-")
            ):
                if merged_text.rstrip().endswith("-"):
                    merged_text = merged_text.rstrip()[:-1] + elements[k].text.lstrip()
                else:
                    merged_text = merged_text.rstrip() + " " + elements[k].text.lstrip()
                deferred_media.extend(temp_media)
                j = k + 1
            else:
                break

        stitched.append(RawElement(
            page_num=el.page_num, y0=el.y0, x0=el.x0, kind="p", text=merged_text
        ))
        stitched.extend(deferred_media)
        i = j

    return stitched


def extract_flowing_markdown(
    pdf_path: str,
    figures_dir: Path,
    start_page: int = 1,
    end_page: Optional[int] = None,
    skip_running_headers: bool = True,
    clean_paper_bg: bool = True,
    figure_dpi: int = 180,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Tuple[str, Dict[str, dict]]:
    doc = pymupdf.open(pdf_path)
    p_start = max(0, start_page - 1)
    p_end = min(len(doc), end_page if end_page else len(doc))

    all_elements: List[RawElement] = []
    figures_meta: Dict[str, dict] = {}

    for idx, page_num in enumerate(range(p_start, p_end), start=1):
        page = doc[page_num]
        page_rect = page.rect
        raw_blocks = [b for b in page.get_text("dict", sort=True).get("blocks", []) if b.get("type") == 0]

        page_els: List[RawElement] = []
        toc_mode = is_toc_page(raw_blocks)

        if not toc_mode:
            figs = harvest_figures_on_page(
                page, page_num, raw_blocks, figures_dir, dpi=figure_dpi, clean_paper_bg=clean_paper_bg
            )
            for fy0, fx0, fname in figs:
                figures_meta[fname] = {"page": page_num + 1, "include": True}
                page_els.append(RawElement(page_num=page_num, y0=fy0, x0=fx0, kind="figure", image_file=fname))

        if toc_mode:
            raw_toc_lines = []
            for b in raw_blocks:
                for line in b.get("lines", []):
                    lrect = pymupdf.Rect(line["bbox"])
                    txt = clean_ocr_line("".join(s.get("text", "") for s in line.get("spans", [])))
                    if not txt or re.fullmatch(r"[\d\s\.ivxIVX\|]+", txt) or txt.upper() in ("PAGE", "FIG.", "FIG"):
                        continue
                    raw_toc_lines.append((lrect, txt))

            base_x = min((r.x0 for r, _ in raw_toc_lines), default=0.0)
            for lrect, txt in raw_toc_lines:
                if lrect.y0 < page_rect.height * 0.14 and any(k in txt.upper() for k in ("CONTENTS", "ILLUSTRATIONS")):
                    page_els.append(RawElement(page_num=page_num, y0=lrect.y0, x0=lrect.x0, kind="h1", text=txt))
                    continue

                m = TOC_LINE_RE.match(txt) or TRAILING_PAGENUM_RE.match(txt)
                title = re.sub(r"\.{2,}|…", "", m.group(1) if m else txt).strip(" .-")
                pg_ref = m.group(2).strip() if m else ""
                if len(title) < 2:
                    continue
                indent = max(0.0, lrect.x0 - base_x)
                lvl = 2 if indent > 42 else (1 if indent > 18 else 0)
                page_els.append(RawElement(
                    page_num=page_num, y0=lrect.y0, x0=lrect.x0, kind="toc",
                    text=title, toc_page=pg_ref, toc_level=lvl
                ))
        else:
            for b in raw_blocks:
                brect = pymupdf.Rect(b["bbox"])
                line_strs, font_sizes = [], []
                bold_chars = total_chars = 0

                for line in b.get("lines", []):
                    ltxt = clean_ocr_line("".join(s.get("text", "") for s in line.get("spans", [])))
                    if ltxt:
                        line_strs.append(ltxt)
                    for s in line.get("spans", []):
                        stxt = s.get("text", "").strip()
                        if not stxt:
                            continue
                        font_sizes.append(s.get("size", 10.0))
                        total_chars += len(stxt)
                        if (s.get("flags", 0) & 16) or "bold" in s.get("font", "").lower():
                            bold_chars += len(stxt)

                cleaned = clean_ocr_paragraph(line_strs)
                if not cleaned or re.fullmatch(r"[\d\s\.\-ivxIVX]+", cleaned):
                    continue
                if len(cleaned) <= 4 and DIAGRAM_CALLOUT_RE.match(cleaned):
                    continue
                if not re.findall(r"[A-Za-zÀ-ÿ]{2,}", cleaned):
                    continue

                if skip_running_headers:
                    near_edge = (brect.y0 < page_rect.height * 0.085) or (brect.y0 > page_rect.height * 0.91)
                    if near_edge and len(cleaned) < 65 and RUNNING_HEADER_RE.match(cleaned):
                        continue

                med_size = float(np.median(font_sizes)) if font_sizes else 10.0
                is_bold = bold_chars > total_chars * 0.5
                is_upper = cleaned.isupper() and len(cleaned) < 90
                is_centered = abs((brect.x0 + brect.x1) / 2 - page_rect.width / 2) < page_rect.width * 0.08

                if CAPTION_RE.match(cleaned):
                    kind = "caption"
                elif (is_upper and is_centered) or (med_size >= 13.0 and len(cleaned) < 90):
                    kind = "h1"
                elif (is_upper and len(cleaned) < 85) or (is_bold and len(cleaned) < 75 and len(line_strs) <= 2):
                    kind = "h2"
                else:
                    kind = "p"

                page_els.append(RawElement(page_num=page_num, y0=brect.y0, x0=brect.x0, kind=kind, text=cleaned))

        page_els.sort(key=lambda e: (round(e.y0 / 12.0), e.x0))
        all_elements.extend(page_els)
        if progress_cb:
            progress_cb(idx, p_end - p_start)

    doc.close()
    stitched = stitch_split_paragraphs(all_elements)

    md_blocks: List[str] = []
    last_page = -1
    for el in stitched:
        if el.page_num != last_page:
            md_blocks.append(f"<!-- PAGE {el.page_num + 1} -->")
            last_page = el.page_num

        if el.kind == "figure":
            md_blocks.append(f"[[FIG: {el.image_file}]]")
        elif el.kind == "caption":
            md_blocks.append(f"[[CAP]] {el.text} [[/CAP]]")
        elif el.kind == "toc":
            md_blocks.append(f"[[TOC:{el.toc_level}|{el.toc_page}]] {el.text}")
        elif el.kind == "h1":
            md_blocks.append(f"# {el.text}")
        elif el.kind == "h2":
            md_blocks.append(f"## {el.text}")
        else:
            md_blocks.append(el.text)

    return "\n\n".join(md_blocks), figures_meta


# =========================================================
# 5. Atomic Markdown Batcher & Validator
# =========================================================

def split_markdown_into_batches(source_md: str, max_chars: int = 11000) -> List[dict]:
    """
    Split flowing Markdown into clean batches ONLY at paragraph/heading boundaries,
    keeping [[FIG:...]] tags glued to their adjacent [[CAP]]...[[/CAP]] blocks.
    """
    raw_chunks = [c.strip() for c in re.split(r"\n{2,}", source_md) if c.strip()]

    units: List[str] = []
    i = 0
    while i < len(raw_chunks):
        chunk = raw_chunks[i]
        if FIG_TAG_RE.fullmatch(chunk):
            group = [chunk]
            i += 1
            while i < len(raw_chunks) and FIG_TAG_RE.fullmatch(raw_chunks[i]):
                group.append(raw_chunks[i])
                i += 1
            if i < len(raw_chunks) and CAP_TAG_RE.fullmatch(raw_chunks[i]):
                group.append(raw_chunks[i])
                i += 1
            units.append("\n\n".join(group))
        else:
            units.append(chunk)
            i += 1

    batches: List[dict] = []
    cur_units: List[str] = []
    cur_len = 0
    cur_page = 1
    batch_start_page = 1

    def flush_batch(end_pg: int):
        b_idx = len(batches) + 1
        text = "\n\n".join(cur_units)
        batches.append({
            "index": b_idx,
            "filename": f"batch_{b_idx:03d}_p{batch_start_page:03d}-p{end_pg:03d}.md",
            "start_page": batch_start_page,
            "end_page": end_pg,
            "source_md": text,
            "figures": FIG_TAG_RE.findall(text),
        })

    for unit in units:
        pm = PAGE_COMMENT_RE.findall(unit)
        if pm:
            cur_page = int(pm[-1])
            if not cur_units:
                batch_start_page = cur_page

        heading_break = unit.startswith("# ") and cur_len > max_chars * 0.65
        if cur_units and (cur_len + len(unit) > max_chars or heading_break):
            flush_batch(cur_page)
            cur_units = []
            cur_len = 0
            batch_start_page = cur_page

        cur_units.append(unit)
        cur_len += len(unit)

    if cur_units:
        flush_batch(cur_page)

    return batches


def clean_pasted_markdown(raw_reply: str) -> str:
    txt = raw_reply.strip()
    m = re.fullmatch(r"```(?:markdown|md)?\s*\n([\s\S]*?)\n```", txt, re.IGNORECASE)
    return m.group(1).strip() if m else txt


def validate_translated_markdown(source_md: str, translated_md: str) -> dict:
    src_figs = FIG_TAG_RE.findall(source_md)
    dst_figs = FIG_TAG_RE.findall(translated_md)
    missing_figs = [f for f in src_figs if f not in dst_figs]
    extra_figs = [f for f in dst_figs if f not in src_figs]

    src_toc = len(re.findall(r"^\[\[TOC:", source_md, re.MULTILINE))
    dst_toc = len(re.findall(r"^\[\[TOC:", translated_md, re.MULTILINE))

    ratio = len(translated_md) / max(len(source_md), 1)
    return {
        "missing_figs": missing_figs,
        "extra_figs": extra_figs,
        "src_toc": src_toc,
        "dst_toc": dst_toc,
        "length_ratio": ratio,
        "possible_truncation": ratio < 0.45 and len(source_md) > 400,
    }


# =========================================================
# 6. Multi-Key Gemini API Pool (Flowing Markdown Mode)
# =========================================================

class GeminiKeyPool:
    def __init__(self, api_keys: List[str], cooldown_seconds: int = 65):
        self.keys = [k.strip() for k in api_keys if k.strip()]
        if not self.keys:
            raise ValueError("Provide at least one Gemini API key.")
        self.cooldown_seconds = cooldown_seconds
        self.cooldown_until: Dict[int, float] = {i: 0.0 for i in range(len(self.keys))}
        self._cursor = 0

    def acquire_key(self) -> Tuple[int, str]:
        while True:
            now = time.time()
            for offset in range(len(self.keys)):
                idx = (self._cursor + offset) % len(self.keys)
                if now >= self.cooldown_until[idx]:
                    self._cursor = (idx + 1) % len(self.keys)
                    return idx, self.keys[idx]
            time.sleep(max(1.0, min(self.cooldown_until.values()) - now))

    def mark_rate_limited(self, idx: int) -> None:
        self.cooldown_until[idx] = time.time() + self.cooldown_seconds


def translate_md_batch_api(
    source_md: str,
    key_pool: GeminiKeyPool,
    model_id: str,
    keep_latin_terms: bool = True,
    max_attempts: int = 6,
) -> Tuple[str, int]:
    sys_prompt = build_persian_md_system_prompt(keep_latin_terms=keep_latin_terms)
    last_err = None

    for attempt in range(max_attempts):
        k_idx, api_key = key_pool.acquire_key()
        try:
            client = genai.Client(api_key=api_key)
            resp = client.models.generate_content(
                model=model_id,
                contents=source_md,
                config=types.GenerateContentConfig(
                    system_instruction=sys_prompt,
                    temperature=0.15,
                    max_output_tokens=65536,
                ),
            )
            return clean_pasted_markdown(resp.text or ""), k_idx
        except Exception as e:
            last_err = e
            low = str(e).lower()
            if any(tok in low for tok in ("429", "resource_exhausted", "quota", "503")):
                key_pool.mark_rate_limited(k_idx)
            else:
                time.sleep(min(15, 2 ** attempt))

    raise RuntimeError(f"API batch failed after {max_attempts} attempts: {last_err}")


# =========================================================
# 7. Flowing Markdown -> Publication RTL HTML5 Compiler
# =========================================================

def _file_to_data_uri(path: Path, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def inject_bdi_into_html(fragment: str) -> str:
    """Wrap Latin BNA terms in <bdi dir='ltr'> without touching HTML tags, entities, or parentheses."""
    tokens = re.split(r"(<[^>]+>|&[A-Za-z0-9#]+;)", fragment)
    out = []
    for tok in tokens:
        if not tok:
            continue
        if (tok.startswith("<") and tok.endswith(">")) or (tok.startswith("&") and tok.endswith(";")):
            out.append(tok)
        else:
            parts = LATIN_RUN_RE.split(tok)
            rebuilt = []
            for i, p in enumerate(parts):
                if not p:
                    continue
                if i % 2 == 1 and re.search(r"[A-Za-z]", p):
                    rebuilt.append(f'<bdi dir="ltr">{p}</bdi>')
                else:
                    rebuilt.append(p)
            out.append("".join(rebuilt))
    return "".join(out)


def markdown_to_rtl_book_html(
    full_md: str,
    figures_dir: Path,
    figures_meta: Dict[str, dict],
    fonts_dir: Path,
    regular_font: Optional[str] = None,
    bold_font: Optional[str] = None,
    system_font_name: str = "B Nazanin",
    book_title: str = "کالبدشناسی گربه",
    theme: str = "vintage",
    font_size_pt: float = 13.5,
    line_height: float = 1.8,
    page_size: str = "148mm 210mm",
    inline_assets: bool = False,
) -> str:
    # 1. Always Base64-embed uploaded fonts (bypasses Chromium file:// CORS)
    #    and keep system font fallback (bypasses OTS if a legacy B Nazanin .ttf is malformed)
    font_css = ""
    sys_stack = (
        f'"{system_font_name}", "B Nazanin", "BNazanin", "B-Nazanin", Tahoma, serif'
        if system_font_name.strip()
        else "Tahoma, serif"
    )

    if regular_font and (fonts_dir / regular_font).exists():
        reg_p = fonts_dir / regular_font
        reg_mime, reg_fmt = FONT_MIMES.get(reg_p.suffix.lower(), ("font/ttf", "truetype"))
        reg_src = _file_to_data_uri(reg_p, reg_mime)

        bold_p = (fonts_dir / bold_font) if (bold_font and (fonts_dir / bold_font).exists()) else reg_p
        bold_mime, bold_fmt = FONT_MIMES.get(bold_p.suffix.lower(), ("font/ttf", "truetype"))
        bold_src = _file_to_data_uri(bold_p, bold_mime)

        font_css = (
            f'@font-face {{ font-family: "BookPersian"; src: url("{reg_src}") format("{reg_fmt}"); '
            f'font-weight: 400; font-style: normal; font-display: block; }}\n'
            f'@font-face {{ font-family: "BookPersian"; src: url("{bold_src}") format("{bold_fmt}"); '
            f'font-weight: 700; font-style: normal; font-display: block; }}\n'
        )
        family = f'"BookPersian", {sys_stack}'
    else:
        family = sys_stack

    bg_color = "#f6f0de" if theme == "vintage" else "#ffffff"
    ink_color = "#1d1a16" if theme == "vintage" else "#111111"

    # 2. Extract custom blocks (FIG, CAP, TOC) into HTML placeholders before Markdown conversion
    placeholders: Dict[str, str] = {}

    def make_placeholder(html_str: str) -> str:
        key = f"@@BOOKBLOCK{len(placeholders)}@@"
        placeholders[key] = html_str
        return key

    blocks = [b.strip() for b in re.split(r"\n{2,}", full_md) if b.strip()]
    processed_blocks: List[str] = []
    i = 0

    while i < len(blocks):
        blk = blocks[i]

        if PAGE_COMMENT_RE.fullmatch(blk):
            i += 1
            continue

        if FIG_TAG_RE.fullmatch(blk):
            fig_files = []
            while i < len(blocks) and FIG_TAG_RE.fullmatch(blocks[i]):
                fname = FIG_TAG_RE.fullmatch(blocks[i]).group(1).strip()
                if figures_meta.get(fname, {"include": True}).get("include", True):
                    fig_files.append(fname)
                i += 1

            cap_html = ""
            if i < len(blocks) and CAP_TAG_RE.fullmatch(blocks[i]):
                cap_raw = CAP_TAG_RE.fullmatch(blocks[i]).group(1).strip()
                cap_md_html = md_lib.markdown(cap_raw).removeprefix("<p>").removesuffix("</p>")
                cap_html = f"<figcaption>{cap_md_html}</figcaption>"
                i += 1

            img_tags = []
            for fname in fig_files:
                fpath = figures_dir / fname
                if fpath.exists():
                    src = _file_to_data_uri(fpath, "image/png") if inline_assets else fpath.resolve().as_uri()
                    img_tags.append(f'<img src="{src}" alt="{html.escape(fname)}"/>')

            if img_tags:
                grid_cls = "fig-pair" if len(img_tags) >= 2 else "fig-single"
                fig_html = f'<figure><div class="{grid_cls}">{"".join(img_tags)}</div>{cap_html}</figure>'
                processed_blocks.append(make_placeholder(fig_html))
            elif cap_html:
                processed_blocks.append(make_placeholder(f"<figure>{cap_html}</figure>"))
            continue

        if CAP_TAG_RE.fullmatch(blk):
            cap_raw = CAP_TAG_RE.fullmatch(blk).group(1).strip()
            cap_md_html = md_lib.markdown(cap_raw).removeprefix("<p>").removesuffix("</p>")
            processed_blocks.append(make_placeholder(f"<figcaption>{cap_md_html}</figcaption>"))
            i += 1
            continue

        if blk.startswith("[[TOC:"):
            toc_rows = []
            for ln in blk.splitlines():
                m = TOC_TAG_RE.match(ln.strip())
                if not m:
                    continue
                lvl, pg_ref, title = m.group(1), m.group(2).strip(), m.group(3).strip()
                pg_fa = pg_ref.translate(PERSIAN_DIGITS) if pg_ref else ""
                dots = '<span class="toc-dots"></span>' if pg_fa else ""
                pg_span = f'<span class="toc-page">{html.escape(pg_fa)}</span>' if pg_fa else ""
                toc_rows.append(
                    f'<div class="toc-row toc-lvl-{lvl}">'
                    f'<span class="toc-title">{html.escape(title)}</span>{dots}{pg_span}</div>'
                )
            if toc_rows:
                processed_blocks.append(make_placeholder("\n".join(toc_rows)))
            i += 1
            continue

        processed_blocks.append(blk)
        i += 1

    # 3. Render flowing Markdown and restore custom blocks
    body_html = md_lib.markdown(
        "\n\n".join(processed_blocks),
        extensions=["extra", "sane_lists"],
    )
    for key, val in placeholders.items():
        body_html = body_html.replace(f"<p>{key}</p>", val).replace(key, val)

    body_html = inject_bdi_into_html(body_html)

    css = f"""
    {font_css}
    @page {{
        size: {page_size};
        margin: 18mm 16mm 18mm 16mm;
        background: {bg_color};
        @top-center {{
            content: "{html.escape(book_title)}";
            font-family: {family};
            font-size: 9pt;
            color: #6b6254;
        }}
        @bottom-center {{
            content: counter(page, persian);
            font-family: {family};
            font-size: 10pt;
            color: #4a4339;
        }}
    }}
    * {{ box-sizing: border-box; }}
    html, body {{
        margin: 0;
        padding: 0;
        width: 100%;
        background: {bg_color};
        color: {ink_color};
        font-family: {family};
        font-size: {font_size_pt}pt;
        line-height: {line_height};
        direction: ltr; /* Keeps Chromium @page margins symmetric */
        text-rendering: optimizeLegibility;
    }}
    .book-wrapper {{
        direction: rtl;
        width: 100%;
        max-width: 152mm;
        margin: 0 auto;
        padding: 8mm 5mm;
        overflow-x: hidden;
    }}
    @media print {{
        .book-wrapper {{
            width: 100%;
            max-width: 100%;
            margin: 0;
            padding: 0;
            overflow-x: hidden;
        }}
    }}
    h1 {{
        font-size: 1.45em;
        font-weight: 700;
        text-align: center;
        margin: 1.5em 0 0.8em;
        break-after: avoid;
        border-bottom: 1px solid rgba(60, 50, 35, 0.25);
        padding-bottom: 0.3em;
    }}
    h2 {{
        font-size: 1.15em;
        font-weight: 700;
        text-align: right;
        margin: 1.2em 0 0.45em;
        break-after: avoid;
    }}
    h3 {{
        font-size: 1.05em;
        font-weight: 700;
        margin: 0.9em 0 0.35em;
        break-after: avoid;
    }}
    p {{
        margin: 0 0 0.72em;
        text-align: justify;
        text-justify: inter-word;
        orphans: 3;
        widows: 3;
    }}
    ul, ol {{
        margin: 0.4em 0 0.8em;
        padding-right: 1.5em;
    }}
    bdi[dir="ltr"] {{
        font-family: "Times New Roman", "Liberation Serif", Georgia, serif;
        direction: ltr;
        unicode-bidi: isolate;
        font-size: 0.85em;
        font-style: italic;
        padding: 0 2px;
    }}
    .toc-row {{
        display: flex;
        align-items: baseline;
        gap: 6pt;
        margin: 2.5pt 0;
        font-size: 0.94em;
        line-height: 1.55;
    }}
    .toc-lvl-0 {{ font-weight: 700; padding-right: 0; margin-top: 6pt; }}
    .toc-lvl-1 {{ padding-right: 14pt; }}
    .toc-lvl-2 {{ padding-right: 28pt; font-size: 0.9em; }}
    .toc-dots {{
        flex: 1;
        border-bottom: 1px dotted rgba(60, 50, 35, 0.55);
        margin: 0 4pt;
    }}
    .toc-page {{ white-space: nowrap; font-variant-numeric: tabular-nums; }}
    figure {{
        margin: 13pt auto 15pt;
        padding: 0;
        width: 100%;
        text-align: center;
        break-inside: avoid;
        page-break-inside: avoid;
    }}
    .fig-single img {{
        display: block;
        margin: 0 auto;
        max-width: 92%;
        max-height: 138mm;
        width: auto;
        height: auto;
        mix-blend-mode: multiply;
    }}
    .fig-pair {{
        display: flex;
        justify-content: center;
        align-items: center;
        gap: 8pt;
        flex-wrap: wrap;
        width: 100%;
    }}
    .fig-pair img {{
        max-width: 46%;
        max-height: 90mm;
        width: auto;
        height: auto;
        object-fit: contain;
        mix-blend-mode: multiply;
    }}
    figcaption {{
        margin-top: 6pt;
        font-size: 0.88em;
        line-height: 1.55;
        text-align: right;
        color: #2f2a22;
        padding: 0 4pt;
    }}
    """

    return (
        "<!DOCTYPE html>\n"
        '<html lang="fa" dir="ltr">\n'
        "<head>\n"
        '<meta charset="utf-8"/>\n'
        f"<title>{html.escape(book_title)}</title>\n"
        f"<style>{css}</style>\n"
        "</head>\n"
        f'<body><div class="book-wrapper" dir="rtl">\n{body_html}\n</div></body>\n'
        "</html>"
    )
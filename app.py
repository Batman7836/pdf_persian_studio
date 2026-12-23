import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Dict, List

import streamlit as st
import streamlit.components.v1 as components

from core import (
    GeminiKeyPool,
    build_manual_neon_md_prompt,
    clean_pasted_markdown,
    extract_flowing_markdown,
    markdown_to_rtl_book_html,
    rotate_figure_file,
    split_markdown_into_batches,
    translate_md_batch_api,
    validate_translated_markdown,
)

st.set_page_config(page_title="Persian Book Studio (Flowing Markdown)", layout="wide")

WORKSPACE = Path("./workspace")
FONTS_DIR = WORKSPACE / "fonts"
FIGURES_DIR = WORKSPACE / "figures"
SRC_BATCHES_DIR = WORKSPACE / "source_batches"
TR_BATCHES_DIR = WORKSPACE / "translated_batches"
SOURCE_MD_FILE = WORKSPACE / "source_book.md"
FIG_META_FILE = WORKSPACE / "figures_meta.json"
BATCH_INDEX_FILE = WORKSPACE / "batches_index.json"
META_FILE = WORKSPACE / "meta.json"

for d in (WORKSPACE, FONTS_DIR, FIGURES_DIR, SRC_BATCHES_DIR, TR_BATCHES_DIR):
    d.mkdir(parents=True, exist_ok=True)


# -----------------------------
# Workspace Helpers
# -----------------------------

def load_json(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def save_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def get_translated_path(batch_filename: str) -> Path:
    return TR_BATCHES_DIR / batch_filename


batches_index: List[dict] = load_json(BATCH_INDEX_FILE, [])
figures_meta: Dict[str, dict] = load_json(FIG_META_FILE, {})
meta: dict = load_json(META_FILE, {})

done_batches = sum(1 for b in batches_index if get_translated_path(b["filename"]).exists())
pct = (done_batches / len(batches_index) * 100) if batches_index else 0.0

st.title("Persian Book Studio — Flowing Markdown + Chromium RTL")

with st.sidebar:
    st.header("Book Progress")
    st.metric("Markdown Batches", len(batches_index))
    st.metric("Translated Batches", f"{done_batches} ({pct:.1f}%)")
    st.metric("Active Illustrations", sum(1 for v in figures_meta.values() if v.get("include", True)))

    st.divider()
    st.header("Persian Fonts")
    st.caption("Upload B Nazanin / Vazirmatn (.ttf, .otf, .woff, .woff2) or use an OS-installed font in Tab 5.")
    up_fonts = st.file_uploader(
        "Upload font files",
        type=["ttf", "otf", "woff", "woff2"],
        accept_multiple_files=True,
    )
    if up_fonts:
        for uf in up_fonts:
            (FONTS_DIR / uf.name).write_bytes(uf.read())
        st.success(f"Saved {len(up_fonts)} font(s).")

    available_fonts = sorted([
        p.name for p in FONTS_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in {".ttf", ".otf", ".woff", ".woff2"}
    ])
    if available_fonts:
        st.write("Uploaded:", ", ".join(available_fonts))
    else:
        st.info("No uploaded fonts yet (system font fallback like 'B Nazanin' still works if installed on your OS).")


t1, t2, t3, t4, t5 = st.tabs([
    "1. Extract & Stitch (.md)",
    "2. Figure Gallery",
    "3. Manual Mode (Gemini Neon .md)",
    "4. Auto API (Multi-Key)",
    "5. Live Preview & Build PDF",
])


# === TAB 1: EXTRACT FLOWING MARKDOWN ===
with t1:
    st.subheader("Step 1: Stitch Flowing Markdown & Harvest 1901 Illustrations")
    c1, c2 = st.columns([2, 1])

    with c1:
        pdf_path = st.text_input(
            "Local PDF Path",
            value=meta.get("pdf_path", "Anatomy_of_the_cat_(IA_anatomyofcat00reig).pdf"),
        )
        up_pdf = st.file_uploader("Or upload PDF", type=["pdf"])
        if up_pdf is not None:
            saved = WORKSPACE / up_pdf.name
            saved.write_bytes(up_pdf.read())
            pdf_path = str(saved)
            st.info(f"Saved to {pdf_path}")

    with c2:
        start_pg = st.number_input("Start Page (1-based)", min_value=1, value=1)
        end_pg = st.number_input("End Page (0 = all)", min_value=0, value=0)
        fig_dpi = st.select_slider("Illustration DPI", options=[150, 180, 220, 300], value=180)
        clean_bg = st.checkbox("Transparent paper cleanup", value=True)
        skip_hdr = st.checkbox("Strip old running headers", value=True)

    max_chars = st.slider("Target chars per Markdown batch (~5-8 pages)", 5000, 25000, 11000, step=1000)

    if st.button("Extract Stitched Markdown & Harvest Figures", type="primary"):
        if not Path(pdf_path).exists():
            st.error(f"PDF not found: {pdf_path}")
        else:
            pbar = st.progress(0.0, text="Reading pages, stitching paragraphs & harvesting figures...")
            full_md, fig_meta = extract_flowing_markdown(
                pdf_path=pdf_path,
                figures_dir=FIGURES_DIR,
                start_page=int(start_pg),
                end_page=int(end_pg) if end_pg > 0 else None,
                skip_running_headers=skip_hdr,
                clean_paper_bg=clean_bg,
                figure_dpi=int(fig_dpi),
                progress_cb=lambda c, t: pbar.progress(c / max(t, 1), text=f"Processed {c}/{t} pages..."),
            )
            SOURCE_MD_FILE.write_text(full_md, encoding="utf-8")
            save_json(FIG_META_FILE, fig_meta)

            for old in SRC_BATCHES_DIR.glob("*.md"):
                old.unlink()

            batches = split_markdown_into_batches(full_md, max_chars=max_chars)
            index_records = []
            for b in batches:
                (SRC_BATCHES_DIR / b["filename"]).write_text(b["source_md"], encoding="utf-8")
                index_records.append({
                    "index": b["index"],
                    "filename": b["filename"],
                    "start_page": b["start_page"],
                    "end_page": b["end_page"],
                    "chars": len(b["source_md"]),
                    "figures": b["figures"],
                })

            save_json(BATCH_INDEX_FILE, index_records)
            meta.update({"pdf_path": pdf_path, "max_chars": max_chars})
            save_json(META_FILE, meta)
            pbar.empty()
            st.success(f"Created {len(index_records)} clean Markdown batches and harvested {len(fig_meta)} illustrations!")
            st.rerun()

    if batches_index:
        st.info(
            f"Ready: **{len(batches_index)} `.md` batches** | "
            f"Total chars: {sum(b['chars'] for b in batches_index):,} | "
            f"Figures: {len(figures_meta)}"
        )
        if st.button("Download All Source .md Batches (.zip for Gemini Neon)"):
            zbuf = io.BytesIO()
            with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as zf:
                for b in batches_index:
                    p = SRC_BATCHES_DIR / b["filename"]
                    if p.exists():
                        zf.write(p, arcname=b["filename"])
                zf.writestr("PROMPT_FOR_GEMINI_NEON.txt", build_manual_neon_md_prompt("ATTACH_OR_PASTE_BATCH_MD_HERE"))
            st.download_button(
                "Save markdown_batches.zip",
                data=zbuf.getvalue(),
                file_name="markdown_batches.zip",
                mime="application/zip",
            )


# === TAB 2: FIGURE GALLERY ===
with t2:
    st.subheader("Step 2: Curate Harvested Illustrations")
    st.caption("Uncheck library stamps (e.g., Woods Hole seals) and rotate sideways plates (e.g., Fig. 1 Skeleton).")

    fig_names = sorted(figures_meta.keys())
    if not fig_names:
        st.info("No illustrations harvested yet.")
    else:
        per_page = 12
        total_gpages = max(1, (len(fig_names) + per_page - 1) // per_page)
        gpage = st.number_input("Gallery Page", min_value=1, max_value=total_gpages, value=1)
        slice_names = fig_names[(gpage - 1) * per_page : gpage * per_page]

        changed = False
        cols = st.columns(3)
        for idx, fname in enumerate(slice_names):
            info = figures_meta[fname]
            fpath = FIGURES_DIR / fname
            with cols[idx % 3]:
                st.markdown(f"**Page {info['page']}** — `{fname}`")
                if fpath.exists():
                    st.image(str(fpath), width="stretch")
                c_inc, c_rot = st.columns(2)
                with c_inc:
                    new_inc = st.checkbox("Include", value=info.get("include", True), key=f"inc_{fname}")
                    if new_inc != info.get("include", True):
                        figures_meta[fname]["include"] = new_inc
                        changed = True
                with c_rot:
                    if st.button("Rotate 90° ↻", key=f"rot_{fname}"):
                        if fpath.exists():
                            rotate_figure_file(fpath, 90)
                            st.rerun()

        if changed:
            save_json(FIG_META_FILE, figures_meta)
            st.toast("Saved illustration settings.")


# === TAB 3: MANUAL MODE (GEMINI NEON MARKDOWN) ===
with t3:
    st.subheader("Step 3A: Translate Flowing Markdown with Gemini Neon")
    if not batches_index:
        st.warning("Run extraction in Tab 1 first.")
    else:
        keep_latin = st.checkbox("Keep Latin BNA anatomical terms alongside Persian", value=True, key="m_latin")

        labels = []
        for b in batches_index:
            done = get_translated_path(b["filename"]).exists()
            icon = "✅" if done else "⬜"
            labels.append(
                f"{icon} Batch {b['index']:03d} | pp. {b['start_page']}–{b['end_page']} | "
                f"{b['chars']:,} chars | {len(b['figures'])} fig(s)"
            )

        sel = st.selectbox("Select Batch", range(len(batches_index)), format_func=lambda i: labels[i])
        cur_b = batches_index[sel]
        src_md = (SRC_BATCHES_DIR / cur_b["filename"]).read_text(encoding="utf-8")
        tr_path = get_translated_path(cur_b["filename"])
        existing_tr = tr_path.read_text(encoding="utf-8") if tr_path.exists() else ""

        left, right = st.columns(2)
        with left:
            st.markdown("#### 1. Give this to Gemini Neon")
            st.download_button(
                f"Download {cur_b['filename']}",
                data=src_md.encode("utf-8"),
                file_name=cur_b["filename"],
                mime="text/markdown",
            )
            full_prompt = build_manual_neon_md_prompt(src_md, keep_latin_terms=keep_latin)
            st.text_area("Complete Prompt + Flowing Markdown (copy into Gemini Neon)", value=full_prompt, height=380)

        with right:
            st.markdown("#### 2. Paste or Upload Gemini Neon's Persian Markdown")
            up_md = st.file_uploader("Upload translated .md / .txt", type=["md", "txt"], key=f"up_{sel}")
            pasted = st.text_area(
                "Persian Markdown (you can also hand-edit or reposition [[FIG:...]] tags here)",
                value=existing_tr,
                height=310,
                key=f"paste_{sel}",
            )

            if st.button("Validate & Save Persian Batch", type="primary"):
                raw = up_md.read().decode("utf-8") if up_md else pasted
                cleaned = clean_pasted_markdown(raw)
                if not cleaned:
                    st.error("Paste or upload Gemini Neon's reply first.")
                else:
                    report = validate_translated_markdown(src_md, cleaned)
                    tr_path.write_text(cleaned, encoding="utf-8")

                    if not report["missing_figs"] and not report["possible_truncation"]:
                        st.success(
                            f"Saved `{cur_b['filename']}`! All {len(cur_b['figures'])} figure anchor(s) preserved "
                            f"(length ratio: {report['length_ratio']:.2f}x)."
                        )
                    else:
                        if report["missing_figs"]:
                            st.warning(f"Saved, but these figure anchors were missing: {report['missing_figs']}")
                        if report["possible_truncation"]:
                            st.warning(
                                f"Saved, but translation looks unusually short ({report['length_ratio']:.2f}x of source)—"
                                "check that Gemini Neon didn't truncate the end."
                            )
                    st.rerun()


# === TAB 4: AUTO API (MULTI-KEY MARKDOWN) ===
with t4:
    st.subheader("Step 3B: Automated Flowing Markdown Translation (Multi-Key Pool)")
    if not batches_index:
        st.warning("Run extraction in Tab 1 first.")
    else:
        keys_raw = st.text_area("Gemini API Keys (one per line)", height=110, placeholder="AIzaSy...\nAIzaSy...")
        c1, c2, c3 = st.columns(3)
        with c1:
            model_id = st.text_input("Gemini API Model ID", value="gemini-2.5-flash")
        with c2:
            cooldown_s = st.number_input("429 Cooldown per key (sec)", min_value=10, value=65)
        with c3:
            keep_latin_api = st.checkbox("Keep Latin BNA terms", value=True, key="a_latin")

        pending = [b for b in batches_index if not get_translated_path(b["filename"]).exists()]
        st.write(f"Remaining untranslated batches: **{len(pending)} / {len(batches_index)}**")

        if st.button("Start / Resume Auto Translation", type="primary"):
            keys = [k.strip() for k in keys_raw.splitlines() if k.strip()]
            if not keys:
                st.error("Enter at least one API key.")
            else:
                pool = GeminiKeyPool(keys, cooldown_seconds=int(cooldown_s))
                pbar = st.progress(0.0)
                log_box = st.empty()
                logs = []

                for step, b in enumerate(pending, start=1):
                    src_md = (SRC_BATCHES_DIR / b["filename"]).read_text(encoding="utf-8")
                    try:
                        tr_md, kidx = translate_md_batch_api(src_md, pool, model_id.strip(), keep_latin_api)
                        rep = validate_translated_markdown(src_md, tr_md)
                        get_translated_path(b["filename"]).write_text(tr_md, encoding="utf-8")
                        warn = f" ⚠️ missing figs: {rep['missing_figs']}" if rep["missing_figs"] else ""
                        logs.append(f"✅ Batch {b['index']:03d} via Key #{kidx+1} ({rep['length_ratio']:.2f}x){warn}")
                    except Exception as e:
                        logs.append(f"❌ Batch {b['index']:03d}: {e}")
                    pbar.progress(step / max(len(pending), 1))
                    log_box.code("\n".join(logs[-12:]))

                st.success("Auto-translation run complete!")


# === TAB 5: LIVE PREVIEW & BUILD PDF ===
with t5:
    st.subheader("Step 4: Live RTL Book Preview & Build Publication PDF")
    if not batches_index:
        st.warning("Run extraction in Tab 1 first.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            reg_font = st.selectbox("Uploaded Regular Font", ["(Use System Font Below)"] + available_fonts)
            bold_font = st.selectbox("Uploaded Bold Font", ["(Same as Regular)"] + available_fonts)
            sys_font = st.text_input("System Font Name (OS-installed)", value="B Nazanin")
        with c2:
            theme = st.selectbox(
                "Paper Style", ["vintage", "white"],
                format_func=lambda x: "Vintage Cream (1901)" if x == "vintage" else "Clean White",
            )
            page_size = st.selectbox("Book Page Size", ["148mm 210mm", "170mm 240mm", "A4"], index=0)
        with c3:
            font_pt = st.slider("Font Size (pt)", 9.0, 16.0, 13.5, 0.5)
            line_h = st.slider("Line Height", 1.45, 2.20, 1.80, 0.05)
        with c4:
            book_title = st.text_input("Persian Running Header", value="کالبدشناسی گربه")
            fallback_src = st.checkbox("Include untranslated batches as English fallback", value=False)

        reg_file = None if reg_font == "(Use System Font Below)" else reg_font
        bold_file = None if bold_font == "(Same as Regular)" else bold_font

        st.markdown("#### Live Browser RTL Preview")
        prev_idx = st.selectbox(
            "Preview Batch",
            range(len(batches_index)),
            format_func=lambda i: (
                f"{'✅' if get_translated_path(batches_index[i]['filename']).exists() else '⬜'} "
                f"Batch {batches_index[i]['index']:03d} (pp. {batches_index[i]['start_page']}–{batches_index[i]['end_page']})"
            ),
        )

        if st.button("Render Live Preview"):
            b = batches_index[prev_idx]
            tr_p = get_translated_path(b["filename"])
            md_to_show = tr_p.read_text(encoding="utf-8") if tr_p.exists() else (SRC_BATCHES_DIR / b["filename"]).read_text(encoding="utf-8")
            prev_html = markdown_to_rtl_book_html(
                full_md=md_to_show,
                figures_dir=FIGURES_DIR,
                figures_meta=figures_meta,
                fonts_dir=FONTS_DIR,
                regular_font=reg_file,
                bold_font=bold_file,
                system_font_name=sys_font,
                book_title=book_title,
                theme=theme,
                font_size_pt=font_pt,
                line_height=line_h,
                page_size=page_size,
                inline_assets=True,
            )
            components.html(prev_html, height=720, scrolling=True)

        st.divider()
        out_pdf_name = st.text_input("Output PDF Filename", value="Anatomy_of_the_Cat_Persian.pdf")

        if st.button("Assemble Flowing Book & Build Persian PDF", type="primary"):
            assembled_parts = []
            for b in batches_index:
                tr_p = get_translated_path(b["filename"])
                if tr_p.exists():
                    assembled_parts.append(tr_p.read_text(encoding="utf-8"))
                elif fallback_src:
                    assembled_parts.append((SRC_BATCHES_DIR / b["filename"]).read_text(encoding="utf-8"))

            if not assembled_parts:
                st.error("Translate at least one batch (or enable English fallback) before building.")
            else:
                merged_md = "\n\n".join(assembled_parts)
                (WORKSPACE / "translated_book_full.md").write_text(merged_md, encoding="utf-8")

                html_out = WORKSPACE / "book_build.html"
                pdf_out = WORKSPACE / out_pdf_name

                with st.spinner("Compiling flowing Persian HTML5 book..."):
                    full_html = markdown_to_rtl_book_html(
                        full_md=merged_md,
                        figures_dir=FIGURES_DIR,
                        figures_meta=figures_meta,
                        fonts_dir=FONTS_DIR,
                        regular_font=reg_file,
                        bold_font=bold_file,
                        system_font_name=sys_font,
                        book_title=book_title,
                        theme=theme,
                        font_size_pt=font_pt,
                        line_height=line_h,
                        page_size=page_size,
                        inline_assets=False,
                    )
                    html_out.write_text(full_html, encoding="utf-8")

                with st.spinner("Rendering RTL PDF via Headless Chromium..."):
                    proc = subprocess.run(
                        [sys.executable, "render_pdf.py", str(html_out), str(pdf_out)],
                        capture_output=True,
                        text=True,
                    )
                    if proc.returncode != 0:
                        st.error(f"Playwright render failed:\n{proc.stderr}")
                    else:
                        st.success(f"Built publication Persian PDF: `{pdf_out}`")
                        if proc.stdout.strip():
                            st.code(proc.stdout.strip())
                        with open(pdf_out, "rb") as f:
                            st.download_button(
                                "Download Persian PDF",
                                data=f,
                                file_name=out_pdf_name,
                                mime="application/pdf",
                            )
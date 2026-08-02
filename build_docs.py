#!/usr/bin/env python3
"""把《给人看的-知识学习储备型人才》的 Markdown 源稿构建为 Word 和 PDF。

Markdown 源稿是唯一事实来源；本脚本负责派生 .docx 与 .pdf。

流水线：
    Markdown --(pandoc + 中文 reference.docx)--> DOCX
    Markdown --(pandoc + HTML/CSS + WeasyPrint)--> PDF

依赖：
    pip install pypandoc-binary weasyprint

用法：
    python3 build_docs.py            # 构建全部
    python3 build_docs.py --clean    # 先清空输出目录再构建
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

try:
    import pypandoc
except ImportError:
    sys.exit("缺少依赖：pip install pypandoc-binary weasyprint")

ROOT = Path(__file__).resolve().parent
COURSE_DIR = ROOT / "给人看的-知识学习储备型人才"
SRC_DIR = COURSE_DIR / "01-Markdown源稿"
DOCX_DIR = COURSE_DIR / "02-Word版本"
PDF_DIR = COURSE_DIR / "03-PDF版本"
BUILD_DIR = ROOT / ".build"

COMBINED_STEM = "09-完整学习手册-合订本"
COMBINED_TITLE = "机器学习零基础完整学习手册（合订本）"

# DOCX 里使用的中文字体名。选用 Windows/macOS 常见字体，
# 保证用户打开 Word 时显示正常；Linux 上构建 PDF 时由 fontconfig 回退。
DOCX_CJK_FONT = "Microsoft YaHei"

# PDF 用的字体栈，按可用性依次回退。
PDF_FONT_STACK = (
    '"Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", '
    '"Source Han Sans SC", "WenQuanYi Zen Hei", "SimHei", sans-serif'
)
PDF_MONO_STACK = (
    '"Cascadia Mono", "Consolas", "DejaVu Sans Mono", '
    '"WenQuanYi Zen Hei Mono", monospace'
)

PDF_CSS = f"""
@page {{
    size: A4;
    margin: 20mm 17mm 18mm 17mm;
    @bottom-center {{
        content: counter(page);
        font-family: {PDF_FONT_STACK};
        font-size: 8.5pt;
        color: #8a8f98;
    }}
}}

body {{
    font-family: {PDF_FONT_STACK};
    font-size: 10.5pt;
    line-height: 1.75;
    color: #1f2328;
}}

h1 {{
    font-size: 19pt;
    color: #0d3b66;
    border-bottom: 2.5pt solid #0d3b66;
    padding-bottom: 5pt;
    margin: 22pt 0 13pt;
    page-break-after: avoid;
    page-break-before: auto;
}}
h1.title {{
    border: none;
    font-size: 25pt;
    text-align: center;
    margin-top: 55pt;
    margin-bottom: 8pt;
    page-break-after: avoid;
}}
p.subtitle {{
    text-align: center;
    font-size: 13pt;
    color: #4a5058;
    margin-bottom: 30pt;
}}
p.author, p.date {{
    text-align: center;
    font-size: 10pt;
    color: #6a7078;
    margin: 2pt 0;
}}

h2 {{
    font-size: 15pt;
    color: #14548c;
    border-left: 4pt solid #14548c;
    padding-left: 8pt;
    margin: 19pt 0 10pt;
    page-break-after: avoid;
}}
h3 {{
    font-size: 12.5pt;
    color: #1f2328;
    margin: 15pt 0 8pt;
    page-break-after: avoid;
}}
h4 {{
    font-size: 11pt;
    color: #3a4048;
    margin: 12pt 0 6pt;
    page-break-after: avoid;
}}

p {{ margin: 7pt 0; text-align: justify; }}
ul, ol {{ margin: 7pt 0 7pt 0; padding-left: 20pt; }}
li {{ margin: 3.5pt 0; }}

strong {{ color: #0d3b66; }}

a {{ color: #14548c; text-decoration: none; }}

table {{
    border-collapse: collapse;
    width: 100%;
    margin: 11pt 0;
    font-size: 9pt;
    page-break-inside: avoid;
}}
th {{
    background: #0d3b66;
    color: #ffffff;
    font-weight: 600;
    text-align: left;
    padding: 5pt 7pt;
    border: 0.6pt solid #0d3b66;
}}
td {{
    padding: 4.5pt 7pt;
    border: 0.6pt solid #c8ccd2;
    vertical-align: top;
}}
tbody tr:nth-child(even) {{ background: #f4f6f9; }}

pre {{
    background: #f6f8fa;
    border: 0.6pt solid #d5dae0;
    border-left: 3pt solid #14548c;
    border-radius: 3pt;
    padding: 8pt 10pt;
    margin: 10pt 0;
    font-family: {PDF_MONO_STACK};
    font-size: 8.2pt;
    line-height: 1.5;
    white-space: pre-wrap;
    word-wrap: break-word;
    page-break-inside: avoid;
}}
code {{
    font-family: {PDF_MONO_STACK};
    font-size: 8.8pt;
    background: #eef1f5;
    padding: 0.8pt 3pt;
    border-radius: 2.5pt;
}}
pre code {{ background: none; padding: 0; font-size: 8.2pt; }}

blockquote {{
    border-left: 3pt solid #b0b8c2;
    background: #fafbfc;
    margin: 10pt 0;
    padding: 6pt 12pt;
    color: #40464e;
}}

hr {{ border: none; border-top: 0.6pt solid #d5dae0; margin: 16pt 0; }}

#TOC {{
    page-break-after: always;
    background: #fafbfc;
    border: 0.6pt solid #d5dae0;
    border-radius: 4pt;
    padding: 12pt 16pt;
    font-size: 9.5pt;
}}
#TOC::before {{
    content: "目　录";
    display: block;
    font-size: 15pt;
    font-weight: 700;
    color: #0d3b66;
    margin-bottom: 8pt;
}}
#TOC ul {{ list-style: none; padding-left: 12pt; margin: 3pt 0; }}
#TOC > ul {{ padding-left: 0; }}
#TOC a {{ color: #1f2328; }}
"""


def log(msg: str) -> None:
    print(msg, flush=True)


def build_reference_docx(dest: Path) -> Path:
    """基于 pandoc 默认模板生成一份设置了中文字体的 reference.docx。"""
    pandoc = pypandoc.get_pandoc_path()
    work = Path(tempfile.mkdtemp(prefix="refdocx-"))
    default = work / "default.docx"

    import subprocess

    with open(default, "wb") as fh:
        subprocess.run(
            [pandoc, "--print-default-data-file", "reference.docx"],
            stdout=fh,
            check=True,
        )

    extracted = work / "x"
    extracted.mkdir()
    with zipfile.ZipFile(default) as zf:
        zf.extractall(extracted)

    # 主题决定了正文/标题字体，改这里比逐个改样式更彻底。
    theme = extracted / "word" / "theme" / "theme1.xml"
    xml = theme.read_text(encoding="utf-8")

    def set_font(text: str, tag: str, latin: str, ea: str) -> str:
        def repl(m: re.Match) -> str:
            block = m.group(0)
            block = re.sub(r'<a:latin typeface="[^"]*"', f'<a:latin typeface="{latin}"', block, count=1)
            block = re.sub(r'<a:ea typeface="[^"]*"', f'<a:ea typeface="{ea}"', block, count=1)
            return block

        return re.sub(rf"<a:{tag}>.*?</a:{tag}>", repl, text, flags=re.S)

    xml = set_font(xml, "majorFont", "Calibri Light", DOCX_CJK_FONT)
    xml = set_font(xml, "minorFont", "Calibri", DOCX_CJK_FONT)
    theme.write_text(xml, encoding="utf-8")

    # 等宽样式补一个东亚字体，避免代码块里的中文注释走默认回退。
    styles = extracted / "word" / "styles.xml"
    s = styles.read_text(encoding="utf-8")
    s = s.replace(
        '<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" />',
        f'<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:eastAsia="{DOCX_CJK_FONT}" />',
    )
    styles.write_text(s, encoding="utf-8")

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        dest.unlink()
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(extracted.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(extracted))

    shutil.rmtree(work, ignore_errors=True)
    return dest


def strip_front_matter(text: str) -> tuple[dict, str]:
    """拆出 YAML front matter 与正文。"""
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end == -1:
        return {}, text
    raw = text[3:end]
    body = text[end + 4 :].lstrip("\n")
    meta = {}
    for line in raw.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip().strip('"')
    return meta, body


def make_combined(sources: list[Path], dest: Path) -> Path:
    """把各分册拼成一本合订本。"""
    parts = [
        "---",
        f'title: "{COMBINED_TITLE}"',
        'subtitle: "《知识学习储备型人才》系列 · 00–08 合订"',
        'author: "学习规划文档"',
        'date: "2026-08"',
        "lang: zh-CN",
        "---",
        "",
    ]
    for i, src in enumerate(sources):
        meta, body = strip_front_matter(src.read_text(encoding="utf-8"))
        title = meta.get("title", src.stem)
        parts.append("\n\\newpage\n" if i else "")
        parts.append(f"# 第 {i:02d} 册　{title}\n")
        # 整体降一级，让分册标题成为顶层结构。
        body = re.sub(r"^(#{1,5}) ", r"#\1 ", body, flags=re.M)
        parts.append(body)
        parts.append("\n")

    dest.write_text("\n".join(parts), encoding="utf-8")
    return dest


def to_docx(src: Path, dest: Path, reference: Path) -> None:
    pypandoc.convert_file(
        str(src),
        "docx",
        outputfile=str(dest),
        extra_args=[
            f"--reference-doc={reference}",
            "--toc",
            "--toc-depth=3",
            "--standalone",
            "--wrap=preserve",
            "-f",
            "markdown+east_asian_line_breaks",
        ],
    )


def to_pdf(src: Path, dest: Path, css: Path) -> None:
    pypandoc.convert_file(
        str(src),
        "pdf",
        outputfile=str(dest),
        extra_args=[
            "--pdf-engine=weasyprint",
            f"--css={css}",
            "--toc",
            "--toc-depth=3",
            "--standalone",
            "--wrap=preserve",
            "-f",
            "markdown+east_asian_line_breaks",
        ],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="构建 Word 与 PDF 文档")
    parser.add_argument("--clean", action="store_true", help="构建前清空输出目录")
    args = parser.parse_args()

    if not SRC_DIR.is_dir():
        sys.exit(f"找不到源稿目录: {SRC_DIR}")

    if args.clean:
        for d in (DOCX_DIR, PDF_DIR):
            if d.exists():
                shutil.rmtree(d)

    for d in (DOCX_DIR, PDF_DIR, BUILD_DIR):
        d.mkdir(parents=True, exist_ok=True)

    log("→ 生成中文 reference.docx 模板")
    reference = build_reference_docx(BUILD_DIR / "reference-zh.docx")

    css = BUILD_DIR / "pdf-style.css"
    css.write_text(PDF_CSS, encoding="utf-8")

    chapters = sorted(p for p in SRC_DIR.glob("*.md") if not p.stem.startswith("09-"))
    log(f"→ 发现 {len(chapters)} 份分册源稿")

    log(f"→ 生成合订本 {COMBINED_STEM}.md")
    combined = make_combined(chapters, SRC_DIR / f"{COMBINED_STEM}.md")

    failures: list[str] = []
    for src in chapters + [combined]:
        for fmt, out_dir, fn in (
            ("docx", DOCX_DIR, lambda s, d: to_docx(s, d, reference)),
            ("pdf", PDF_DIR, lambda s, d: to_pdf(s, d, css)),
        ):
            dest = out_dir / f"{src.stem}.{fmt}"
            try:
                fn(src, dest)
                size = dest.stat().st_size / 1024
                log(f"   ✓ {dest.relative_to(ROOT)}  ({size:,.0f} KB)")
            except Exception as exc:  # noqa: BLE001 - 汇总所有失败再退出
                failures.append(f"{dest.name}: {exc}")
                log(f"   ✗ {dest.name} 失败: {exc}")

    log("")
    n_docx = len(list(DOCX_DIR.glob("*.docx")))
    n_pdf = len(list(PDF_DIR.glob("*.pdf")))
    log(f"完成：{n_docx} 个 Word 文档，{n_pdf} 个 PDF 文档")

    if failures:
        log(f"\n{len(failures)} 项失败：")
        for f in failures:
            log(f"  - {f}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

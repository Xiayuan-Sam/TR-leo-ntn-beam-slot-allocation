#!/usr/bin/env python3
"""Build the GitHub Pages HTML edition of the technical report.

The repository distributes the compiled report (main.pdf) and does not track
the LaTeX sources. Maintainers who have the LaTeX sources locally can run this
script to regenerate the standalone HTML report in ``docs/``:

    python3 technical_report/build_html.py --source-dir /path/to/technical_report

The script expands the LaTeX inputs, numbers sections/equations/figures/tables,
renders algorithms, converts tables and figures for Pandoc, and assembles the
final page with links back to the repository.
"""
from __future__ import annotations

import argparse
import html
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DOCS = REPO / "docs"
RESULTS = REPO / "results"
ASSETS = DOCS / "assets"
IMAGES = ASSETS / "images"

REPO_URL = "https://github.com/Xiayuan-Sam/TR-leo-ntn-beam-slot-allocation"
SITE_URL = "https://xiayuan-sam.github.io/TR-leo-ntn-beam-slot-allocation/"
TITLE = ("Constraint-Coupled Beam\u2013Slot Allocation and Cross-Pattern Transition "
         "for Regenerative LEO NTN HD-FDD Systems")
AUTHORS = "DeepSeek, Gemini and GPT"
ASSIST = "with assistance from Yuan Xia"
DATE = "December 20, 2026"

# ---------------------------------------------------------------------------
# LaTeX helpers
# ---------------------------------------------------------------------------

_SECTION_RE = re.compile(r"\\appendix\b|\\(subsubsection|subsection|section)(\*?)\s*\{")


def read_balanced(s: str, i: int) -> tuple[str, int]:
    """Return the content of the brace group starting at s[i] and its end."""
    if s[i] != "{":
        raise ValueError(f"expected '{{' at {i}: {s[i:i+30]!r}")
    depth = 0
    j = i
    while j < len(s):
        c = s[j]
        if c == "\\":
            j += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    raise ValueError("unbalanced braces")


def strip_command(s: str, command: str) -> str:
    """Remove ``\\command{...}{...}`` occurrences (balanced args)."""
    out = []
    pos = 0
    needle = "\\" + command
    while True:
        k = s.find(needle, pos)
        if k < 0:
            out.append(s[pos:])
            break
        out.append(s[pos:k])
        j = k + len(needle)
        while j < len(s) and s[j].isspace():
            j += 1
        while j < len(s) and s[j] == "[":
            end = s.find("]", j)
            j = end + 1
            while j < len(s) and s[j].isspace():
                j += 1
        while j < len(s) and s[j] == "{":
            _, j = read_balanced(s, j)
            while j < len(s) and s[j].isspace():
                j += 1
        pos = j
    return "".join(out)


def expand_inputs(text: str, source_dir: Path) -> str:
    pattern = re.compile(r"\\input\{([^}]+)\}")

    def repl(m: re.Match) -> str:
        path = source_dir / (m.group(1).strip() + ".tex")
        if not path.exists():
            raise FileNotFoundError(path)
        return path.read_text(encoding="utf-8")

    for _ in range(10):
        new = pattern.sub(repl, text)
        if new == text:
            break
        text = new
    return text


def extract_macros(preamble: str, extra_file: Path) -> dict[str, str]:
    macros: dict[str, str] = {}
    sources = [preamble]
    if extra_file.exists():
        sources.append(extra_file.read_text(encoding="utf-8"))
    for text in sources:
        for name, body in re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{([^\n]*)\}", text):
            if name in {"FloatBarrier"}:
                continue
            # only simple value/math macros
            if "\\ifx" in body or "\\@deferlist" in body:
                continue
            macros[name] = body.rstrip()
    return macros


def expand_macros(text: str, macros: dict[str, str]) -> str:
    names = sorted(macros, key=len, reverse=True)
    for _ in range(4):
        changed = False
        for name in names:
            pattern = re.compile(r"\\" + re.escape(name) + r"(?![A-Za-z])")
            new = pattern.sub(lambda m, b=macros[name]: "{" + b + "}", text)
            if new != text:
                text = new
                changed = True
        if not changed:
            break
    return text


def number_sections(text: str, refs: dict[str, str]) -> str:
    out = []
    pos = 0
    sec = sub = subsub = 0
    appendix = False
    while True:
        m = _SECTION_RE.search(text, pos)
        if not m:
            out.append(text[pos:])
            break
        out.append(text[pos:m.start()])
        if m.group(0) == "\\appendix":
            appendix = True
            sec = sub = subsub = 0
            pos = m.end()
            continue
        level = m.group(1)
        star = m.group(2) == "*"
        content, pos = read_balanced(text, m.end() - 1)
        if star:
            out.append("\\" + level + "*{" + content + "}")
            continue
        if level == "section":
            sub = subsub = 0
            sec += 1
            if appendix:
                letter = chr(ord("A") + sec - 1)
                num = letter
                title = f"Appendix {letter}: {content}"
            else:
                num = str(sec)
                display = num
                title = f"{sec} {content}"
        elif level == "subsection":
            subsub = 0
            sub += 1
            if appendix:
                letter = chr(ord("A") + sec - 1)
                display = f"{letter}.{sub}"
                title = f"{display} {content}"
            else:
                display = f"{sec}.{sub}"
                title = f"{display} {content}"
            num = display
        else:
            subsub += 1
            display = f"{sec}.{sub}.{subsub}"
            num = display
            title = f"{display} {content}"
        # record an immediately following label
        lm = re.match(r"\s*\\label\{([^}]+)\}", text[pos:])
        if lm:
            refs[lm.group(1)] = num
        out.append("\\" + level + "{" + title + "}")
    return "".join(out)


def clean_table_spec(spec: str) -> str:
    spec = re.sub(r"@\{[^{}]*\}", "", spec)
    spec = re.sub(r">\{[^{}]*\}", "", spec)
    spec = re.sub(r"<\{[^{}]*\}", "", spec)
    spec = re.sub(r"[pmb]\{[^{}]*\}", "l", spec)
    spec = re.sub(r"\\[A-Za-z]+", "", spec)
    spec = spec.replace("|", "")
    spec = re.sub(r"\s+", "", spec)
    spec = spec.replace("X", "l")
    spec = re.sub(r"[^lrc]", "", spec)
    return spec or "l"


def rewrite_graphics(content: str, source_dir: Path, images: list[str]) -> str:
    def repl(m: re.Match) -> str:
        opts, filename = m.group(1), m.group(2).strip()
        name = Path(filename).name
        for candidate in (RESULTS / name, source_dir / "figures" / name, source_dir.parent / "results" / name):
            if candidate.exists():
                if name not in images:
                    images.append(name)
                break
        return f"\\includegraphics[{opts}]{{assets/images/{name}}}"

    return re.sub(r"\\includegraphics\[([^\]]*)\]\{([^}]*)\}", repl, content)


def process_floats(text: str, source_dir: Path, refs: dict[str, str], images: list[str]) -> str:
    counters = {"figure": 0, "table": 0}
    pattern = re.compile(r"\\begin\{(figure|table)\}(.*?)\\end\{\1\}", re.S)

    def repl(m: re.Match) -> str:
        env, content = m.group(1), m.group(2)
        counters[env] += 1
        num = counters[env]
        label_match = re.search(r"\\label\{([^}]+)\}", content)
        if label_match:
            refs[label_match.group(1)] = str(num)
        # caption prefix
        cap_pos = content.find("\\caption")
        if cap_pos >= 0:
            brace = content.find("{", cap_pos)
            caption, cap_end = read_balanced(content, brace)
            prefix = "Figure" if env == "figure" else "Table"
            content = content[:brace] + "{" + f"{prefix} {num}. {caption}" + "}" + content[cap_end:]
        for junk in (r"\centering", r"\footnotesize", r"\small", r"\FloatBarrier", r"\noindent"):
            content = content.replace(junk, "")
        content = re.sub(r"\\setlength\{[^{}]*\}\{[^{}]*\}", "", content)
        content = re.sub(r"\\vspace\*?\{[^{}]*\}", "", content)
        content = rewrite_graphics(content, source_dir, images)
        # tabularx / longtable / tabular specs
        spec_pat = r"\{((?:[^{}]|\{[^{}]*\})*)\}"

        def tabularx_repl(mm: re.Match) -> str:
            return "\\begin{tabular}{" + clean_table_spec(mm.group(2)) + "}"

        content = re.sub(r"\\begin\{tabularx\}" + spec_pat + spec_pat, tabularx_repl, content)
        content = content.replace(r"\end{tabularx}", r"\end{tabular}")
        content = re.sub(
            r"\\begin\{longtable\}" + spec_pat,
            lambda mm: "\\begin{longtable}{" + clean_table_spec(mm.group(1)) + "}",
            content,
        )
        content = re.sub(
            r"\\begin\{tabular\}" + spec_pat,
            lambda mm: "\\begin{tabular}{" + clean_table_spec(mm.group(1)) + "}",
            content,
        )
        return f"\\begin{{{env}}}{content}\\end{{{env}}}"

    return pattern.sub(repl, text)


def clean_tables(text: str) -> str:
    spec_pat = r"\{((?:[^{}]|\{[^{}]*\})*)\}"

    def tabularx_repl(mm: re.Match) -> str:
        return "\\begin{tabular}{" + clean_table_spec(mm.group(2)) + "}"

    text = re.sub(r"\\begin\{tabularx\}" + spec_pat + spec_pat, tabularx_repl, text)
    text = text.replace(r"\end{tabularx}", r"\end{tabular}")
    text = re.sub(
        r"\\begin\{longtable\}" + spec_pat,
        lambda mm: "\\begin{longtable}{" + clean_table_spec(mm.group(1)) + "}",
        text,
    )
    text = re.sub(
        r"\\begin\{tabular\}" + spec_pat,
        lambda mm: "\\begin{tabular}{" + clean_table_spec(mm.group(1)) + "}",
        text,
    )
    return text


def process_equations(text: str, refs: dict[str, str]) -> str:
    counter = 0
    pattern = re.compile(r"\\begin\{(equation|align)\}(.*?)\\end\{\1\}", re.S)

    def repl(m: re.Match) -> str:
        nonlocal counter
        env, content = m.group(1), m.group(2)
        if env == "equation":
            counter += 1
            num = counter
            for key in re.findall(r"\\label\{([^}]+)\}", content):
                refs[key] = str(num)
            content = re.sub(r"\\label\{[^}]+\}", "", content)
            content = content.rstrip()
            content = content + f"\n\\tag{{{num}}}\n"
            return f"\\begin{{equation}}{content}\\end{{equation}}"
        # align: number each non-suppressed row
        rows = re.split(r"\\\\", content)
        rendered = []
        for row in rows:
            suppressed = bool(re.search(r"\\(?:nonumber|notag)\b", row))
            row = re.sub(r"\\(?:nonumber|notag)\b", "", row)
            if suppressed:
                row = re.sub(r"\\label\{[^}]+\}", "", row)
                rendered.append(row)
                continue
            counter += 1
            num = counter
            for key in re.findall(r"\\label\{([^}]+)\}", row):
                refs[key] = str(num)
            row = re.sub(r"\\label\{[^}]+\}", "", row).rstrip()
            rendered.append(row + f" \\qquad\\text{{({num})}} ")
        return "\\begin{align}" + "\\\\".join(rendered) + "\\end{align}"

    return pattern.sub(repl, text)


_ALG_COMMANDS = ["Require", "State", "For", "EndFor", "While", "EndWhile",
                 "If", "EndIf", "Else", "Return"]


def parse_algorithmic(body: str) -> list[dict]:
    """Split algpseudocode-ish input into a list of line tokens."""
    lines: list[dict] = []
    pos = 0
    n = len(body)
    cmd_re = re.compile(r"\\(Require|State|For|EndFor|While|EndWhile|If|EndIf|Else|Return)\b")

    def add_plain(text: str, indent: int, number: bool):
        text = " ".join(text.split())
        if text:
            lines.append({"text": text, "indent": indent, "number": number, "raw": True})

    while pos < n:
        m = cmd_re.search(body, pos)
        if not m:
            rest = body[pos:].strip()
            if rest:
                add_plain(rest, lines[-1]["indent"] if lines else 0, True)
            break
        between = body[pos:m.start()].strip()
        if between:
            add_plain(between, lines[-1]["indent"] if lines else 0, True)
        cmd = m.group(1)
        pos = m.end()
        if cmd in {"For", "While", "If"}:
            while pos < n and body[pos].isspace():
                pos += 1
            arg, pos = read_balanced(body, pos)
            lines.append({"kind": cmd.lower(), "arg": arg, "indent": 0})
        elif cmd in {"Require", "Return"}:
            # argument runs until the next command
            m2 = cmd_re.search(body, pos)
            end = m2.start() if m2 else n
            arg = body[pos:end].strip()
            pos = end
            lines.append({"kind": cmd.lower(), "arg": arg})
        elif cmd == "State":
            m2 = cmd_re.search(body, pos)
            end = m2.start() if m2 else n
            arg = body[pos:end].strip()
            pos = end
            if arg:
                lines.append({"kind": "state", "arg": arg})
        elif cmd in {"Else", "EndIf", "EndFor", "EndWhile"}:
            lines.append({"kind": cmd.lower()})
    return lines


def render_algorithm_lines(lines: list[dict], ref_render, num: int, label: str | None, caption: str) -> str:
    out = [f'<figure class="algorithm" id="{html.escape(label)}">' if label else '<figure class="algorithm">']
    out.append(f'<figcaption><span class="alg-label">Algorithm {num}.</span> {render_math_inline(caption, ref_render)}</figcaption>')
    out.append('<div class="alg-body">')
    level = 0
    line_no = 0
    for item in lines:
        kind = item.get("kind", "state" if item.get("raw") else "")
        if kind in {"endfor", "endwhile", "endif"}:
            level = max(0, level - 1)
            word = {"endfor": "end for", "endwhile": "end while", "endif": "end if"}[kind]
            out.append(f'<div class="alg-line" style="--indent:{level}"><span class="alg-num"></span><span class="alg-kw">{word}</span></div>')
            continue
        if kind == "else":
            out.append(f'<div class="alg-line" style="--indent:{max(0, level-1)}"><span class="alg-num"></span><span class="alg-kw">else</span></div>')
            continue
        indent = level
        if kind == "require":
            text = render_math_inline(item["arg"], ref_render)
            out.append(f'<div class="alg-line" style="--indent:{indent}"><span class="alg-num"></span><span class="alg-kw">Require:</span> {text}</div>')
            continue
        line_no += 1
        if kind in {"for", "while", "if"}:
            arg = render_math_inline(item["arg"], ref_render)
            kw = {"for": "for", "while": "while", "if": "if"}[kind]
            tail = {"for": " do", "while": " do", "if": " then"}[kind]
            out.append(f'<div class="alg-line" style="--indent:{indent}"><span class="alg-num">{line_no}</span><span class="alg-text"><span class="alg-kw">{kw}</span> {arg}{tail}</span></div>')
            level += 1
            continue
        if kind == "return":
            text = render_math_inline(item["arg"], ref_render)
            out.append(f'<div class="alg-line" style="--indent:{indent}"><span class="alg-num">{line_no}</span><span class="alg-text"><span class="alg-kw">return</span> {text}</span></div>')
            continue
        # plain state / raw text
        arg = item.get("arg", item.get("text", ""))
        text = render_math_inline(arg, ref_render)
        out.append(f'<div class="alg-line" style="--indent:{indent}"><span class="alg-num">{line_no}</span><span class="alg-text">{text}</span></div>')
    out.append('</div></figure>')
    return "\n".join(out)


def extract_algorithms(text: str, refs: dict[str, str], alg_store: list[dict]) -> str:
    counter = 0
    pattern = re.compile(r"\\begin\{algorithm\}(?:\[[^\]]*\])?(.*?)\\end\{algorithm\}", re.S)

    def repl(m: re.Match) -> str:
        nonlocal counter
        counter += 1
        num = counter
        content = m.group(1)
        label = None
        lm = re.search(r"\\label\{([^}]+)\}", content)
        if lm:
            label = lm.group(1)
            refs[label] = str(num)
            content = content.replace(lm.group(0), "", 1)
        cap_pos = content.find("\\caption")
        caption = ""
        if cap_pos >= 0:
            brace = content.find("{", cap_pos)
            caption, end = read_balanced(content, brace)
            content = content[:cap_pos] + content[end:]
        body_match = re.search(r"\\begin\{algorithmic\}(?:\[[^\]]*\])?(.*?)\\end\{algorithmic\}", content, re.S)
        body = body_match.group(1) if body_match else content
        lines = parse_algorithmic(body)
        alg_store.append({"num": num, "label": label, "caption": caption, "lines": lines})
        return f"\n\n@@ALG_{num}@@\n\n"

    return pattern.sub(repl, text)


def render_math_inline(text: str, ref_render) -> str:
    """Render a short LaTeX/HTML fragment for algorithm lines."""
    parts = re.split(r"(\$[^$]*\$)", text)
    rendered = []
    for part in parts:
        if part.startswith("$") and part.endswith("$") and len(part) >= 2:
            rendered.append("$" + html.escape(part[1:-1], quote=False) + "$")
            continue
        # protect ref/cite commands before escaping
        sentinels: list[tuple[str, str]] = []

        def protect(m: re.Match) -> str:
            token = f"\x00{len(sentinels)}\x00"
            sentinels.append((token, ref_render(m.group(0))))
            return token

        part = re.sub(r"\\(?:eq)?ref\{[^}]+\}|\\cite\{[^}]+\}", protect, part)
        part = re.sub(r"\\textbf\{([^{}]*)\}", r"<strong>\1</strong>", part)
        part = re.sub(r"\\emph\{([^{}]*)\}", r"<em>\1</em>", part)
        part = re.sub(r"\\texttt\{([^{}]*)\}", r"<code>\1</code>", part)
        part = re.sub(r"\\path\{([^{}]*)\}", r"<code>\1</code>", part)
        part = part.replace("---", "\u2014").replace("--", "\u2013")
        part = html.escape(part, quote=False)
        for token, value in sentinels:
            part = part.replace(html.escape(token, quote=False), value)
        rendered.append(part)
    return "".join(rendered)


def build_reference_maps(text: str) -> tuple[dict[str, int], list[str]]:
    bib_order = re.findall(r"\\bibitem\{([^}]+)\}", text)
    return {key: i + 1 for i, key in enumerate(bib_order)}, bib_order


def replace_refs(text: str, refs: dict[str, str], bib_map: dict[str, int],
                 markers: bool = True) -> str:
    def ref_repl(m: re.Match) -> str:
        eq = m.group(1) is not None
        key = m.group(2)
        if key not in refs:
            raise KeyError(f"unknown reference label: {key}")
        num = refs[key]
        if eq:
            return f"({num})"
        if key.startswith("eq:"):
            return f"({num})"
        if markers:
            return f"@@REF|{key}|{num}@@"
        return f'<a href="#{key}">{num}</a>'

    def cite_repl(m: re.Match) -> str:
        keys = [k.strip() for k in m.group(1).split(",")]
        nums = []
        for k in keys:
            if k not in bib_map:
                raise KeyError(f"unknown citation: {k}")
            nums.append(str(bib_map[k]))
        return "[" + ", ".join(nums) + "]"

    text = re.sub(r"\\(eq)?ref\{([^}]+)\}", ref_repl, text)
    text = re.sub(r"\\cite\{([^}]+)\}", cite_repl, text)
    return text


def convert_references(text: str, bib_map: dict[str, int]) -> str:
    start = text.find(r"\begin{thebibliography}")
    end = text.find(r"\end{thebibliography}")
    if start < 0 or end < 0:
        return text
    block = text[start:end + len(r"\end{thebibliography}")]
    rest = text[:start] + text[end + len(r"\end{thebibliography}"):]
    entries = re.findall(r"\\bibitem\{([^}]+)\}(.*?)(?=\\bibitem\{|\\end\{thebibliography\})", block, re.S)
    parts = [r"\section*{References}\label{references}"]
    for key, body in entries:
        num = bib_map[key]
        body = body.strip()
        parts.append(f"\\textbf{{[{num}]}} {body}")
    return rest + "\n\n" + "\n\n".join(parts) + "\n\n"


def finalize_latex(text: str, refs: dict[str, str], images: list[str],
                   alg_store: list[dict], bib_map: dict[str, int]) -> str:
    # path -> texttt with escaped underscores
    def path_repl(m: re.Match) -> str:
        value = m.group(1).replace("_", r"\_")
        return r"\texttt{" + value + "}"

    text = re.sub(r"\\path\{([^}]*)\}", path_repl, text)
    # texorpdfstring -> first argument
    while r"\texorpdfstring" in text:
        k = text.find(r"\texorpdfstring")
        j = text.find("{", k)
        a, j = read_balanced(text, j)
        while j < len(text) and text[j].isspace():
            j += 1
        if j < len(text) and text[j] == "{":
            _, j = read_balanced(text, j)
        text = text[:k] + a + text[j:]

    # references
    bib_map_local = bib_map
    text = convert_references(text, bib_map_local)
    # replace refs/cites everywhere (including raw reference HTML? references contain \emph, \href; cite not)
    text = replace_refs(text, refs, bib_map)

    # clean unsupported layout commands
    text = text.replace("{\\sloppy", "")
    junk_line_commands = [
        r"\clearpage", r"\newpage", r"\FloatBarrier", r"\vfill", r"\tableofcontents",
        r"\listoffigures", r"\listoftables", r"\appendix", r"\centering", r"\sloppy",
        r"\footnotesize", r"\small", r"\noindent", r"\par", r"\maketitle",
    ]
    for cmd in junk_line_commands:
        text = re.sub(re.escape(cmd) + r"\b", "", text)
    text = re.sub(r"\\thispagestyle\{[^}]*\}", "", text)
    text = re.sub(r"\\pagestyle\{[^}]*\}", "", text)
    text = re.sub(r"\\addcontentsline\{[^}]*\}\{[^}]*\}\{[^}]*\}", "", text)
    text = re.sub(r"\\addtocounter\{[^}]*\}\{[^}]*\}", "", text)
    text = re.sub(r"\\setlength\{[^{}]*\}\{[^{}]*\}", "", text)
    text = re.sub(r"(?m)^\s*\}\s*$", "", text)
    text = re.sub(r"\\vspace\*?\{[^{}]*\}", "", text)
    text = re.sub(r"\\hspace\*?\{[^{}]*\}", "", text)
    # residual \label on non-float environments can stay (pandoc uses as ids)
    return text


def cleanup_paragraphs(text: str) -> str:
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


# ---------------------------------------------------------------------------
# HTML assembly
# ---------------------------------------------------------------------------

CSS = r"""
:root {
  --ink: #1b2430;
  --muted: #5b6675;
  --paper: #ffffff;
  --wash: #f4f6f9;
  --line: #dde3ea;
  --accent: #14548f;
  --accent-2: #0e6b5c;
  --code-bg: #eef2f6;
  --max: 1180px;
  --content: 820px;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  color: var(--ink);
  background: var(--wash);
  font: 17px/1.62 "Source Serif 4", Georgia, "Times New Roman", serif;
  -webkit-text-size-adjust: 100%;
}
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
code, pre, .alg-body, table { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }

.topbar {
  position: sticky; top: 0; z-index: 30;
  background: rgba(16, 42, 67, 0.96);
  backdrop-filter: blur(8px);
  color: #fff;
  border-bottom: 1px solid rgba(255,255,255,0.12);
}
.topbar-inner {
  max-width: var(--max); margin: 0 auto; padding: 0.65rem 1.25rem;
  display: flex; align-items: center; justify-content: space-between; gap: 1rem;
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
}
.brand { font-weight: 700; letter-spacing: 0.04em; font-size: 0.86rem; color: #cfe4f7; }
.topbar nav { display: flex; gap: 1.1rem; flex-wrap: wrap; font-size: 0.88rem; }
.topbar a { color: #eaf3fb; }
.topbar a:hover { color: #fff; text-decoration: underline; }

.layout {
  max-width: var(--max); margin: 1.5rem auto 3rem; padding: 0 1.25rem;
  display: grid; grid-template-columns: 250px minmax(0, 1fr); gap: 1.75rem;
  align-items: start;
}
.sidebar {
  position: sticky; top: 4.1rem; max-height: calc(100vh - 5.2rem); overflow: auto;
  background: var(--paper); border: 1px solid var(--line); border-radius: 10px;
  padding: 0.9rem 0.85rem 1rem; font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  font-size: 0.82rem; line-height: 1.4;
}
.sidebar h2 {
  margin: 0 0 0.55rem; font-size: 0.68rem; letter-spacing: 0.1em;
  text-transform: uppercase; color: var(--muted);
}
.sidebar ul { margin: 0; padding-left: 0.95rem; list-style: none; }
.sidebar > nav > ul { padding-left: 0; }
.sidebar li { margin: 0.18rem 0; }
.sidebar > nav > ul > li > a { font-weight: 600; }
.sidebar a { color: #23364a; }
.sidebar a:hover { color: var(--accent); }

main {
  background: var(--paper); border: 1px solid var(--line); border-radius: 12px;
  padding: 2.4rem clamp(1.1rem, 4vw, 3.4rem) 3rem;
  box-shadow: 0 1px 2px rgba(16,42,67,0.04), 0 10px 30px rgba(16,42,67,0.05);
  min-width: 0;
}
main > * { max-width: var(--content); margin-left: auto; margin-right: auto; }

.hero {
  text-align: center; padding: 0.4rem 0 1.9rem; margin-bottom: 2rem;
  border-bottom: 1px solid var(--line);
}
.eyebrow {
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  text-transform: uppercase; letter-spacing: 0.12em; font-size: 0.72rem;
  font-weight: 700; color: var(--accent-2); margin: 0 0 0.8rem;
}
.hero h1 {
  font-size: clamp(1.65rem, 3.3vw, 2.35rem); line-height: 1.2; margin: 0 auto 1rem;
  max-width: 760px; letter-spacing: -0.01em;
}
.authors { font-size: 1.05rem; margin: 0 0 0.2rem; }
.authors span { display: block; color: var(--muted); font-size: 0.92rem; font-style: italic; }
.meta {
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  font-size: 0.8rem; color: var(--muted); margin: 0.7rem 0 1.3rem;
}
.actions { display: flex; gap: 0.6rem; justify-content: center; flex-wrap: wrap; }
.btn {
  display: inline-block; padding: 0.55rem 1rem; border-radius: 8px;
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif; font-size: 0.86rem;
  font-weight: 600; border: 1px solid var(--line); color: var(--ink); background: #fff;
}
.btn:hover { text-decoration: none; border-color: var(--accent); color: var(--accent); }
.btn.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
.btn.primary:hover { background: #0f4373; color: #fff; }

h1, h2, h3, h4 {
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  line-height: 1.25; color: #14263a; scroll-margin-top: 4.5rem;
}
h1 { font-size: 1.7rem; margin: 2.6rem 0 1rem; padding-top: 0.4rem; }
h2 { font-size: 1.35rem; margin: 2.1rem 0 0.75rem; }
h3 { font-size: 1.1rem; margin: 1.7rem 0 0.6rem; }
h4, h5 { font-size: 0.98rem; margin: 1.4rem 0 0.45rem; }
h5 { color: #22384e; }
h1.unnumbered, h1:not([id]) { border-top: 1px solid var(--line); padding-top: 1.6rem; }
main > h1:first-of-type { border-top: 0; }

p { margin: 0.85rem 0; }
ul, ol { padding-left: 1.45rem; }
li { margin: 0.28rem 0; }
strong { color: #102033; }
hr { border: 0; border-top: 1px solid var(--line); margin: 2rem 0; }

blockquote {
  margin: 1.2rem 0; padding: 0.4rem 1rem; border-left: 3px solid var(--accent);
  background: #f7fafc; color: #2c3e50;
}

code {
  background: var(--code-bg); padding: 0.08em 0.32em; border-radius: 4px;
  font-size: 0.86em; overflow-wrap: anywhere;
}
pre {
  background: #0f1d2b; color: #e8f0f7; padding: 1rem 1.15rem; border-radius: 9px;
  overflow-x: auto; font-size: 0.82rem; line-height: 1.5;
}
pre code { background: transparent; padding: 0; color: inherit; }
.sourceCode .co { color: #8fb3c9; font-style: italic; }
.sourceCode .fu { color: #9ed6b5; }
.sourceCode .at, .sourceCode .ex { color: #d7e8f7; }

table {
  width: 100%; border-collapse: collapse; margin: 1.1rem 0 1.6rem;
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  font-size: 0.78rem; line-height: 1.4;
  display: block; overflow-x: auto;
}
table caption, figcaption {
  caption-side: top; text-align: left; color: var(--muted);
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  font-size: 0.82rem; line-height: 1.45; padding: 0.2rem 0 0.55rem;
}
th, td { padding: 0.36rem 0.55rem; text-align: left; vertical-align: top; }
thead th { border-bottom: 1.5px solid #9fb0c2; color: #17334d; font-weight: 650; }
tbody tr { border-bottom: 1px solid #e7edf3; }
tbody tr:last-child { border-bottom: 1.5px solid #9fb0c2; }
tbody tr:hover { background: #f7fafc; }
table code { font-size: 0.92em; }

figure {
  margin: 1.4rem auto 1.8rem; max-width: var(--content);
}
figure img, p img { max-width: 100%; height: auto; display: block; margin: 0 auto; }
figure figcaption { padding-top: 0.55rem; }

/* algorithms */
.algorithm {
  margin: 1.5rem auto 1.9rem; border: 1px solid var(--line); border-radius: 10px;
  background: #fbfcfe; padding: 0.85rem 1rem 0.75rem; font-family: system-ui, sans-serif;
}
.algorithm figcaption {
  text-align: left; color: var(--ink); font-size: 0.88rem; padding: 0 0 0.55rem;
  border-bottom: 1px solid var(--line); margin-bottom: 0.5rem;
}
.alg-label { font-weight: 700; color: var(--accent); }
.alg-body { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.76rem; line-height: 1.6; }
.alg-line {
  display: flex; gap: 0.5rem; margin-left: calc(var(--indent, 0) * 1.35rem);
  padding: 0.08rem 0;
}
.alg-num {
  flex: 0 0 1.5rem; text-align: right; color: #8a97a6; user-select: none;
}
.alg-kw { color: var(--accent-2); font-weight: 700; }
.alg-text { flex: 1; min-width: 0; }

.references .reference {
  padding-left: 2.4rem; text-indent: -2.4rem; font-size: 0.9rem; margin: 0.6rem 0;
}
.ref-num { font-weight: 700; color: var(--accent); margin-right: 0.25rem; }

.code-links {
  margin-top: 2.8rem; padding: 1.4rem 1.5rem; border-radius: 10px;
  background: #f4f8fc; border: 1px solid #d7e4f0;
}
.code-links h2 { margin-top: 0; }
.code-links ul { margin-bottom: 0; }

.site-footer {
  max-width: var(--max); margin: 0 auto 2.5rem; padding: 0 1.25rem;
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  font-size: 0.8rem; color: var(--muted); text-align: center;
}

.MathJax, .math { overflow-x: auto; overflow-y: hidden; }
mjx-container[display="true"] { overflow-x: auto; overflow-y: hidden; padding: 0.2rem 0; }

@media (max-width: 960px) {
  .layout { grid-template-columns: 1fr; }
  .sidebar { position: static; max-height: none; }
  main { padding: 1.5rem 1.1rem 2.2rem; }
}
@media print {
  body { background: #fff; font-size: 11pt; }
  .topbar, .sidebar, .actions, .code-links, .site-footer { display: none; }
  .layout { display: block; margin: 0; padding: 0; max-width: none; }
  main { border: 0; box-shadow: none; padding: 0; }
  a { color: var(--ink); text-decoration: none; }
}
"""

TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<meta name="description" content="Technical report: {title}">
<meta name="author" content="{authors}">
<link rel="canonical" href="{site_url}">
<meta property="og:type" content="article">
<meta property="og:title" content="{title}">
<meta property="og:url" content="{site_url}">
<meta property="og:description" content="Technical Report TR-LEO-HDFDD-2026-01. Constraint-coupled DL/UL beam-slot allocation and cross-pattern transition for regenerative LEO NTN HD-FDD systems, with reproducible experiment code.">
<link rel="stylesheet" href="style.css">
<script>
window.MathJax = {{
  tex: {{
    inlineMath: [['$', '$'], ['\\\\(', '\\\\)']],
    displayMath: [['$$', '$$'], ['\\\\[', '\\\\]']],
    processEscapes: true
  }},
  options: {{
    skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code']
  }}
}};
</script>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
</head>
<body>
<header class="topbar">
  <div class="topbar-inner">
    <span class="brand">TR-LEO-HDFDD-2026-01 &middot; v1.1</span>
    <nav>
      <a href="{repo}">GitHub repository</a>
      <a href="{repo}/tree/main/results">Results &amp; CSV</a>
      <a href="assets/report.pdf">PDF</a>
    </nav>
  </div>
</header>

<div class="layout">
  <aside class="sidebar">
    <h2>Contents</h2>
    {toc}
  </aside>
  <main>
    <section class="hero">
      <p class="eyebrow">Technical Report &middot; TR-LEO-HDFDD-2026-01 &middot; v1.1 revised English edition</p>
      <h1>{title}</h1>
      <p class="authors">{authors}<span>{assist}</span></p>
      <p class="meta">{date} &middot; Single-satellite regenerative LEO NTN HD-FDD beam&ndash;slot scheduling and pattern transition</p>
      <div class="actions">
        <a class="btn primary" href="{repo}">View code on GitHub</a>
        <a class="btn" href="assets/report.pdf">Download PDF</a>
        <a class="btn" href="{repo}/tree/main/results">Results &amp; data</a>
      </div>
    </section>

{body}

    <section class="code-links">
      <h2>Code, Data and Reproduction</h2>
      <p>This report is maintained together with its reproducible experiment suite in the
      <a href="{repo}">TR-leo-ntn-beam-slot-allocation</a> GitHub repository.</p>
      <ul>
        <li><a href="{repo}">Repository root</a> &mdash; solver modules, experiment runners and tests.</li>
        <li><a href="{repo}/tree/main/results">results/</a> &mdash; CSV tables and figures referenced in this report.</li>
        <li><a href="{repo}/blob/main/reproduce_all.sh">reproduce_all.sh</a> &mdash; one-command reproduction workflow.</li>
        <li><a href="{repo}/blob/main/README.md">README.md</a> &mdash; setup, module map and command reference.</li>
        <li><a href="{repo}/blob/main/technical_report/main.pdf">PDF version</a> &mdash; compiled technical report.</li>
      </ul>
    </section>
  </main>
</div>

<footer class="site-footer">
  <p>Technical report and reproducible research prototype.
  <a href="{repo}">Source on GitHub</a> &middot;
  <a href="{site_url}">HTML edition</a> &middot;
  <a href="assets/report.pdf">PDF</a></p>
</footer>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=HERE,
        help="Directory containing the LaTeX sources (main.tex). "
             "Defaults to technical_report/ next to this script.",
    )
    parser.add_argument("--output-dir", type=Path, default=DOCS,
                        help="Output directory (default: docs/ in the repository root).")
    args = parser.parse_args()

    source_dir = args.source_dir.resolve()
    main_tex = source_dir / "main.tex"
    if not main_tex.exists():
        raise SystemExit(
            f"LaTeX sources not found at {main_tex}.\n"
            "The repository distributes the compiled PDF; pass --source-dir with the "
            "directory containing main.tex to rebuild the HTML edition."
        )
    out_dir = args.output_dir.resolve()
    images: list[str] = []
    refs: dict[str, str] = {}
    alg_store: list[dict] = []

    main_src = main_tex.read_text(encoding="utf-8")
    pre, body = main_src.split(r"\begin{document}", 1)
    body = body.split(r"\end{document}", 1)[0]

    # Drop the cover block (we render it in the HTML hero).
    mk = body.find(r"\maketitle")
    if mk >= 0:
        first_section = body.find(r"\input{sections/executive_summary}")
        if first_section > mk:
            body = body[first_section:]

    macros = extract_macros(pre, source_dir / "generated" / "metrics.tex")
    body = expand_inputs(body, source_dir)
    body = expand_macros(body, macros)

    body = number_sections(body, refs)
    body = process_floats(body, source_dir, refs, images)
    body = clean_tables(body)
    body = process_equations(body, refs)
    bib_map, _ = build_reference_maps(body)
    body = extract_algorithms(body, refs, alg_store)
    body = finalize_latex(body, refs, images, alg_store, bib_map)
    body = cleanup_paragraphs(body)

    # Write processed LaTeX and run pandoc.
    with tempfile.TemporaryDirectory(prefix="report-html-") as tmp:
        tmp_path = Path(tmp)
        source_tex = tmp_path / "report.tex"
        source_tex.write_text(body, encoding="utf-8")
        template = tmp_path / "fragment.tmpl"
        template.write_text(
            '<nav id="TOC">$toc$</nav>\n<!--BODY-->\n$body$\n', encoding="utf-8"
        )
        try:
            result = subprocess.run(
                [
                    "pandoc", str(source_tex),
                    "-f", "latex",
                    "-t", "html5",
                    "--toc", "--toc-depth=3",
                    "--template", str(template),
                    "--wrap=none",
                    "--mathjax=https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js",
                ],
                capture_output=True, text=True, check=True,
            )
        except FileNotFoundError:
            raise SystemExit("pandoc is required to build the HTML report.")
        except subprocess.CalledProcessError as exc:
            raise SystemExit(f"pandoc failed:\n{exc.stderr}")
        if result.stderr.strip():
            print(result.stderr.strip())

    rendered = result.stdout
    toc_part, sep, body_part = rendered.partition("<!--BODY-->")
    toc = re.sub(r"^<nav id=\"TOC\">|</nav>\s*$", "", toc_part.strip(), flags=re.S).strip()
    body_html = body_part.strip()

    # Restore links (pandoc escapes raw HTML in LaTeX input) and insert algorithms.
    body_html = re.sub(
        r"@@REF\|([^|]+)\|([^@]+)@@",
        lambda m: f'<a href="#{m.group(1)}">{m.group(2)}</a>',
        body_html,
    )

    def alg_repl_html(m: re.Match) -> str:
        num = int(m.group(1))
        alg = next(a for a in alg_store if a["num"] == num)
        ref_render = lambda s: replace_refs(s, refs, bib_map, markers=False)
        html_block = render_algorithm_lines(
            alg["lines"], ref_render, alg["num"], alg["label"], alg["caption"]
        )
        return html_block

    body_html = re.sub(
        r"(?:<p>\s*)?@@ALG_(\d+)@@(?:\s*</p>)?", alg_repl_html, body_html
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "assets" / "images").mkdir(parents=True, exist_ok=True)
    for name in images:
        for candidate in (RESULTS / name, source_dir / "figures" / name,
                          source_dir.parent / "results" / name):
            if candidate.exists():
                shutil.copy2(candidate, out_dir / "assets" / "images" / name)
                break
    pdf_src = source_dir / "main.pdf"
    if pdf_src.exists():
        shutil.copy2(pdf_src, out_dir / "assets" / "report.pdf")

    page = TEMPLATE.format(
        title=html.escape(TITLE),
        authors=html.escape(AUTHORS),
        assist=html.escape(ASSIST),
        date=html.escape(DATE),
        repo=REPO_URL,
        site_url=SITE_URL,
        toc=toc,
        body=body_html,
    )
    (out_dir / "index.html").write_text(page, encoding="utf-8")
    (out_dir / "style.css").write_text(CSS.lstrip(), encoding="utf-8")
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")
    print(f"Wrote {out_dir / 'index.html'} ({len(page):,} bytes), {len(images)} figures, PDF copy.")


if __name__ == "__main__":
    main()

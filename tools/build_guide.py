#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Build a standalone, offline guide from the repository's shared text files."""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import html
import json
import re
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlencode, urlsplit

ROOT = Path(__file__).resolve().parents[1]
# The offline guide is an architecture/usage handbook: inline only the root
# entry documents and docs/ markdown. Tests, CI, tools, skills, templates,
# licenses and development ledgers stay in the repository as plain files.
ROOT_FILES = ("README.md", "AGENTS.md")
FOLDERS = ("docs",)
EXTENSIONS = {".md"}
EXCLUDED_DIRS = ("docs/history",)
# Development ledgers and historical validation records are not architecture or
# usage docs; the validation records also keep the legacy naming from delivery
# time, which trips the compliance scan when inlined into the regenerated page.
EXCLUDED_PATTERNS = (
    "docs/hcu-sglang-development*.md",
    "docs/delivery-validation.md",
    "docs/v3-runtime-validation.md",
)


def source_files(root: Path) -> list[Path]:
    files = [root / name for name in ROOT_FILES
             if (root / name).is_file() and not (root / name).is_symlink()]
    for folder in FOLDERS:
        for path in (root / folder).rglob("*"):
            if not (path.is_file() and not path.is_symlink() and path.suffix in EXTENSIONS):
                continue
            relative = path.relative_to(root)
            if any(part in {"__pycache__", ".venv", ".pytest_cache"} for part in relative.parts):
                continue
            name = relative.as_posix()
            if any(name == excluded or name.startswith(excluded + "/") for excluded in EXCLUDED_DIRS):
                continue
            if any(fnmatch.fnmatch(name, pattern) for pattern in EXCLUDED_PATTERNS):
                continue
            files.append(path)
    return sorted(files, key=lambda path: path.relative_to(root).as_posix())


def route(path: str, section: str = "") -> str:
    return "#" + urlencode({"read": path, **({"section": section} if section else {})})


def slug(text: str) -> str:
    text = re.sub(r"!?\[([^]]+)\]\([^)]*\)", r"\1", text)
    return re.sub(r"[^\w\- ]", "", text.lower()).replace(" ", "-")


def resolve_link(target: str, source: Path, root: Path, known: set[str]) -> str | None:
    target = html.unescape(target)
    parsed = urlsplit(target)
    if parsed.scheme in {"http", "https", "mailto"}:
        return target
    if parsed.scheme or parsed.netloc or target.startswith("/"):
        return None
    if not parsed.path:
        return route(source.relative_to(root).as_posix(), unquote(parsed.fragment))
    destination = (source.parent / unquote(parsed.path)).resolve()
    try:
        name = destination.relative_to(root.resolve()).as_posix()
    except ValueError:
        return None
    if name == "architecture.html":
        return "#start"
    if name in known:
        return route(name, unquote(parsed.fragment))
    if destination.is_file() and destination.suffix in {".html", ".json", ".csv"}:
        return quote(name, safe="/") + ("#" + quote(unquote(parsed.fragment)) if parsed.fragment else "")
    return None


def inline(text: str, source: Path, root: Path, known: set[str]) -> str:
    saved: list[str] = []

    def save(value: str) -> str:
        saved.append(value)
        return "\x00{}\x00".format(len(saved) - 1)

    text = re.sub(r"(`+)(.+?)\1", lambda m: save("<code>" + html.escape(m[2]) + "</code>"), text)
    text = html.escape(text)

    def link(match: re.Match[str]) -> str:
        target = resolve_link(match[2], source, root, known)
        label = match[1]
        if target is None:
            return label
        return save('<a href="{}">{}</a>'.format(html.escape(target, quote=True), label))

    text = re.sub(r"!?\[([^\]]+)\]\(([^\s)]+)\)", link, text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", text)
    # A link label may contain a saved inline-code token.
    for _ in range(3):
        text = re.sub(r"\x00(\d+)\x00", lambda m: saved[int(m[1])], text)
    return text


def table_cells(line: str) -> list[str]:
    cells: list[str] = []
    current: list[str] = []
    code = False
    escaped = False
    for char in line.strip().strip("|"):
        if char == "`" and not escaped:
            code = not code
        if char == "|" and not code and not escaped:
            cells.append("".join(current).strip())
            current = []
        else:
            current.append(char)
        escaped = char == "\\" and not escaped
    cells.append("".join(current).strip())
    return cells


def markdown(text: str, source: Path, root: Path, known: set[str]) -> tuple[str, list[dict]]:
    text = re.sub(r"\A\ufeff?---\r?\n.*?\r?\n---\r?\n", "", text, count=1, flags=re.S)
    lines = text.splitlines()
    headings: list[dict] = []
    seen: set[str] = set()
    output: list[str] = []
    idx = 0
    render = lambda value: inline(value, source, root, known)
    list_pattern = re.compile(r"^(\s*)([-+*]|\d+[.)])\s+(.+)$")
    while idx < len(lines):
        line = lines[idx]
        if not line.strip():
            idx += 1
            continue
        fence = re.match(r"^\s*(`{3,}|~{3,})(.*)$", line)
        if fence:
            marker, language = fence[1], fence[2].strip()
            idx += 1
            content = []
            while idx < len(lines) and not re.fullmatch(r"\s*" + re.escape(marker[0]) + "{" + str(len(marker)) + r",}\s*", lines[idx]):
                content.append(lines[idx])
                idx += 1
            escaped = html.escape("\n".join(content))
            code = '<pre><code>{}</code></pre>'.format(escaped)
            if language == "mermaid":
                code = '<details class="diagram-source"><summary>流程图源码（Mermaid）</summary>' + code + '</details>'
            output.append(code)
            idx += 1
            continue
        heading = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if heading:
            name = slug(heading[2])
            candidate, number = name, 0
            while candidate in seen:
                number += 1
                candidate = name + "-" + str(number)
            seen.add(candidate)
            level = len(heading[1])
            headings.append({"id": candidate, "text": re.sub(r"[`*]", "", heading[2]), "level": level})
            output.append('<h{0} id="{1}" tabindex="-1">{2}</h{0}>'.format(level, html.escape("article-" + candidate, quote=True), render(heading[2])))
            idx += 1
            continue
        if idx + 1 < len(lines) and "|" in line and re.fullmatch(r"[\s|:\-]+", lines[idx + 1]) and "---" in lines[idx + 1]:
            headers = table_cells(line)
            output.append('<div class="table-scroll" tabindex="0"><table><thead><tr>' + ''.join('<th scope="col">' + render(c) + '</th>' for c in headers) + '</tr></thead><tbody>')
            idx += 2
            while idx < len(lines) and "|" in lines[idx] and lines[idx].strip():
                output.append('<tr>' + ''.join('<td>' + render(c) + '</td>' for c in table_cells(lines[idx])) + '</tr>')
                idx += 1
            output.append('</tbody></table></div>')
            continue
        if line.startswith(">"):
            quoted = []
            while idx < len(lines) and lines[idx].startswith(">"):
                quoted.append(lines[idx].lstrip("> "))
                idx += 1
            output.append('<blockquote>' + render(" ".join(quoted)) + '</blockquote>')
            continue
        item = list_pattern.match(line)
        if item:
            stack: list[tuple[int, str]] = []
            while idx < len(lines):
                match = list_pattern.match(lines[idx])
                if not match:
                    break
                depth = len(match[1].expandtabs(4))
                tag = "ol" if match[2][0].isdigit() else "ul"
                while stack and (depth < stack[-1][0] or (depth == stack[-1][0] and tag != stack[-1][1])):
                    output.append('</li></' + stack.pop()[1] + '>')
                if not stack or depth > stack[-1][0]:
                    output.append('<' + tag + '>')
                    stack.append((depth, tag))
                else:
                    output.append('</li>')
                output.append('<li>' + render(match[3]))
                idx += 1
            while stack:
                output.append('</li></' + stack.pop()[1] + '>')
            continue
        if re.fullmatch(r"\s*([-*_])\1{2,}\s*", line):
            output.append('<hr>')
            idx += 1
            continue
        paragraph = [line]
        idx += 1
        while idx < len(lines) and lines[idx].strip():
            if re.match(r"^(#{1,6}\s|\s*```|\s*~~~|>)", lines[idx]) or list_pattern.match(lines[idx]):
                break
            if idx + 1 < len(lines) and "|" in lines[idx] and re.fullmatch(r"[\s|:\-]+", lines[idx + 1]):
                break
            paragraph.append(lines[idx])
            idx += 1
        output.append('<p>' + render(" ".join(paragraph)) + '</p>')
    return "\n".join(output), headings


def category(name: str) -> str:
    if name.endswith("/SKILL.md"):
        return "Skill"
    if name.startswith("skills/") and "/references/" in name:
        return "参考方法"
    if name.startswith("docs/") or name in {"README.md", "AGENTS.md"}:
        return "文档"
    if name.startswith("tools/"):
        return "工具"
    return "工程资源"


_READ_ANCHOR = re.compile(r'<a\b[^>]*\bhref="#(read=[^"]*)"[^>]*>.*?</a>', re.S)


def prune_template(template: str, known: set[str]) -> str:
    """Drop static template links and tree entries outside the inlined scope."""
    def keep_anchor(match: re.Match[str]) -> str:
        params = parse_qs(match[1], keep_blank_values=True)
        target = unquote(params.get("read", [""])[0])
        return match[0] if target in known else ""

    template = _READ_ANCHOR.sub(keep_anchor, template)
    top_folders = {name.split("/", 1)[0] for name in known if "/" in name}

    def keep_tree_line(match: re.Match[str]) -> str:
        lines = []
        for line in match[1].splitlines(keepends=True):
            entry = re.match(r"^\s*([^\s/]+)/\s", line)
            if entry and entry[1] not in top_folders:
                continue
            lines.append(line)
        return '<pre class="tree">' + "".join(lines) + "</pre>"

    return re.sub(r'<pre class="tree">(.*?)</pre>', keep_tree_line, template, flags=re.S)


def build(root: Path) -> str:
    root = root.resolve()
    files = source_files(root)
    contents = {p.relative_to(root).as_posix(): p.read_bytes().decode("utf-8") for p in files}
    folders = {parent.as_posix() for name in contents for parent in Path(name).parents if parent.as_posix() != "."}
    known = set(contents) | folders
    catalog = []
    for name, text in contents.items():
        match = re.search(r"^#\s+(.+)$", text, re.M) if name.endswith(".md") else None
        title = match[1] if match else Path(name).name
        if name.endswith(".md"):
            body, headings = markdown(text, root / name, root, known)
        else:
            body = '<h1>{}</h1><pre><code>{}</code></pre>'.format(html.escape(title), html.escape(text))
            headings = []
        catalog.append({"path": name, "title": title, "kind": category(name), "html": body, "headings": headings})
    for name in sorted(folders):
        children = sorted(n for n in known if n != name and Path(n).parent.as_posix() == name)
        body = '<h1>{}</h1><ul>{}</ul>'.format(html.escape(name + "/"), ''.join('<li><a href="{}">{}</a></li>'.format(html.escape(route(child), quote=True), html.escape(Path(child).name + ("/" if child in folders else ""))) for child in children))
        catalog.append({"path": name, "title": name + "/", "kind": "目录", "html": body, "headings": []})
    template = prune_template((root / "templates/architecture.html").read_text(encoding="utf-8"), known)
    digest = hashlib.sha256((template + json.dumps(contents, ensure_ascii=False, sort_keys=True)).encode()).hexdigest()[:12]
    payload = json.dumps(catalog, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c").replace("&", "\\u0026")
    skill_count = sum(name.endswith("/SKILL.md") for name in contents)
    tool_count = sum(name.startswith("tools/") and name.endswith(".py") for name in contents)
    replacements = {"__CATALOG_JSON__": payload, "__SNAPSHOT__": digest,
                    "__SKILL_COUNT__": str(skill_count),
                    "__TOOL_COUNT__": str(tool_count)}
    page = re.sub("|".join(re.escape(token) for token in replacements),
                  lambda match: replacements[match[0]], template)
    if not skill_count and not tool_count:
        page = page.replace("<p>0 个 Skill · 0 个工具</p>", "")
    return page


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="method repository root")
    parser.add_argument("--output", type=Path, help="default: <root>/architecture.html")
    parser.add_argument("--check", action="store_true", help="check freshness without writing")
    args = parser.parse_args()
    output = args.output or args.root / "architecture.html"
    rendered = build(args.root)
    if args.check:
        if not output.is_file() or output.read_text(encoding="utf-8") != rendered:
            print("Guide is stale: run python3 tools/build_guide.py")
            return 1
        print("Guide is up to date")
        return 0
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(rendered.encode("utf-8"))
    print("Built offline guide: {}".format(output.name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

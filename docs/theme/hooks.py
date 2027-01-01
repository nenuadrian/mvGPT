"""Hooks for the website, named in mkdocs.yml.

- Add a hash of each stylesheet and script to its address.
- Replace <!-- diagram: name --> with the SVG from diagrams.py, and draw the one that a page's front matter names.
- Replace <!-- pages --> with the pages of the navigation and the descriptions in their front matter.
- Give the home page the rows of notebooks.md and the words that drift behind its hero.
- Point links that leave docs/ at GitHub, and link the paths in the text to their files there.
- Mark the tables with the shape they take on a phone (tables.py)."""

import hashlib
import logging
import posixpath
import re
import subprocess
import sys
from html import unescape
from pathlib import Path, PurePosixPath
from urllib.parse import quote

from mkdocs.utils import meta

sys.path.insert(0, str(Path(__file__).parent))
import diagrams as drawings  # noqa: E402
import tables  # noqa: E402

REPOSITORY = "https://github.com/nenuadrian/mvGPT/"
GITHUB = REPOSITORY + "blob/main/"
log = logging.getLogger("mkdocs.hooks.website")
# The paths of the repository.
PATHS = set()

# A Markdown link or image's target, up to its closing bracket or its title.
LINK = re.compile(r"(\]\()([^)\s]+)")
DIAGRAM = re.compile(r"<!--\s*diagram:\s*([a-z]+)\s*-->")
LISTING = re.compile(r"<!--\s*pages\s*-->")
# A row of notebooks.md with its number, the title and the video, the page, and the notebook in Colab.
NOTEBOOK = re.compile(
    r"^\| (?P<number>\d+) \| \[(?P<title>.+?)\]\((?P<video>\S+)\) \| \[(?P<label>.+?)\]\((?P<page>\S+)\) "
    r"\| \[Colab\]\((?P<colab>\S+/(?P<id>[\w-]+)\.ipynb)\) \|$",
    re.M,
)
# Parts of a page whose code stays as it is, or a path on its own.
CODE = re.compile(r"<(a|pre|h[1-6])\b.*?</\1>|<code>([^<\s]+/[^<\s]*)</code>", re.S)
TO_GITHUB = re.compile(rf'<a (?![^>]*\btarget=)(?=[^>]*\bhref="{re.escape(REPOSITORY)}(?:blob|tree)/)')
# (page of the diagram, linked page, heading), checked in on_post_build.
HEADINGS = []


def listed(root):
    """The files of the repository, and their folders."""
    try:
        found = subprocess.run(["git", "-C", str(root), "ls-files"], check=True, capture_output=True, text=True).stdout
        files = found.splitlines()
    except (OSError, subprocess.CalledProcessError):
        files = [p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()]
    return set(files) | {f"{folder}/" for file in files for folder in PurePosixPath(file).parents if folder.name}


def link_code(html):
    """Links the paths in <code>, such as mvgpt/model.py, to GitHub, and has the links there open in a new tab."""

    def link(match):
        path = unescape(match.group(2) or "").removeprefix("./")
        if f"{path}/" in PATHS:
            path += "/"
        if path not in PATHS:
            return match.group(0)
        kind = "tree" if path.endswith("/") else "blob"
        return f'<a href="{REPOSITORY}{kind}/main/{quote(path.rstrip("/"))}">{match.group(0)}</a>'

    return TO_GITHUB.sub('<a target="_blank" rel="noopener" ', CODE.sub(link, html))


def hashed(docs, path):
    return f"{path}?v={hashlib.sha256((docs / path).read_bytes()).hexdigest()[:10]}"


def listing(nav, docs):
    """The sections of the navigation, with the pages and what each is about."""
    lines = []

    def walk(items, level):
        for item in items:
            ((title, target),) = item.items()
            if isinstance(target, list):
                lines.extend(["", f"{'#' * level} {title}", ""])
                walk(target, level + 1)
            elif level > 3:
                _, front = meta.get_data((docs / target).read_text(encoding="utf-8"))
                if "description" not in front:
                    log.warning("%s has no description in its front matter", target)
                lines.append(f"- [{title}]({target})<br>{front.get('description', '')}")

    walk(nav, 3)
    return "\n".join(lines)


def on_config(config):
    global PATHS
    docs = Path(config["docs_dir"])
    PATHS = listed(Path(config["config_file_path"]).parent)
    for kind in ("extra_css", "extra_javascript"):
        config[kind] = [hashed(docs, path) for path in config[kind]]
    return config


def on_pre_build(config):
    HEADINGS.clear()


def on_page_markdown(markdown, page, config, files):
    folder = posixpath.dirname(page.file.src_uri)
    docs = Path(config["docs_dir"])
    if page.is_homepage:
        rows = (docs / "notebooks.md").read_text(encoding="utf-8")
        page.meta["notebooks"] = [row.groupdict() for row in NOTEBOOK.finditer(rows)][::-1]
        page.meta["words"] = (docs / "theme" / "stories.txt").read_text(encoding="utf-8").split()
    markdown = LISTING.sub(lambda _: listing(config["nav"], docs), markdown)

    def outside(match):
        target = match.group(2)
        if re.match(r"[a-z]+:|#|/", target):
            return match.group(0)
        path, hash_, anchor = target.partition("#")
        inside = posixpath.normpath(posixpath.join(folder, path))
        file = None if inside.startswith("../") else files.get_file_from_path(inside)
        if file is not None and not file.inclusion.is_excluded():
            return match.group(0)
        repository = posixpath.normpath(posixpath.join("docs", inside))
        return match.group(1) + GITHUB + repository + hash_ + anchor

    return LINK.sub(outside, markdown)


def on_page_content(html, page, config, files):
    def link(target):
        path, _, heading = target.partition("#")
        file = files.get_file_from_path(path)
        if file is None:
            log.warning("%s: a diagram links to %s, which isn't a page of the docs", page.file.src_uri, path)
            return target
        if heading:
            HEADINGS.append((page.file.src_uri, file, heading))
        return file.url_relative_to(page.file) + ("#" + heading if heading else "")

    if "diagram" in page.meta:
        page.meta["drawing"] = drawings.html(page.meta["diagram"], link)

    def draw(match):
        name = match.group(1)
        if name not in drawings.DIAGRAMS and name not in drawings.FLOWS:
            log.warning("%s asks for the diagram %s, which diagrams.py doesn't have", page.file.src_uri, name)
            return match.group(0)
        return drawings.html(name, link)

    return DIAGRAM.sub(draw, tables.mark(link_code(html)))


def on_post_build(config):
    for source, file, heading in HEADINGS:
        written = (Path(config["site_dir"]) / file.dest_uri).read_text(encoding="utf-8")
        if f'id="{heading}"' not in written:
            log.warning("%s: a diagram links to %s#%s, a heading the page doesn't have", source, file.src_uri, heading)

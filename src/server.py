"""
Serveur Web pour le clone OEIS.
- Convertit à la volée les fichiers Markdown des séquences en HTML.
- Génère automatiquement le fichier Markdown après modification de la base.
- Fournit une barre de recherche inspirée de hints.html et une console de test interactive.
"""

import os
import re
import json
import sqlite3
import datetime
import html
from html.parser import HTMLParser
import time
import urllib.parse
import urllib.request
import urllib.error
import markdown
from fastapi import FastAPI, HTTPException, Request, Form, Response
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

import sys
import pygments
from pygments.lexers import get_lexer_by_name, TextLexer
from pygments.formatters import HtmlFormatter

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from execution_env import (
    gap_env,
    haskell_env,
    html_env,
    julia_env,
    macaulay2_env,
    mathematica_env,
    matlab_env,
    maxima_env,
    octave_env,
    pari_env,
    python_env,
    r_env,
    sagemath_env,
    scala_env,
    sequence_env,
    singular_env,
)

EXECUTION_ENVIRONMENTS = {
    "python": python_env,
    "py": python_env,
    "sequence": sequence_env,
    "matlab": matlab_env,
    "octave": octave_env,
    "mathematica": mathematica_env,
    "mma": mathematica_env,
    "wolfram": mathematica_env,
    "sagemath": sagemath_env,
    "sage": sagemath_env,
    "maxima": maxima_env,
    "pari": pari_env,
    "gp": pari_env,
    "pari/gp": pari_env,
    "gap": gap_env,
    "r": r_env,
    "singular": singular_env,
    "macaulay2": macaulay2_env,
    "m2": macaulay2_env,
    "html": html_env,
    "haskell": haskell_env,
    "hs": haskell_env,
    "julia": julia_env,
    "jl": julia_env,
    "scala": scala_env,
}
from markdown_generator import (
    generate_sequence_markdown,
    DEFAULT_DB_PATH,
    DEFAULT_OUTPUT_DIR,
    ensure_db_schema,
    extract_author_and_date,
    strip_comments_from_code,
    normalize_seq_id,
    classify_code_type,
)
from auth import (
    SESSION_COOKIE_NAME,
    SESSION_TTL_DAYS,
    authenticate_user,
    create_session,
    delete_session,
    get_user_by_session,
    register_user,
)
from search_engine import OEISSearchEngine
from i18n import (
    resolve_language,
    t,
    LANGUAGE_NAMES,
    LANGUAGE_URL_PARAM,
    build_language_switch_url,
)

app = FastAPI(title="OEIS Python Clone", version="1.0.0")

ROOT_DIR = os.path.dirname(SRC_DIR) if os.path.exists(os.path.join(os.path.dirname(SRC_DIR), 'oeis.db')) or os.path.exists(os.path.join(os.path.dirname(SRC_DIR), 'seq')) else SRC_DIR
DB_PATH = os.path.join(ROOT_DIR, 'oeis.db')
SEQUENCES_DIR = os.path.join(ROOT_DIR, 'seq')
SCHEMA_SQL_PATH = os.path.join(ROOT_DIR, 'create.sql')
search_engine = OEISSearchEngine(DB_PATH)

# Système de péremption des pages générées :
# - Toute page générée avant cette date (ou avant la dernière modification de create.sql)
#   est automatiquement regénérée lors de sa première consultation.
# - Toute page âgée de plus de PAGE_MAX_AGE_DAYS jours (1 mois) est également regénérée.
PAGE_EXPIRATION_EPOCH = datetime.datetime(2026, 12, 26, 16, 15, 0, tzinfo=datetime.timezone.utc)
PAGE_MAX_AGE_DAYS = 30
_SCHEMA_INITIALIZED = False


def get_schema_expiration_timestamp() -> float:
    """Retourne l'horodatage (epoch UTC) au-delà duquel les pages .md doivent être regénérées."""
    cutoff = PAGE_EXPIRATION_EPOCH.timestamp()
    try:
        if os.path.exists(SCHEMA_SQL_PATH):
            cutoff = max(cutoff, os.path.getmtime(SCHEMA_SQL_PATH))
    except OSError:
        pass
    return cutoff


def is_sequence_page_stale(md_file_path: str, now_ts: float | None = None) -> bool:
    """
    Indique si le fichier Markdown d'une séquence est périmé et doit être regénéré :
    - absent
    - antérieur à la date de péremption / dernier changement de schéma (create.sql)
    - âgé de plus de PAGE_MAX_AGE_DAYS jours (30 jours)
    """
    if not os.path.exists(md_file_path):
        return True
    try:
        mtime = os.path.getmtime(md_file_path)
    except OSError:
        return True
    if mtime < get_schema_expiration_timestamp():
        return True
    current_ts = datetime.datetime.now(datetime.timezone.utc).timestamp() if now_ts is None else now_ts
    return (current_ts - mtime) > (PAGE_MAX_AGE_DAYS * 86400)


def get_db():
    global _SCHEMA_INITIALIZED
    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    conn.row_factory = sqlite3.Row
    if not _SCHEMA_INITIALIZED:
        ensure_db_schema(conn)
        _SCHEMA_INITIALIZED = True
    return conn


def get_current_user_from_request(request: Request | None) -> dict | None:
    """Retourne l'utilisateur connecté d'après le cookie de session, ou None."""
    if not request:
        return None
    try:
        token = request.cookies.get(SESSION_COOKIE_NAME)
    except Exception:
        return None
    if not token:
        return None
    conn = get_db()
    try:
        return get_user_by_session(conn, token)
    except Exception:
        return None
    finally:
        conn.close()


def _render_safe_user_markdown(md_text: str) -> str:
    """Convertit un contenu Markdown utilisateur en HTML sans autoriser de balises HTML brutes."""
    if not md_text or not md_text.strip():
        return ""
    # Échappe les balises HTML brutes tout en préservant les citations Markdown (`> `)
    escaped = re.sub(r"<([a-zA-Z/!?][^>]*)>", lambda m: f"&lt;{m.group(1)}&gt;", md_text)
    return markdown.markdown(escaped, extensions=["fenced_code", "tables"])


_OEIS_USER_PAGE_CACHE: dict[str, tuple[float, str | None]] = {}
_OEIS_USER_PAGE_CACHE_TTL = 3600.0


class _OeisWikiHtmlToMarkdown(HTMLParser):
    """Convertit le fragment HTML `.mw-parser-output` d'une page User: d'oeis.org en Markdown propre."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._link_stack: list[tuple[str, list[str]]] = []
        self._list_stack: list[str] = []
        self._in_pre = False
        self._skip_depth = 0

    def _emit(self, text: str) -> None:
        if self._skip_depth > 0:
            return
        if self._link_stack:
            self._link_stack[-1][1].append(text)
        else:
            self.parts.append(text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attr_map = dict(attrs)
        cls = attr_map.get("class") or ""
        if tag in ("script", "style", "noscript") or "mw-editsection" in cls or "toc" in cls.split():
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            level = int(tag[1])
            self._emit(f"\n\n{'#' * level} ")
        elif tag == "p":
            self._emit("\n\n")
        elif tag == "br":
            self._emit("  \n")
        elif tag in ("ul", "ol"):
            self._list_stack.append(tag)
            self._emit("\n")
        elif tag == "li":
            indent = "  " * max(0, len(self._list_stack) - 1)
            bullet = "1. " if (self._list_stack and self._list_stack[-1] == "ol") else "- "
            self._emit(f"\n{indent}{bullet}")
        elif tag in ("b", "strong"):
            self._emit("**")
        elif tag in ("i", "em"):
            self._emit("*")
        elif tag == "code" and not self._in_pre:
            self._emit("`")
        elif tag == "pre":
            self._in_pre = True
            self._emit("\n\n```\n")
        elif tag == "blockquote":
            self._emit("\n\n> ")
        elif tag == "a":
            href = (attr_map.get("href") or "").strip()
            if href.startswith("/"):
                href = f"https://oeis.org{href}"
            self._link_stack.append((href, []))

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if self._skip_depth > 0:
            if tag in ("script", "style", "noscript", "span", "div"):
                self._skip_depth = max(0, self._skip_depth - 1)
            return
        if tag in ("h1", "h2", "h3", "h4", "h5", "h6", "p", "blockquote"):
            self._emit("\n")
        elif tag in ("ul", "ol"):
            if self._list_stack:
                self._list_stack.pop()
            self._emit("\n")
        elif tag in ("b", "strong"):
            self._emit("**")
        elif tag in ("i", "em"):
            self._emit("*")
        elif tag == "code" and not self._in_pre:
            self._emit("`")
        elif tag == "pre":
            self._in_pre = False
            self._emit("\n```\n\n")
        elif tag == "a" and self._link_stack:
            href, buf = self._link_stack.pop()
            label = "".join(buf).strip()
            if href and label:
                if label == href:
                    self._emit(href)
                else:
                    self._emit(f"[{label}]({href})")
            elif label:
                self._emit(label)

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if not self._in_pre:
            data = data.replace("\xa0", " ")
        self._emit(data)

    def get_markdown(self) -> str:
        raw = "".join(self.parts)
        raw = re.sub(r"[ \t]+\n", "\n", raw)
        raw = re.sub(r"\n{3,}", "\n\n", raw)
        return raw.strip()


def extract_oeis_wiki_page_markdown(page_html: str) -> str | None:
    """Extrait et convertit en Markdown le corps `.mw-parser-output` d'une page HTML OeisWiki."""
    if not page_html or "noarticletext" in page_html:
        return None
    m_start = re.search(r'<div[^>]*class="[^"]*mw-parser-output[^"]*"[^>]*>', page_html, re.IGNORECASE)
    if not m_start:
        return None
    fragment = page_html[m_start.end():]
    # Coupe avant printfooter / catlinks / fin du contenu MediaWiki
    for marker in ('<div class="printfooter"', '<div id="catlinks"', '<!-- end content -->'):
        idx = fragment.find(marker)
        if idx != -1:
            fragment = fragment[:idx]
            break
    # Retire le dernier </div> fermant mw-parser-output si présent
    fragment = re.sub(r"</div>\s*$", "", fragment.strip())
    parser = _OeisWikiHtmlToMarkdown()
    parser.feed(fragment)
    md = parser.get_markdown()
    return md if md else None


def fetch_oeis_user_wiki_markdown(display_name: str, timeout: int = 5, force_refresh: bool = False) -> str | None:
    """
    Télécharge la page officielle https://oeis.org/wiki/User:<Nom> si elle existe
    et retourne son contenu converti en Markdown (ou None si inexistante / inaccessible).
    """
    clean = (display_name or "").strip()
    if not clean:
        return None
    user_slug = "_".join(clean.split())
    now = time.time()
    if not force_refresh and user_slug in _OEIS_USER_PAGE_CACHE:
        cached_ts, cached_md = _OEIS_USER_PAGE_CACHE[user_slug]
        if (now - cached_ts) < _OEIS_USER_PAGE_CACHE_TTL:
            return cached_md

    url = f"https://oeis.org/wiki/User:{urllib.parse.quote(user_slug, safe='._-')}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; OEIS-Clone/1.0)"},
    )
    md_content: str | None = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if getattr(resp, "status", 200) == 200:
                body = resp.read().decode("utf-8", errors="replace")
                md_content = extract_oeis_wiki_page_markdown(body)
    except Exception:
        md_content = None

    _OEIS_USER_PAGE_CACHE[user_slug] = (now, md_content)
    return md_content


def render_page(title: str, content_html: str, query: str = "", seq_id: str = "", lang: str = "en", request: Request = None) -> str:
    """Génère le gabarit HTML complet avec le design moderne inspiré d'OEIS et support multilingue."""
    if request is not None and lang == "en":
        lang = resolve_language(request)

    try:
        current_url = str(request.url) if request else "/"
    except Exception:
        current_url = "/"
    lang_flags = {
        "en": '<svg class="lang-flag" viewBox="0 0 60 36" width="22" height="15" aria-hidden="true"><clipPath id="uk"><rect width="60" height="36" rx="3"/></clipPath><g clip-path="url(#uk)"><rect width="60" height="36" fill="#012169"/><path d="M0,0 L60,36 M60,0 L0,36" stroke="#fff" stroke-width="7"/><path d="M0,0 L60,36 M60,0 L0,36" stroke="#C8102E" stroke-width="4"/><path d="M30,0 V36 M0,18 H60" stroke="#fff" stroke-width="11"/><path d="M30,0 V36 M0,18 H60" stroke="#C8102E" stroke-width="6"/></g></svg>',
        "fr": '<svg class="lang-flag" viewBox="0 0 60 36" width="22" height="15" aria-hidden="true"><clipPath id="fr"><rect width="60" height="36" rx="3"/></clipPath><g clip-path="url(#fr)"><rect width="20" height="36" fill="#002395"/><rect x="20" width="20" height="36" fill="#fff"/><rect x="40" width="20" height="36" fill="#ED2939"/></g></svg>',
        "de": '<svg class="lang-flag" viewBox="0 0 60 36" width="22" height="15" aria-hidden="true"><clipPath id="de"><rect width="60" height="36" rx="3"/></clipPath><g clip-path="url(#de)"><rect width="60" height="12" fill="#000"/><rect y="12" width="60" height="12" fill="#DD0000"/><rect y="24" width="60" height="12" fill="#FFCE00"/></g></svg>',
        "es": '<svg class="lang-flag" viewBox="0 0 60 36" width="22" height="15" aria-hidden="true"><clipPath id="es"><rect width="60" height="36" rx="3"/></clipPath><g clip-path="url(#es)"><rect width="60" height="9" fill="#AA151B"/><rect y="9" width="60" height="18" fill="#F1BF00"/><rect y="27" width="60" height="9" fill="#AA151B"/></g></svg>',
    }
    lang_links = []
    for code in ("en", "fr", "de", "es"):
        is_active = " active" if code == lang else ""
        href = build_language_switch_url(current_url, code)
        label = LANGUAGE_NAMES[code]
        lang_links.append(
            f'<a href="{href}" class="lang-link{is_active}" title="{label}" aria-label="{label}">{lang_flags[code]}</a>'
        )
    lang_selector_html = f'<div class="lang-selector">{"".join(lang_links)}</div>'

    current_user = get_current_user_from_request(request)
    if current_user:
        user_url = "/author/" + urllib.parse.quote(current_user["username"], safe="")
        logout_label = "Déconnexion" if lang == "fr" else "Log out"
        auth_nav_html = (
            f'<div class="auth-nav">'
            f'<a href="{user_url}" class="auth-link auth-user">&#128100; {html.escape(current_user["username"])}</a>'
            f'<form action="/logout" method="POST" style="display:inline;margin:0;">'
            f'<button type="submit" class="auth-link auth-logout">{logout_label}</button>'
            f'</form>'
            f'</div>'
        )
    else:
        login_label = "Connexion" if lang == "fr" else "Log in"
        register_label = "Inscription" if lang == "fr" else "Register"
        auth_nav_html = (
            f'<div class="auth-nav">'
            f'<a href="/login" class="auth-link">{login_label}</a>'
            f'<a href="/register" class="auth-link auth-primary">{register_label}</a>'
            f'</div>'
        )

    lang_hidden = f'<input type="hidden" name="language" value="{LANGUAGE_URL_PARAM.get(lang, lang)}">' if lang != "en" else ""
    hints_url = f"/hints.html?language={LANGUAGE_URL_PARAM.get(lang, lang)}" if lang != "en" else "/hints.html"
    home_url = f"/?language={LANGUAGE_URL_PARAM.get(lang, lang)}" if lang != "en" else "/"

    return f"""<!DOCTYPE html>
<html lang="{lang}">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title} - {t("app_title", lang)}</title>
    <link rel="ai-catalog" href="/.well-known/ai-catalog.json">
    <link rel="api-catalog" href="/.well-known/api-catalog">
    <!-- MathJax pour rendu des formules LaTeX -->
    <script src="https://polyfill.io/v3/polyfill.min.js?features=es6"></script>
    <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
    <style>
        :root {{
            --bg-body: #f8fafc;
            --bg-card: #ffffff;
            --text-main: #1e293b;
            --text-muted: #64748b;
            --primary: #0284c7;
            --primary-hover: #0369a1;
            --oeis-blue: #034f84;
            --oeis-header-bg: #e6f0fa;
            --border-color: #cbd5e1;
            --code-bg: #f1f5f9;
            --highlight: #fef08a;
        }}

        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }}

        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            background-color: var(--bg-body);
            color: var(--text-main);
            line-height: 1.6;
            overflow-x: hidden;
        }}

        /* Header Style OEIS */
        header {{
            background: linear-gradient(180deg, #dbeafe 0%, #eff6ff 100%);
            border-bottom: 2px solid #93c5fd;
            padding: 1rem 2rem;
        }}

        .header-top {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            max-width: 1200px;
            margin: 0 auto 0.8rem auto;
        }}

        .logo-area {{
            display: flex;
            align-items: center;
            gap: 1rem;
            text-decoration: none;
            color: var(--oeis-blue);
        }}

        .logo-icon {{
            background: var(--oeis-blue);
            color: white;
            font-weight: 800;
            font-size: 1.4rem;
            padding: 0.3rem 0.7rem;
            border-radius: 6px;
            letter-spacing: 1px;
        }}

        .logo-text h1 {{
            font-size: 1.3rem;
            font-weight: 700;
            line-height: 1.2;
        }}

        .logo-text span {{
            font-size: 0.8rem;
            color: var(--text-muted);
        }}

        /* Language Selector in Header */
        .lang-selector {{
            display: flex;
            align-items: center;
            gap: 0.35rem;
            font-size: 0.8rem;
            flex-wrap: wrap;
        }}

        .lang-link {{
            display: inline-flex;
            align-items: center;
            justify-content: center;
            padding: 0.22rem 0.28rem;
            border-radius: 5px;
            text-decoration: none;
            background: rgba(255, 255, 255, 0.75);
            border: 1px solid #bfdbfe;
            transition: all 0.15s ease;
            opacity: 0.78;
        }}

        .lang-link:hover {{
            background: #dbeafe;
            border-color: var(--oeis-blue);
            opacity: 1;
            text-decoration: none;
        }}

        .lang-link.active {{
            background: #ffffff;
            border: 2px solid var(--oeis-blue);
            opacity: 1;
            box-shadow: 0 0 0 1px rgba(3, 79, 132, 0.2);
        }}

        .lang-flag {{
            display: block;
            border-radius: 2px;
        }}

        /* Search Bar */
        .search-container {{
            max-width: 1200px;
            margin: 0 auto;
        }}

        .search-form {{
            display: flex;
            gap: 0.5rem;
        }}

        .search-input {{
            flex: 1;
            padding: 0.65rem 1rem;
            font-size: 1rem;
            border: 2px solid #93c5fd;
            border-radius: 6px;
            outline: none;
            transition: border-color 0.2s;
        }}

        .search-input:focus {{
            border-color: var(--primary);
            box-shadow: 0 0 0 3px rgba(2, 132, 199, 0.2);
        }}

        .search-btn {{
            background-color: var(--primary);
            color: white;
            border: none;
            padding: 0 1.5rem;
            font-size: 0.95rem;
            font-weight: 600;
            border-radius: 6px;
            cursor: pointer;
            transition: background 0.2s;
        }}

        .search-btn:hover {{
            background-color: var(--primary-hover);
        }}

        .search-hints-row {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-top: 0.35rem;
            font-size: 0.78rem;
            flex-wrap: wrap;
            gap: 0.5rem;
        }}

        .search-hints {{
            font-size: 0.78rem;
            color: var(--text-muted);
        }}

        .search-hints-action a {{
            color: var(--primary);
            text-decoration: none;
            font-size: 0.82rem;
            font-weight: 600;
            white-space: nowrap;
        }}

        .search-hints-action a:hover {{
            text-decoration: underline;
        }}

        /* Main Content Container */
        main {{
            max-width: 1200px;
            margin: 1.5rem auto;
            padding: 0 1rem;
        }}

        /* Action bar for sequence */
        .sequence-actions {{
            background: white;
            padding: 0.5rem 1rem;
            border: 1px solid var(--border-color);
            border-radius: 6px;
            margin-bottom: 1rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}

        .sequence-actions .btn-group a {{
            color: var(--primary);
            text-decoration: none;
            font-size: 0.85rem;
            margin-right: 0.8rem;
            font-weight: 500;
        }}
        .sequence-actions .btn-group a:hover {{
            text-decoration: underline;
        }}

        /* Sequence Card & Markdown Body */
        .sequence-card {{
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 8px;
            padding: 2rem;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
        }}

        .markdown-body h1 {{
            color: var(--oeis-blue);
            font-size: 1.8rem;
            border-bottom: 2px solid var(--border-color);
            padding-bottom: 0.4rem;
            margin-bottom: 0.5rem;
        }}

        .markdown-body h2 {{
            color: #334155;
            font-size: 1.25rem;
            font-weight: 600;
            margin-bottom: 1rem;
        }}

        .markdown-body h3 {{
            color: var(--oeis-blue);
            font-size: 1.05rem;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-top: 1.5rem;
            margin-bottom: 0.5rem;
            border-bottom: 1px solid #e2e8f0;
            padding-bottom: 0.2rem;
        }}

        .markdown-body h4 {{
            font-size: 0.95rem;
            color: #475569;
            margin-top: 1rem;
            margin-bottom: 0.3rem;
        }}

        .markdown-body pre {{
            background: var(--code-bg);
            border: 1px solid var(--border-color);
            border-radius: 6px;
            padding: 0.85rem 1rem;
            white-space: pre-wrap;
            word-wrap: break-word;
            overflow-wrap: anywhere;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
            font-size: 0.88rem;
            line-height: 1.45;
            margin: 0.8rem 0;
        }}

        .markdown-body pre code {{
            white-space: pre-wrap;
            word-break: break-word;
            overflow-wrap: anywhere;
            font-family: inherit;
        }}

        .markdown-body code {{
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            background: var(--code-bg);
            padding: 0.15rem 0.3rem;
            border-radius: 4px;
            font-size: 0.88rem;
        }}

        /* Pygments Syntax Highlighting pour Mathematica, Maple, Python, PARI, etc. */
        .codehilite {{
            background: #f8fafc;
            border: 1px solid var(--border-color);
            border-radius: 6px;
            margin: 0.8rem 0;
            overflow-x: auto;
        }}
        .codehilite pre {{
            background: transparent !important;
            padding: 0.85rem 1rem !important;
            margin: 0 !important;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important;
            font-size: 0.88rem !important;
            line-height: 1.45 !important;
            color: #1e293b;
        }}
        .codehilite .k, .codehilite .kd, .codehilite .kn, .codehilite .kp, .codehilite .kr {{ color: #0284c7; font-weight: 700; }}
        .codehilite .kt {{ color: #0284c7; }}
        .codehilite .na, .codehilite .nf, .codehilite .fm {{ color: #2563eb; font-weight: 700; }}
        .codehilite .nc, .codehilite .nn {{ color: #0f766e; font-weight: 700; }}
        .codehilite .s, .codehilite .sa, .codehilite .sb, .codehilite .sc, .codehilite .dl,
        .codehilite .sd, .codehilite .s2, .codehilite .se, .codehilite .sh, .codehilite .si,
        .codehilite .sx, .codehilite .sr, .codehilite .s1, .codehilite .ss {{ color: #15803d; }}
        .codehilite .m, .codehilite .mb, .codehilite .mf, .codehilite .mh, .codehilite .mi,
        .codehilite .il, .codehilite .mo {{ color: #b45309; }}
        .codehilite .o, .codehilite .ow {{ color: #334155; font-weight: 600; }}
        .codehilite .c, .codehilite .ch, .codehilite .cm, .codehilite .cp, .codehilite .cpf,
        .codehilite .c1, .codehilite .cs {{ color: #64748b; font-style: italic; }}
        .codehilite .nb, .codehilite .bp {{ color: #0369a1; }}
        .codehilite .p {{ color: #475569; }}

        /* Code Runner Buttons & Output */
        .code-runner {{
            margin: -0.4rem 0 1.2rem 0;
        }}
        .runner-controls {{
            display: flex;
            align-items: center;
            gap: 0.6rem;
            margin-top: 0.35rem;
            margin-bottom: 0.4rem;
        }}
        .btn-run {{
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            background: #0284c7;
            color: #ffffff;
            border: none;
            padding: 0.35rem 0.9rem;
            font-size: 0.82rem;
            font-weight: 600;
            border-radius: 4px;
            cursor: pointer;
            transition: background 0.15s, transform 0.1s;
        }}
        .btn-run:hover {{
            background: #0369a1;
        }}
        .btn-run:active {{
            transform: scale(0.98);
        }}
        .btn-run:disabled {{
            background: #94a3b8;
            opacity: 0.6;
            cursor: not-allowed;
        }}
        .run-status {{
            font-size: 0.82rem;
            color: var(--text-muted);
        }}
        .run-output {{
            background: #0f172a;
            color: #f8fafc;
            padding: 0.75rem 1rem;
            border-radius: 6px;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.85rem;
            line-height: 1.4;
            white-space: pre-wrap;
            word-break: break-word;
            margin-top: 0.5rem;
            border-left: 3px solid #0284c7;
            max-height: 320px;
            overflow-y: auto;
        }}

        /* Unified Code Tabs Card (PYTHON IMPLEMENTATION + PROGRAMS) */
        .code-tabs-card {{
            margin: 1.5rem 0;
            border: 1px solid var(--border-color);
            border-radius: 8px;
            background: #ffffff;
            overflow: hidden;
        }}
        .code-tabs-nav {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.25rem;
            padding: 0.5rem 0.75rem 0 0.75rem;
            background: #f1f5f9;
            border-bottom: 1px solid var(--border-color);
        }}
        .code-tab-btn {{
            background: transparent;
            border: 1px solid transparent;
            border-bottom: none;
            border-radius: 6px 6px 0 0;
            padding: 0.4rem 0.8rem;
            font-size: 0.82rem;
            font-weight: 600;
            color: var(--text-muted);
            cursor: pointer;
            text-decoration: none;
            display: inline-flex;
            align-items: center;
            transition: background 0.15s, color 0.15s;
        }}
        .code-tab-btn:hover {{
            background: #e2e8f0;
            color: var(--text-main);
        }}
        .code-tab-btn.active {{
            background: #ffffff;
            color: var(--oeis-blue);
            border-color: var(--border-color);
            margin-bottom: -1px;
            padding-bottom: calc(0.4rem + 1px);
        }}
        .code-tabs-panels {{
            padding: 0.75rem 1rem 0.25rem 1rem;
        }}
        .code-tab-panel {{
            display: none;
        }}
        .code-tab-panel.active {{
            display: block;
        }}
        .code-tab-meta {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.75rem;
            margin: 0.4rem 0 0.5rem 0;
            font-size: 0.85rem;
            color: var(--text-muted);
        }}
        .code-author-link {{
            color: var(--oeis-blue);
            font-weight: 600;
            text-decoration: none;
        }}
        .code-author-link:hover {{
            text-decoration: underline;
        }}
        .code-date-badge {{
            background: #f1f5f9;
            border: 1px solid var(--border-color);
            border-radius: 4px;
            padding: 0.1rem 0.45rem;
            font-size: 0.8rem;
            color: var(--text-muted);
        }}
        .author-header-card {{
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 8px;
            padding: 1.5rem 2rem;
            margin-bottom: 1.5rem;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
        }}
        .author-header-card h1 {{
            margin: 0;
            font-size: 1.75rem;
            color: var(--oeis-blue);
        }}
        .author-stats {{
            color: var(--text-muted);
            font-size: 0.92rem;
            margin-top: 0.25rem;
        }}
        .author-oeis-link {{
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.5rem 1rem;
            background: var(--oeis-blue);
            color: #ffffff;
            border-radius: 6px;
            text-decoration: none;
            font-size: 0.9rem;
            font-weight: 500;
        }}
        .author-oeis-link:hover {{
            background: #004182;
            color: #ffffff;
        }}
        .author-code-card {{
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 8px;
            padding: 1rem 1.25rem;
            margin-bottom: 1rem;
        }}
        .author-code-header {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
            margin-bottom: 0.65rem;
        }}
        .author-seq-link {{
            font-size: 1rem;
            font-weight: 700;
            color: var(--oeis-blue);
            text-decoration: none;
        }}
        .author-seq-link:hover {{
            text-decoration: underline;
        }}
        .author-seq-name {{
            color: var(--text-main);
            font-weight: 400;
            margin-left: 0.35rem;
        }}
        .author-code-badges {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
            align-items: center;
        }}
        .author-lang-badge {{
            background: #e0f2fe;
            color: #0369a1;
            border-radius: 4px;
            padding: 0.12rem 0.5rem;
            font-size: 0.78rem;
            font-weight: 600;
        }}
        .author-type-badge {{
            background: #f3e8ff;
            color: #6b21a8;
            border-radius: 4px;
            padding: 0.12rem 0.5rem;
            font-size: 0.78rem;
            font-weight: 500;
        }}
        .code-tabs-controls {{
            padding: 0 1rem 0.85rem 1rem;
        }}
        .seq-pagination {{
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            font-size: 0.85rem;
        }}
        .seq-pagination .page-btn {{
            display: inline-flex;
            align-items: center;
            justify-content: center;
            min-width: 1.9rem;
            height: 1.8rem;
            padding: 0 0.45rem;
            border: 1px solid var(--border-color);
            border-radius: 5px;
            background: #ffffff;
            color: var(--oeis-blue);
            text-decoration: none;
            font-weight: 600;
            transition: background 0.15s, border-color 0.15s;
        }}
        .seq-pagination .page-btn:hover {{
            background: #e6f0fa;
            border-color: var(--oeis-blue);
        }}
        .seq-pagination .page-btn.disabled {{
            opacity: 0.4;
            pointer-events: none;
            color: var(--text-muted);
        }}
        .seq-pagination .page-range {{
            color: var(--text-muted);
            padding: 0 0.35rem;
            font-variant-numeric: tabular-nums;
            white-space: nowrap;
        }}
        .code-tabs-output {{
            margin-top: 0.5rem;
        }}

        .markdown-body table {{
            width: 100%;
            border-collapse: collapse;
            margin: 1rem 0;
        }}

        .markdown-body table th, .markdown-body table td {{
            border: 1px solid var(--border-color);
            padding: 0.5rem 0.8rem;
            text-align: left;
            font-size: 0.9rem;
        }}

        .markdown-body table th {{
            background: #f8fafc;
            font-weight: 600;
        }}

        .markdown-body ul {{
            padding-left: 1.5rem;
            margin: 0.5rem 0;
        }}

        .markdown-body li {{
            margin-bottom: 0.3rem;
        }}

        .markdown-body blockquote {{
            background: #f0fdf4;
            border-left: 4px solid #22c55e;
            padding: 0.5rem 1rem;
            margin: 1rem 0;
            font-size: 0.9rem;
            color: #166534;
        }}

        /* Sequences Table (Homepage) */
        .sequences-table-container {{
            overflow-x: auto;
            margin-top: 1rem;
        }}

        .sequences-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.9rem;
        }}

        .sequences-table th, .sequences-table td {{
            border: 1px solid var(--border-color);
            padding: 0.55rem 0.75rem;
            text-align: left;
            vertical-align: top;
        }}

        .sequences-table th {{
            background: #f1f5f9;
            color: var(--oeis-blue);
            font-weight: 600;
            white-space: nowrap;
        }}

        .sequences-table tr:hover {{
            background-color: #f8fafc;
        }}

        .sequences-table .col-id {{
            white-space: nowrap;
            font-weight: 700;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        }}

        .sequences-table .col-id a {{
            color: var(--primary);
            text-decoration: none;
        }}

        .sequences-table .col-id a:hover {{
            text-decoration: underline;
        }}

        .sequences-table .col-title {{
            color: var(--text-main);
            line-height: 1.4;
        }}

        .sequences-table .col-terms {{
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.82rem;
            color: #334155;
            background: #f8fafc;
            overflow-wrap: anywhere;
            word-break: break-word;
            line-height: 1.4;
        }}

        .sequences-table .col-code {{
            text-align: center;
            font-weight: 700;
            white-space: nowrap;
            vertical-align: middle;
        }}

        .badge-code-s {{
            display: inline-block;
            background: #dbeafe;
            color: var(--oeis-blue);
            font-weight: 700;
            padding: 0.15rem 0.45rem;
            border-radius: 4px;
            font-size: 0.85rem;
            border: 1px solid #bfdbfe;
        }}

        /* Interactive Runner Box */
        .interactive-box {{
            margin-top: 2rem;
            padding: 1.2rem;
            background: #f8fafc;
            border: 1px dashed #94a3b8;
            border-radius: 8px;
        }}

        .interactive-box h4 {{
            color: var(--oeis-blue);
            margin-bottom: 0.5rem;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }}

        .test-controls {{
            display: flex;
            gap: 1rem;
            flex-wrap: wrap;
            margin-top: 0.8rem;
        }}

        .test-input-group {{
            display: flex;
            align-items: center;
            gap: 0.4rem;
        }}

        .test-input {{
            padding: 0.4rem 0.6rem;
            border: 1px solid var(--border-color);
            border-radius: 4px;
            width: 100px;
        }}

        .test-button {{
            background: var(--oeis-blue);
            color: white;
            border: none;
            padding: 0.4rem 0.8rem;
            border-radius: 4px;
            cursor: pointer;
            font-size: 0.85rem;
        }}
        .test-button:hover {{
            background: #02365c;
        }}

        .test-output {{
            margin-top: 0.8rem;
            padding: 0.6rem;
            background: white;
            border: 1px solid var(--border-color);
            border-radius: 4px;
            font-family: monospace;
            font-size: 0.9rem;
            min-height: 2.2rem;
            color: #0f172a;
        }}

        /* Écran d'attente "Please wait" pour séquences en cours de génération */
        .please-wait-card {{
            max-width: 550px;
            margin: 4rem auto;
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 3rem 2rem;
            text-align: center;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.06);
        }}

        .spinner {{
            width: 52px;
            height: 52px;
            border: 5px solid #e2e8f0;
            border-top: 5px solid var(--primary);
            border-radius: 50%;
            margin: 0 auto 1.5rem auto;
            animation: spin 1s linear infinite;
        }}

        @keyframes spin {{
            0% {{ transform: rotate(0deg); }}
            100% {{ transform: rotate(360deg); }}
        }}

        .please-wait-title {{
            font-size: 1.6rem;
            color: var(--oeis-blue);
            margin-bottom: 0.6rem;
        }}

        .please-wait-subtitle {{
            font-size: 0.95rem;
            color: var(--text-muted);
            line-height: 1.5;
            margin-bottom: 1.5rem;
        }}

        .please-wait-badge {{
            display: inline-block;
            background: #e0f2fe;
            color: #0369a1;
            font-weight: 700;
            padding: 0.5rem 1.4rem;
            border-radius: 30px;
            font-size: 1.1rem;
            letter-spacing: 0.5px;
            animation: pulse 1.6s ease-in-out infinite;
        }}

        @keyframes pulse {{
            0%, 100% {{ opacity: 1; transform: scale(1); }}
            50% {{ opacity: 0.8; transform: scale(1.03); }}
        }}

        footer {{
            text-align: center;
            padding: 2rem;
            font-size: 0.85rem;
            color: var(--text-muted);
            border-top: 1px solid var(--border-color);
            margin-top: 3rem;
        }}

        /* Auth & Profile / Program Forms */
        .header-right {{
            display: flex;
            align-items: center;
            gap: 0.75rem;
            flex-wrap: wrap;
        }}
        .auth-nav {{
            display: flex;
            align-items: center;
            gap: 0.4rem;
        }}
        .auth-link {{
            display: inline-flex;
            align-items: center;
            gap: 0.3rem;
            padding: 0.25rem 0.65rem;
            border-radius: 5px;
            font-size: 0.82rem;
            font-weight: 600;
            text-decoration: none;
            color: var(--oeis-blue);
            background: rgba(255, 255, 255, 0.85);
            border: 1px solid #bfdbfe;
            cursor: pointer;
            font-family: inherit;
        }}
        .auth-link:hover {{
            background: #dbeafe;
            text-decoration: none;
        }}
        .auth-link.auth-primary {{
            background: var(--oeis-blue);
            color: #ffffff;
            border-color: var(--oeis-blue);
        }}
        .auth-link.auth-primary:hover {{
            background: #02365c;
            color: #ffffff;
        }}
        .auth-link.auth-logout {{
            color: #b91c1c;
            border-color: #fecaca;
        }}
        .auth-link.auth-logout:hover {{
            background: #fee2e2;
        }}
        .auth-card {{
            max-width: 460px;
            margin: 2rem auto;
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 10px;
            padding: 2rem;
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.04);
        }}
        .program-form-card {{
            max-width: 780px;
            margin: 1.5rem auto;
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 10px;
            padding: 1.75rem 2rem;
        }}
        .form-group {{
            margin-bottom: 1rem;
        }}
        .form-group label {{
            display: block;
            font-size: 0.88rem;
            font-weight: 600;
            color: var(--text-main);
            margin-bottom: 0.3rem;
        }}
        .form-control {{
            width: 100%;
            padding: 0.55rem 0.75rem;
            border: 1px solid var(--border-color);
            border-radius: 6px;
            font-size: 0.92rem;
            font-family: inherit;
            background: #ffffff;
            color: var(--text-main);
        }}
        .form-control:focus {{
            outline: none;
            border-color: var(--oeis-blue);
            box-shadow: 0 0 0 2px rgba(3, 79, 132, 0.15);
        }}
        .form-control-code {{
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            min-height: 180px;
            line-height: 1.45;
        }}
        .form-error {{
            background: #fef2f2;
            border: 1px solid #fecaca;
            color: #b91c1c;
            padding: 0.6rem 0.9rem;
            border-radius: 6px;
            margin-bottom: 1rem;
            font-size: 0.88rem;
        }}
        .btn-primary {{
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.5rem 1.1rem;
            background: var(--oeis-blue);
            color: #ffffff;
            border: none;
            border-radius: 6px;
            font-size: 0.9rem;
            font-weight: 600;
            cursor: pointer;
            text-decoration: none;
        }}
        .btn-primary:hover {{
            background: #02365c;
            color: #ffffff;
        }}
        .btn-secondary {{
            display: inline-flex;
            align-items: center;
            gap: 0.3rem;
            padding: 0.35rem 0.75rem;
            background: #f1f5f9;
            color: var(--text-main);
            border: 1px solid var(--border-color);
            border-radius: 5px;
            font-size: 0.82rem;
            font-weight: 600;
            cursor: pointer;
            text-decoration: none;
        }}
        .btn-secondary:hover {{
            background: #e2e8f0;
        }}
        .btn-danger {{
            display: inline-flex;
            align-items: center;
            gap: 0.3rem;
            padding: 0.35rem 0.75rem;
            background: #fef2f2;
            color: #b91c1c;
            border: 1px solid #fecaca;
            border-radius: 5px;
            font-size: 0.82rem;
            font-weight: 600;
            cursor: pointer;
            text-decoration: none;
        }}
        .btn-danger:hover {{
            background: #fee2e2;
        }}
        .author-bio-card {{
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 8px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.5rem;
        }}
        .author-actions-bar {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            align-items: center;
        }}
        .author-code-actions {{
            display: flex;
            gap: 0.4rem;
            align-items: center;
            margin-top: 0.6rem;
        }}
    </style>
</head>
<body>
    <header>
        <div class="header-top">
            <a href="{home_url}" class="logo-area">
                <div class="logo-icon">OEIS</div>
                <div class="logo-text">
                    <h1>{t("app_title", lang)}</h1>
                    <span>{t("app_subtitle", lang)}</span>
                </div>
            </a>
            <div class="header-right">
                {lang_selector_html}
                {auth_nav_html}
            </div>
        </div>
        <div class="search-container">
            <form action="/search" method="GET" class="search-form" toolname="oeis_search" tooldescription="{t('search_tool_desc', lang)}">
                {lang_hidden}
                <input type="text" name="q" value="{query}" placeholder="{t('search_placeholder', lang)}" class="search-input" toolparamdescription="{t('search_param_desc', lang)}">
                <button type="submit" class="search-btn">{t("search_button", lang)}</button>
            </form>
            <div class="search-hints-row">
                <div class="search-hints">
                    {t("search_examples_label", lang)} <code>1, 1, 2, 3, 5, 8</code> &bull; <code>A000045</code> &bull; <code>Fibonacci</code> &bull; <code>author:Guglielmetti</code>
                </div>
                <div class="search-hints-action">
                    <a href="{hints_url}">&#128161; {t("search_hints", lang)}</a>
                </div>
            </div>
        </div>
    </header>

    <main>
        {content_html}
    </main>

    <footer>
        <p>{t("footer_text", lang)}</p>
    </footer>

    <script>
    async function testItemf(seqId) {{
        const n = document.getElementById('itemf-n').value;
        const out = document.getElementById('test-result');
        out.innerText = {json.dumps(t("eval_computing", lang))};
        try {{
            const res = await fetch(`/api/sequence/${{seqId}}/eval?itemf_n=${{n}}`);
            const data = await res.json();
            if (data.error) {{
                out.innerText = {json.dumps(t("error_prefix", lang))} + data.error;
            }} else {{
                out.innerText = `itemf(${{n}}) = ${{data.result}}`;
            }}
        }} catch(e) {{
            out.innerText = {json.dumps(t("network_error", lang))} + e.message;
        }}
    }}

    async function testContainf(seqId) {{
        const x = document.getElementById('containf-x').value;
        const out = document.getElementById('test-result');
        out.innerText = {json.dumps(t("eval_testing", lang))};
        try {{
            const res = await fetch(`/api/sequence/${{seqId}}/eval?containf_x=${{x}}`);
            const data = await res.json();
            if (data.error) {{
                out.innerText = {json.dumps(t("error_prefix", lang))} + data.error;
            }} else {{
                const belongMsg = data.result ? {json.dumps(t("belongs_to_sequence", lang))} : {json.dumps(t("not_belongs_to_sequence", lang))};
                out.innerText = `containf(${{x}}) = ${{data.result}} (${{belongMsg}})`;
            }}
        }} catch(e) {{
            out.innerText = {json.dumps(t("network_error", lang))} + e.message;
        }}
    }}

    async function runSnippet(btn) {{
        const runner = btn.closest('.code-runner');
        if (!runner) return;
        const code = runner.dataset.code || '';
        const lang = runner.dataset.lang || 'python';
        const output = runner.querySelector('.run-output');
        const status = runner.querySelector('.run-status');

        await _executeAndRender(btn, code, lang, output, status, null);
    }}

    function selectCodeTab(btn) {{
        const card = btn.closest('.code-tabs-card');
        if (!card) return;
        const idx = btn.dataset.tabIndex;
        card.querySelectorAll('.code-tab-btn').forEach(b => b.classList.toggle('active', b.dataset.tabIndex === idx));
        card.querySelectorAll('.code-tab-panel').forEach(p => p.classList.toggle('active', p.dataset.tabIndex === idx));
        const activePanel = card.querySelector('.code-tab-panel.active');
        const runBtn = card.querySelector('.btn-run');
        if (runBtn && activePanel) {{
            runBtn.disabled = activePanel.dataset.runnable !== 'true';
        }}
    }}

    async function runActiveTab(btn, seqId) {{
        const card = btn.closest('.code-tabs-card');
        if (!card) return;
        const activePanel = card.querySelector('.code-tab-panel.active');
        if (!activePanel) return;
        const code = activePanel.dataset.code || '';
        const lang = activePanel.dataset.lang || 'python';
        const output = card.querySelector('.code-tabs-output');
        const status = card.querySelector('.run-status');

        await _executeAndRender(btn, code, lang, output, status, {{max_terms: 100, timeout: 1.0, seq_id: seqId}});
    }}

    async function _executeAndRender(btn, code, lang, output, status, extraPayload) {{
        btn.disabled = true;
        if (status) status.innerText = {json.dumps(t("run_running", lang))};
        if (output) output.style.display = 'none';

        const payload = Object.assign({{code: code, language: lang}}, extraPayload || {{}});

        try {{
            const res = await fetch('/api/run_code', {{
                method: 'POST',
                headers: {{'Content-Type': 'application/json'}},
                body: JSON.stringify(payload)
            }});
            const data = await res.json();
            if (data.status === 'success' && data.mode === 'external' && data.url) {{
                window.open(data.url, '_blank', 'noopener');
            }}
            if (output) {{
                output.style.display = 'block';
                if (data.status === 'success') {{
                    output.style.color = '#f8fafc';
                    output.innerText = data.output || {json.dumps(t("run_no_output", lang))};
                }} else {{
                    output.style.color = '#f87171';
                    output.innerText = (data.error || data.output || 'Execution error');
                }}
            }}
            if (status) status.innerText = '';
        }} catch(e) {{
            if (output) {{
                output.style.display = 'block';
                output.style.color = '#f87171';
                output.innerText = {json.dumps(t("network_error", lang))} + e.message;
            }}
            if (status) status.innerText = '';
        }} finally {{
            btn.disabled = false;
        }}
    }}


    // WebMCP API tool registration for AI agents
    (function() {{
        try {{
            var mc = (typeof document !== 'undefined' && document.modelContext) || 
                     (typeof navigator !== 'undefined' && navigator.modelContext);
            if (mc && typeof mc.registerTool === 'function') {{
                mc.registerTool({{
                    name: "oeis_search",
                    description: "Search the On-Line Encyclopedia of Integer Sequences (OEIS) by numbers, keywords, or sequence ID",
                    inputSchema: {{
                        type: "object",
                        properties: {{
                            query: {{ type: "string", description: "Search query e.g. 1, 1, 2, 3, 5, 8 or A000045" }}
                        }},
                        required: ["query"]
                    }},
                    execute: async function(params) {{
                        var q = params && params.query ? encodeURIComponent(params.query) : '';
                        var res = await fetch('/api/search?q=' + q);
                        return await res.json();
                    }}
                }}).catch(function() {{}});
            }}
        }} catch (e) {{}}
    }})();
    </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index_page(request: Request = None, language: str = None, offset: int = 0):
    """Page d'accueil paginée par 50 séquences, Link headers (RFC 8288), support i18n et Markdown."""
    lang = resolve_language(request, language)
    page_size = 50
    offset = max(0, int(offset or 0))

    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM sequences")
    total_count = cursor.fetchone()[0]

    last_offset = ((total_count - 1) // page_size) * page_size if total_count > 0 else 0
    if offset > last_offset:
        offset = last_offset

    cursor.execute(
        """
        SELECT
            s.id, s.name, s.terms_preview,
            i.definition_code
        FROM sequences s
        LEFT JOIN implementations i ON s.current_implementation_id = i.id
        ORDER BY s.id ASC
        LIMIT ? OFFSET ?
        """,
        (page_size, offset),
    )
    rows = cursor.fetchall()
    conn.close()

    seq_list = []
    for r in rows:
        sid = r["id"]
        raw_terms = [term.strip() for term in (r["terms_preview"] or "").split(",") if term.strip()]
        first_20 = ", ".join(raw_terms[:20])
        has_code = bool(r["definition_code"] and r["definition_code"].strip())
        seq_list.append({
            "id": sid,
            "name": r["name"] or "",
            "terms": first_20,
            "code": "S" if has_code else "",
        })

    start_idx = offset + 1 if seq_list else 0
    end_idx = offset + len(seq_list)

    th_number = t("col_number", lang)
    th_title = t("col_title", lang)
    th_terms = t("col_terms", lang)
    th_code = t("col_code", lang)

    # Négociation de contenu Markdown pour agents
    if request:
        accept = request.headers.get("accept", "").lower()
        if "text/markdown" in accept:
            md_lines = [
                f"# {t('app_title', lang)}\n",
                f"{start_idx}-{end_idx} / {total_count}\n",
                f"| {th_number} | {th_title} | {th_terms} | {th_code} |",
                "| :--- | :--- | :--- | :---: |",
            ]
            for s in seq_list:
                md_lines.append(f"| [{s['id']}](https://oeis.drgoulu.com/{s['id']}) | {s['name']} | {s['terms']} | {s['code']} |")
            md_text = "\n".join(md_lines)
            tokens = str(len(md_text.split()) * 4 // 3)
            return Response(
                content=md_text,
                media_type="text/markdown; charset=utf-8",
                headers={"x-markdown-tokens": tokens}
            )

    def _page_url(target_offset: int) -> str:
        params = []
        if target_offset > 0:
            params.append(f"offset={target_offset}")
        if lang != "en":
            params.append(f"language={LANGUAGE_URL_PARAM[lang]}")
        return "/?" + "&".join(params) if params else "/"

    prev_offset = max(0, offset - page_size)
    next_offset = min(last_offset, offset + page_size)
    has_prev = offset > 0
    has_next = (offset + page_size) < total_count

    first_btn = (
        f'<a href="{_page_url(0)}" class="page-btn" title="1–{min(page_size, total_count)}">&#171;</a>'
        if has_prev else '<span class="page-btn disabled">&#171;</span>'
    )
    prev_btn = (
        f'<a href="{_page_url(prev_offset)}" class="page-btn" title="-{page_size}">&#8249;</a>'
        if has_prev else '<span class="page-btn disabled">&#8249;</span>'
    )
    next_btn = (
        f'<a href="{_page_url(next_offset)}" class="page-btn" title="+{page_size}">&#8250;</a>'
        if has_next else '<span class="page-btn disabled">&#8250;</span>'
    )
    last_btn = (
        f'<a href="{_page_url(last_offset)}" class="page-btn" title="{last_offset + 1}–{total_count}">&#187;</a>'
        if has_next else '<span class="page-btn disabled">&#187;</span>'
    )
    pagination_html = (
        f'<nav class="seq-pagination" aria-label="Pagination">'
        f'{first_btn}{prev_btn}'
        f'<span class="page-range"><strong>{start_idx}–{end_idx}</strong> / {total_count}</span>'
        f'{next_btn}{last_btn}'
        f'</nav>'
    )

    badge_title = t("code_badge_title", lang)
    rows_html = []
    for s in seq_list:
        code_html = f'<span class="badge-code-s" title="{badge_title}">S</span>' if s["code"] == "S" else ""
        escaped_name = html.escape(s["name"])
        seq_href = f"/{s['id']}?language={LANGUAGE_URL_PARAM[lang]}" if lang != "en" else f"/{s['id']}"
        rows_html.append(f"""
        <tr>
            <td class="col-id"><a href="{seq_href}">{s['id']}</a></td>
            <td class="col-title">{escaped_name}</td>
            <td class="col-terms">{s['terms']}</td>
            <td class="col-code">{code_html}</td>
        </tr>""")

    home_content = f"""
    <div class="sequence-card">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem; border-bottom: 1px solid var(--border-color); padding-bottom: 0.5rem; flex-wrap: wrap; gap: 0.5rem;">
            <h2 style="color: var(--oeis-blue); font-size: 1.3rem; font-weight: 700; margin: 0;">{t("sequences_heading", lang)}</h2>
            {pagination_html}
        </div>
        <div class="sequences-table-container">
            <table class="sequences-table">
                <thead>
                    <tr>
                        <th style="width: 105px;">{th_number}</th>
                        <th>{th_title}</th>
                        <th style="width: 42%;">{th_terms}</th>
                        <th style="width: 60px; text-align: center;">{th_code}</th>
                    </tr>
                </thead>
                <tbody>
                    {"".join(rows_html)}
                </tbody>
            </table>
        </div>
        <div style="display: flex; justify-content: flex-end; margin-top: 0.85rem; padding-top: 0.5rem; border-top: 1px solid var(--border-color);">
            {pagination_html}
        </div>
    </div>
    """
    headers = {
        "Link": '</.well-known/api-catalog>; rel="api-catalog", </docs>; rel="service-doc", </openapi.json>; rel="service-desc"'
    }
    response = HTMLResponse(content=render_page(t("home", lang), home_content, lang=lang, request=request), headers=headers)
    has_lang_param = False
    if request:
        try:
            has_lang_param = bool(request.query_params.get("language") or request.query_params.get("lang"))
        except Exception:
            pass
    if has_lang_param:
        response.set_cookie("language", lang, max_age=31536000, path="/")
    return response


@app.get("/hints.html", response_class=HTMLResponse)
def hints_page(request: Request = None, language: str = None):
    """Page d'aide à la recherche conforme à hints.html avec support i18n."""
    lang = resolve_language(request, language)

    hints_i18n = {
        "en": {
            "title": "Search Hints and Syntax",
            "desc": 'The search engine implements features described at <a href="https://oeis.org/hints.html" target="_blank">oeis.org/hints.html</a>.',
            "h1": "1. Number sequence search",
            "consec": "<strong>Consecutive terms</strong>: enter terms separated by commas or spaces:",
            "single_wild": "<strong>Single term wildcard (<code>_</code>)</strong>: matches any single number:",
            "subseq_wild": "<strong>Subsequence wildcard (<code>__</code>)</strong>: matches a sequence of terms:",
            "h2": "2. Field prefixes",
            "p_id": "<code>id:A000045</code>: direct sequence lookup",
            "p_auth": "<code>author:Philippe</code>: search by author name",
            "p_kw": "<code>keyword:core</code>: search by OEIS keyword",
            "h3": "3. Full-text search",
            "ft_desc": "Simple words are searched in descriptions and metadata using the FTS5 index:",
        },
        "fr": {
            "title": "Aide et syntaxe de recherche",
            "desc": 'Le moteur de recherche implémente les fonctionnalités décrites sur <a href="https://oeis.org/hints.html" target="_blank">oeis.org/hints.html</a>.',
            "h1": "1. Recherche de suites de nombres",
            "consec": "<strong>Termes consécutifs</strong> : entrez des nombres séparés par des virgules ou des espaces :",
            "single_wild": "<strong>Joker de terme unique (<code>_</code>)</strong> : correspond à n'importe quel nombre :",
            "subseq_wild": "<strong>Joker de sous-suite (<code>__</code>)</strong> : correspond à une suite de nombres :",
            "h2": "2. Préfixes de champs",
            "p_id": "<code>id:A000045</code> : accès direct à la suite",
            "p_auth": "<code>author:Philippe</code> : recherche par nom d'auteur",
            "p_kw": "<code>keyword:core</code> : recherche par mot-clé OEIS",
            "h3": "3. Recherche plein texte",
            "ft_desc": "Les mots simples sont recherchés dans les descriptions et métadonnées via l'index FTS5 :",
        },
        "de": {
            "title": "Suchhinweise und Syntax",
            "desc": 'Die Suchmaschine implementiert die auf <a href="https://oeis.org/hints.html" target="_blank">oeis.org/hints.html</a> beschriebenen Funktionen.',
            "h1": "1. Suche nach Zahlenfolgen",
            "consec": "<strong>Aufeinanderfolgende Terme</strong>: Geben Sie Zahlen getrennt durch Kommas oder Leerzeichen ein:",
            "single_wild": "<strong>Einzelner Term-Platzhalter (<code>_</code>)</strong>: entspricht einer beliebigen Zahl:",
            "subseq_wild": "<strong>Teilfolge-Platzhalter (<code>__</code>)</strong>: entspricht einer Folge von Zahlen:",
            "h2": "2. Feldpräfixe",
            "p_id": "<code>id:A000045</code>: direkter Aufruf der Folge",
            "p_auth": "<code>author:Philippe</code>: Suche nach Autorenname",
            "p_kw": "<code>keyword:core</code>: Suche nach OEIS-Schlüsselwort",
            "h3": "3. Volltextsuche",
            "ft_desc": "Einfache Wörter werden in Beschreibungen und Metadaten über den FTS5-Index durchsucht:",
        },
        "es": {
            "title": "Consejos y sintaxis de búsqueda",
            "desc": 'El motor de búsqueda implementa las funciones descritas en <a href="https://oeis.org/hints.html" target="_blank">oeis.org/hints.html</a>.',
            "h1": "1. Búsqueda de secuencias numéricas",
            "consec": "<strong>Términos consecutivos</strong>: ingrese términos separados por comas o espacios:",
            "single_wild": "<strong>Comodín de término único (<code>_</code>)</strong>: coincide con cualquier número:",
            "subseq_wild": "<strong>Comodín de subsecuencia (<code>__</code>)</strong>: coincide con una secuencia de términos:",
            "h2": "2. Prefijos de campo",
            "p_id": "<code>id:A000045</code>: búsqueda directa de secuencia",
            "p_auth": "<code>author:Philippe</code>: búsqueda por nombre de autor",
            "p_kw": "<code>keyword:core</code>: búsqueda por palabra clave de OEIS",
            "h3": "3. Búsqueda de texto completo",
            "ft_desc": "Las palabras simples se buscan en descripciones y metadatos utilizando el índice FTS5:",
        },
    }

    h = hints_i18n.get(lang, hints_i18n["en"])

    if request:
        accept = request.headers.get("accept", "").lower()
        if "text/markdown" in accept:
            md_text = (
                f"# {h['title']}\n\n"
                f"## {h['h1']}\n"
                "- Consecutive terms: `1, 1, 2, 3, 5, 8, 13`\n"
                "- Single term wildcard (`_`): `1, 2, _, 4, 5`\n"
                "- Subsequence wildcard (`__`): `1, 2, __, 8, 13`\n\n"
                f"## {h['h2']}\n"
                "- `id:A000045`: direct sequence lookup\n"
                "- `author:Philippe`: search by author name\n"
                "- `keyword:core`: search by OEIS keyword\n\n"
                f"## {h['h3']}\n"
                "- Simple words (e.g. `Fibonacci`, `prime`).\n"
            )
            tokens = str(len(md_text.split()) * 4 // 3)
            return Response(
                content=md_text,
                media_type="text/markdown; charset=utf-8",
                headers={"x-markdown-tokens": tokens}
            )

    hints_content = f"""
    <div class="sequence-card">
        <h2 style="color: var(--oeis-blue); font-size: 1.5rem; margin-bottom: 0.5rem;">{h['title']}</h2>
        <p style="color: var(--text-muted); margin-bottom: 1.5rem;">
            {h['desc']}
        </p>

        <h3 style="color: var(--oeis-blue);">{h['h1']}</h3>
        <ul>
            <li>{h['consec']}<br>
                <code>1, 1, 2, 3, 5, 8, 13</code> or <code>10946, 17711, 28657</code>
            </li>
            <li>{h['single_wild']}<br>
                <code>1, 2, _, 4, 5</code>
            </li>
            <li>{h['subseq_wild']}<br>
                <code>1, 2, __, 8, 13</code>
            </li>
        </ul>

        <h3 style="color: var(--oeis-blue); margin-top: 1.5rem;">{h['h2']}</h3>
        <ul>
            <li>{h['p_id']}</li>
            <li>{h['p_auth']}</li>
            <li>{h['p_kw']}</li>
        </ul>

        <h3 style="color: var(--oeis-blue); margin-top: 1.5rem;">{h['h3']}</h3>
        <p>{h['ft_desc']}</p>
        <ul>
            <li><code>Fibonacci</code></li>
            <li><code>square numbers</code></li>
            <li><code>prime</code></li>
        </ul>
    </div>
    """
    response = HTMLResponse(content=render_page(t("search_hints", lang), hints_content, lang=lang, request=request))
    if request and ("language" in request.query_params or "lang" in request.query_params):
        response.set_cookie("language", lang, max_age=31536000, path="/")
    return response


@app.get("/search", response_class=HTMLResponse)
def search_page(q: str = "", language: str = None, offset: int = 0, request: Request = None):
    """Recherche conforme à hints.html via OEISSearchEngine avec pagination par 50 et support i18n."""
    lang = resolve_language(request, language)
    query = q.strip()
    if not query:
        redirect_url = f"/?language={LANGUAGE_URL_PARAM[lang]}" if lang != "en" else "/"
        return RedirectResponse(url=redirect_url)

    # Si c'est un A-number direct sans préfixe
    if query.upper().startswith('A') and query[1:].isdigit():
        target_sid = query.upper()
        redirect_url = f"/{target_sid}?language={LANGUAGE_URL_PARAM[lang]}" if lang != "en" else f"/{target_sid}"
        return RedirectResponse(url=redirect_url)

    page_size = 50
    offset = max(0, int(offset or 0))

    # Exécution de la recherche paginée via OEISSearchEngine
    results, total_count = search_engine.search_paginated(query, limit=page_size, offset=offset)
    last_offset = ((total_count - 1) // page_size) * page_size if total_count > 0 else 0
    if offset > last_offset:
        offset = last_offset
        results, total_count = search_engine.search_paginated(query, limit=page_size, offset=offset)

    start_idx = offset + 1 if results else 0
    end_idx = offset + len(results)

    pagination_html = ""
    if total_count > page_size:
        def _search_page_url(target_offset: int) -> str:
            params = [f"q={urllib.parse.quote_plus(query)}"]
            if target_offset > 0:
                params.append(f"offset={target_offset}")
            if lang != "en":
                params.append(f"language={LANGUAGE_URL_PARAM[lang]}")
            return "/search?" + "&".join(params)

        prev_offset = max(0, offset - page_size)
        next_offset = min(last_offset, offset + page_size)
        has_prev = offset > 0
        has_next = (offset + page_size) < total_count

        first_btn = (
            f'<a href="{_search_page_url(0)}" class="page-btn" title="1–{min(page_size, total_count)}">&#171;</a>'
            if has_prev else '<span class="page-btn disabled">&#171;</span>'
        )
        prev_btn = (
            f'<a href="{_search_page_url(prev_offset)}" class="page-btn" title="-{page_size}">&#8249;</a>'
            if has_prev else '<span class="page-btn disabled">&#8249;</span>'
        )
        next_btn = (
            f'<a href="{_search_page_url(next_offset)}" class="page-btn" title="+{page_size}">&#8250;</a>'
            if has_next else '<span class="page-btn disabled">&#8250;</span>'
        )
        last_btn = (
            f'<a href="{_search_page_url(last_offset)}" class="page-btn" title="{last_offset + 1}–{total_count}">&#187;</a>'
            if has_next else '<span class="page-btn disabled">&#187;</span>'
        )
        pagination_html = (
            f'<nav class="seq-pagination" aria-label="Pagination">'
            f'{first_btn}{prev_btn}'
            f'<span class="page-range"><strong>{start_idx}–{end_idx}</strong> / {total_count}</span>'
            f'{next_btn}{last_btn}'
            f'</nav>'
        )

    header_right = pagination_html if pagination_html else (
        f'<span style="color: var(--text-muted); font-size: 0.88rem;">{t("sequences_found", lang, count=total_count)}</span>'
        if results else ""
    )

    res_html = (
        f'<div class="sequence-card">'
        f'<div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem; border-bottom: 1px solid var(--border-color); padding-bottom: 0.5rem; flex-wrap: wrap; gap: 0.5rem;">'
        f'<h2 style="color: var(--oeis-blue); font-size: 1.3rem; font-weight: 700; margin: 0;">{t("search_results_for", lang, query=html.escape(query))}</h2>'
        f'{header_right}'
        f'</div>'
    )
    if not results:
        res_html += f"""
        <p style="color: var(--text-muted); margin-top: 1rem;">
            {t("no_results_found", lang)}
        </p>
        """
    else:
        for r in results:
            score = r.get('score', 0)
            score_badge = f'<span style="background: #e0f2fe; color: #0369a1; padding: 0.2rem 0.5rem; border-radius: 4px; font-weight: 700; font-size: 0.8rem; margin-left: 0.5rem;">+{score}</span>'
            seq_href = f"/{r['id']}?language={LANGUAGE_URL_PARAM[lang]}" if lang != "en" else f"/{r['id']}"
            res_html += f"""
            <div style="border-bottom: 1px solid var(--border-color); padding: 1rem 0;">
                <div style="font-size: 1.15rem; font-weight: 700;">
                    <a href="{seq_href}" style="color: var(--primary); text-decoration: none;">{r['id']}</a> : {html.escape(r['name'])} {score_badge}
                </div>
                <div style="font-family: monospace; font-size: 0.85rem; background: var(--code-bg); padding: 0.4rem; border-radius: 4px; margin: 0.4rem 0; overflow-wrap: anywhere; word-break: break-word;">
                    {r['terms']}
                </div>
                <div style="font-size: 0.82rem; color: #16a34a; font-weight: 500;">&check; {r.get('match_desc', '')}</div>
            </div>
            """
        if pagination_html:
            res_html += f'<div style="display: flex; justify-content: flex-end; margin-top: 0.85rem; padding-top: 0.5rem;">{pagination_html}</div>'
    res_html += '</div>'
    response = HTMLResponse(content=render_page(t("search_results_title", lang, query=query), res_html, query=query, lang=lang, request=request))
    if request and ("language" in request.query_params or "lang" in request.query_params):
        response.set_cookie("language", lang, max_age=31536000, path="/")
    return response


@app.get("/sitemap.xml")
def sitemap_xml():
    """Génère le sitemap XML canonique pour le site selon le protocole sitemaps.org."""
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT id FROM sequences ORDER BY id")
    seq_rows = cursor.fetchall()
    conn.close()

    base_url = "https://oeis.drgoulu.com"
    xml_lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">',
        f'  <url><loc>{base_url}/</loc><changefreq>daily</changefreq><priority>1.0</priority></url>',
        f'  <url><loc>{base_url}/hints.html</loc><changefreq>monthly</changefreq><priority>0.8</priority></url>',
    ]
    for row in seq_rows:
        sid = row[0]
        xml_lines.append(f'  <url><loc>{base_url}/{sid}</loc><changefreq>weekly</changefreq><priority>0.6</priority></url>')
    xml_lines.append('</urlset>')
    return Response(content="\n".join(xml_lines), media_type="application/xml; charset=utf-8")


@app.get("/.well-known/api-catalog")
def api_catalog():
    """Publie le catalogue d'API selon la RFC 9727."""
    catalog = {
        "linkset": [
            {
                "anchor": "https://oeis.drgoulu.com/",
                "service-desc": [
                    { "href": "https://oeis.drgoulu.com/openapi.json", "type": "application/json" }
                ],
                "service-doc": [
                    { "href": "https://oeis.drgoulu.com/docs", "type": "text/html" }
                ],
                "status": [
                    { "href": "https://oeis.drgoulu.com/api/search?q=1,2,3", "type": "application/json" }
                ]
            }
        ]
    }
    return Response(
        content=json.dumps(catalog, indent=2),
        media_type="application/linkset+json; charset=utf-8"
    )


@app.get("/.well-known/mcp/server-card.json")
def mcp_server_card():
    """Publie l'MCP Server Card (SEP-1649) pour la découverte par agents."""
    card = {
        "serverInfo": {
            "name": "oeis-mcp",
            "version": "1.0.0",
            "description": "On-Line Encyclopedia of Integer Sequences (OEIS) Agent MCP Server"
        },
        "endpoint": "https://oeis.drgoulu.com/mcp",
        "capabilities": {
            "tools": { "listChanged": False },
            "resources": { "subscribe": False, "listChanged": False },
            "prompts": { "listChanged": False }
        }
    }
    return Response(
        content=json.dumps(card, indent=2),
        media_type="application/json; charset=utf-8"
    )


@app.get("/.well-known/agent-skills/index.json")
def agent_skills_index():
    """Publie l'index de découverte des compétences d'agents (Agent Skills Discovery RFC)."""
    index = {
        "$schema": "https://schemas.agentskills.io/discovery/0.2.0/schema.json",
        "skills": [
            {
                "name": "oeis-lookup",
                "type": "skill-md",
                "description": "Look up integer sequences by A-number or sequence terms in the OEIS database.",
                "url": "https://oeis.drgoulu.com/hints.html",
                "digest": "sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
            }
        ]
    }
    return Response(
        content=json.dumps(index, indent=2),
        media_type="application/json; charset=utf-8"
    )


@app.get("/.well-known/ai-catalog.json")
def ai_catalog():
    """Publie le manifeste de découverte de ressources d'agents (ARD / ai-catalog)."""
    manifest = {
        "specVersion": "1.0",
        "host": {
            "displayName": "OEIS Python Clone",
            "identifier": "did:web:oeis.drgoulu.com"
        },
        "entries": [
            {
                "identifier": "urn:air:oeis.drgoulu.com:service:search",
                "displayName": "OEIS Sequence Search & Lookup",
                "type": "application/json",
                "url": "https://oeis.drgoulu.com/api/search",
                "representativeQueries": [
                    "lookup Fibonacci numbers A000045",
                    "search integer sequence 1, 1, 2, 3, 5, 8",
                    "find prime number sequence A000040"
                ]
            },
            {
                "identifier": "urn:air:oeis.drgoulu.com:server:mcp",
                "displayName": "OEIS MCP Server Card",
                "type": "application/mcp-server-card+json",
                "url": "https://oeis.drgoulu.com/.well-known/mcp/server-card.json",
                "representativeQueries": [
                    "query integer sequences via MCP",
                    "access OEIS tools"
                ]
            }
        ]
    }
    return Response(
        content=json.dumps(manifest, indent=2),
        media_type="application/json; charset=utf-8",
        headers={"Access-Control-Allow-Origin": "*"}
    )


@app.get("/.well-known/agent-card.json")
def agent_card():
    """Publie la carte d'agent A2A (Agent-to-Agent protocol)."""
    card = {
        "name": "OEIS Python Agent",
        "version": "1.0.0",
        "description": "Agent for discovering, searching, computing, and analyzing integer sequences from OEIS.",
        "supportedInterfaces": [
            {
                "url": "https://oeis.drgoulu.com/",
                "protocol": "http"
            }
        ],
        "capabilities": {
            "tools": True,
            "streaming": False
        },
        "skills": [
            {
                "id": "oeis-search",
                "name": "OEIS Search",
                "description": "Search sequences by number, terms, or keywords"
            },
            {
                "id": "oeis-evaluate",
                "name": "OEIS Sequence Evaluation",
                "description": "Compute term n or test containment for supported sequences"
            }
        ]
    }
    return Response(
        content=json.dumps(card, indent=2),
        media_type="application/json; charset=utf-8",
        headers={"Access-Control-Allow-Origin": "*"}
    )


@app.get("/auth.md", response_class=PlainTextResponse)
def auth_md():
    """Publie les métadonnées et instructions d'authentification pour agents (auth.md)."""
    content = """# auth.md

## Agent Registration

This service provides public, open-access resources and automated agent discovery.

### Registration Endpoint
No prior manual registration or token provisioning is required to interact with the OEIS APIs. Automated agents may register or self-identify by including a descriptive `User-Agent` header in HTTP requests.

### Supported Methods
- Anonymous access: `identity_types_supported: ["anonymous"]`
- Method: Direct HTTP requests without bearer token.
- Discovery: Available via A2A (`/.well-known/agent-card.json`) and MCP (`/.well-known/mcp/server-card.json`).

### Credential Use
Credentials and bearer tokens are not required. Automated agents should specify appropriate content negotiation headers (`Accept: text/markdown` or `Accept: application/json`).
"""
    return Response(
        content=content,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Type": "text/markdown; charset=utf-8"}
    )


@app.get("/robots.txt", response_class=PlainTextResponse)
def robots_txt():
    """Publie /robots.txt conforme à la RFC 9309 (Robots Exclusion Protocol)."""
    robots_file = os.path.join(ROOT_DIR, "robots.txt")
    if os.path.exists(robots_file):
        with open(robots_file, "r", encoding="utf-8") as f:
            return f.read()
    return (
        "# robots.txt for https://oeis.drgoulu.com\n"
        "# Conforms to RFC 9309\n\n"
        "User-agent: *\n"
        "Allow: /\n"
        "Allow: /hints.html\n"
        "Disallow: /api/\n"
        "Disallow: /search\n"
        "Disallow: /raw/\n"
    )


@app.get("/raw/{seq_id}.md", response_class=PlainTextResponse)
def raw_markdown(seq_id: str):
    """Retourne le contenu Markdown brut du fichier sur le disque."""
    sid = seq_id.strip().upper()
    if sid.startswith('A') and sid[1:].isdigit():
        sid = f"A{sid[1:].zfill(6)}"
    md_file_path = os.path.join(SEQUENCES_DIR, f"{sid}.md")
    if not os.path.exists(md_file_path):
        conn = get_db()
        try:
            generate_sequence_markdown(sid, conn=conn, output_dir=SEQUENCES_DIR)
        except ValueError:
            raise HTTPException(status_code=404, detail="Sequence not found.")
        finally:
            conn.close()

    with open(md_file_path, "r", encoding="utf-8") as f:
        return f.read()


def highlight_code_block(code: str, lang: str) -> str:
    """Colorise un bloc de code avec Pygments (supporte Maple, Mathematica, Python, etc.)."""
    lang_clean = lang.strip().lower() if lang else 'text'
    alias_map = {
        'mma': 'mathematica',
        'wolfram': 'mathematica',
        'pari/gp': 'pari',
        'gp': 'pari',
        'sage': 'sagemath',
        'py': 'python',
    }
    lang_clean = alias_map.get(lang_clean, lang_clean)
    try:
        lexer = get_lexer_by_name(lang_clean, stripall=True)
    except Exception:
        lexer = TextLexer()
    formatter = HtmlFormatter(cssclass='codehilite', nowrap=False)
    return pygments.highlight(code, lexer, formatter)


def _load_sequence_impl_metadata(sid: str) -> dict:
    """Charge depuis SQLite les métadonnées (auteur, date) et les programmes soumis par les utilisateurs."""
    meta = {"python_main": (None, None), "by_lang_code": {}, "user_submitted": []}
    if not sid or not os.path.exists(DB_PATH):
        return meta
    conn = None
    try:
        conn = get_db()
        cur = conn.cursor()
        row = cur.execute(
            """
            SELECT s.current_implementation_id, i.author, i.code_date, u.username
            FROM sequences s
            JOIN implementations i ON s.current_implementation_id = i.id
            LEFT JOIN users u ON i.user_id = u.id
            WHERE s.id = ?
            """,
            (sid,),
        ).fetchone()
        current_impl_id = row["current_implementation_id"] if row else None
        if row:
            meta["python_main"] = (row["author"] or row["username"], row["code_date"])
        rows = cur.execute(
            """
            SELECT id, user_id, language, author, code_date, definition_code, description
            FROM implementations
            WHERE sequence_id = ?
            """,
            (sid,),
        ).fetchall()
        for r in rows:
            lang_key = (r["language"] or "").strip().lower()
            code_val = (r["definition_code"] or "").strip()
            key = (lang_key, code_val)
            if r["author"] or r["code_date"]:
                meta["by_lang_code"][key] = (r["author"], r["code_date"])
            desc = (r["description"] or "")
            if code_val and r["user_id"] != 1 and r["id"] != current_impl_id and "from .seq" not in desc:
                meta["user_submitted"].append((lang_key, code_val, r["author"], r["code_date"]))
    except Exception:
        pass
    finally:
        if conn:
            conn.close()
    return meta


def _extract_code_tabs_from_section(section_name: str, section_body: str, db_meta: dict | None = None) -> list[dict]:
    """Extrait les blocs de code (sans commentaires), leurs libellés, auteurs et dates depuis une section Markdown."""
    tabs: list[dict] = []
    current_h4 = ""
    current_bullet = ""
    token_re = re.compile(
        r'^####\s+([^\n]+)$|^-\s+\*\*\(([^)]+)\)\*\*\s*:|```([a-zA-Z0-9_\-+]+)\n(.*?)```',
        re.MULTILINE | re.DOTALL,
    )
    for m in token_re.finditer(section_body):
        if m.group(1) is not None:
            current_h4 = m.group(1).strip().rstrip(":")
            current_bullet = ""
        elif m.group(2) is not None:
            current_bullet = m.group(2).strip()
        else:
            code_lang = m.group(3).strip().lower()
            raw_code = m.group(4).strip()
            if section_name == "PYTHON IMPLEMENTATION":
                if "auxiliary" in current_h4.lower():
                    label = "Python (Auxiliary)"
                elif "Sequence(" in raw_code:
                    label = "Python (Sequence)"
                else:
                    label = "Python"
            elif current_bullet:
                label = current_bullet
            elif current_h4 and "other" not in current_h4.lower():
                label = current_h4
            else:
                label = code_lang.capitalize()

            tab_lang = "sequence" if (code_lang in ("python", "py") and "Sequence(" in raw_code) else code_lang
            hl_lang = "python" if tab_lang == "sequence" else tab_lang

            author, code_date = extract_author_and_date(raw_code, hl_lang)
            if section_name == "PROGRAMS":
                clean_code = strip_comments_from_code(raw_code, hl_lang) or raw_code
            else:
                clean_code = raw_code

            if db_meta:
                if not author and not code_date:
                    db_entry = db_meta.get("by_lang_code", {}).get((hl_lang, clean_code.strip()))
                    if db_entry:
                        author, code_date = db_entry
                if section_name == "PYTHON IMPLEMENTATION" and not author:
                    author, code_date = db_meta.get("python_main", (None, None))

            tabs.append({
                "label": label,
                "lang": tab_lang,
                "code": clean_code,
                "author": author,
                "code_date": code_date,
            })
    return tabs


def _build_unified_programs_html(tabs: list[dict], sid: str, lang: str) -> str:
    """Construit un bloc HTML unique avec onglets, métadonnées auteur/date hors boîte de code, un seul bouton et un seul champ de résultat."""
    counts: dict[str, int] = {}
    nav_buttons: list[str] = []
    panels: list[str] = []

    for idx, tab in enumerate(tabs):
        base_label = tab["label"]
        counts[base_label] = counts.get(base_label, 0) + 1
        display_label = base_label if counts[base_label] == 1 else f"{base_label} ({counts[base_label]})"
        active_cls = " active" if idx == 0 else ""

        nav_buttons.append(
            f'<button type="button" class="code-tab-btn{active_cls}" '
            f'data-tab-index="{idx}" onclick="selectCodeTab(this)">'
            f'{html.escape(display_label)}</button>'
        )

        hl_lang = "python" if tab["lang"] == "sequence" else tab["lang"]
        highlighted = highlight_code_block(tab["code"], hl_lang)
        esc_code = html.escape(tab["code"])
        esc_lang = html.escape(tab["lang"])
        is_runnable = "true" if tab["lang"].lower() in EXECUTION_ENVIRONMENTS else "false"

        meta_parts: list[str] = []
        author = tab.get("author")
        code_date = tab.get("code_date")
        if author:
            author_url = "/author/" + urllib.parse.quote(author, safe="")
            meta_parts.append(
                f'<span class="code-author-label">&#128100; '
                f'<a href="{author_url}" class="code-author-link">{html.escape(author)}</a></span>'
            )
        if code_date:
            meta_parts.append(f'<span class="code-date-badge">&#128197; {html.escape(code_date)}</span>')
        meta_html = f'<div class="code-tab-meta">{"".join(meta_parts)}</div>' if meta_parts else ""

        panels.append(
            f'<div class="code-tab-panel{active_cls}" data-tab-index="{idx}" '
            f'data-lang="{esc_lang}" data-code="{esc_code}" data-runnable="{is_runnable}">'
            f'{meta_html}{highlighted}</div>'
        )

    first_disabled = "" if (tabs and tabs[0]["lang"].lower() in EXECUTION_ENVIRONMENTS) else " disabled"

    return f"""
<h3>Code</h3>
<div class="code-tabs-card">
    <div class="code-tabs-nav">
        {"".join(nav_buttons)}
    </div>
    <div class="code-tabs-panels">
        {"".join(panels)}
    </div>
    <div class="code-tabs-controls">
        <div class="runner-controls">
            <button type="button" class="btn-run" onclick="runActiveTab(this, '{sid}')"{first_disabled}>
                &#9654; {t("run_button", lang)} (100)
            </button>
            <span class="run-status"></span>
        </div>
        <div class="run-output code-tabs-output" style="display: none;"></div>
    </div>
</div>
"""


def render_sequence_markdown_to_html(md_text: str, sid: str, lang: str = "en") -> str:
    """
    Convertit le Markdown d'une séquence en HTML avec :
    1. Regroupement des sections PYTHON IMPLEMENTATION et PROGRAMS en un bloc à onglets unique
    2. Coloration syntaxique complète via Pygments (supportant Mathematica, Maple, Python, etc.)
    3. Affichage de l'auteur (cliquable vers /author/<nom>) et de la date hors de la boîte de code
    4. Un seul bouton d'évaluation (100 premiers termes, timeout 1s) et un seul champ résultat
    """
    has_sequence_widget = False
    db_meta = _load_sequence_impl_metadata(sid)
    section_re = re.compile(
        r'(^###\s+(PYTHON IMPLEMENTATION|PROGRAMS)\b[^\n]*\n.*?)(?=^###\s+|\Z)',
        re.MULTILINE | re.DOTALL,
    )
    extracted_tabs: list[dict] = []
    placeholder = "UNIFIED_PROGRAMS_PLACEHOLDER_TOKEN"
    replaced_first = False

    def collect_section(m):
        nonlocal replaced_first, has_sequence_widget
        sec_name = m.group(2).strip()
        sec_body = m.group(1)
        sec_tabs = _extract_code_tabs_from_section(sec_name, sec_body, db_meta=db_meta)
        if any(t_item["lang"] == "sequence" for t_item in sec_tabs):
            has_sequence_widget = True
        extracted_tabs.extend(sec_tabs)
        if not replaced_first:
            replaced_first = True
            return f"\n\n{placeholder}\n\n"
        return "\n\n"

    working_md = section_re.sub(collect_section, md_text)

    # Inclure également les programmes ajoutés en base par les utilisateurs enregistrés
    # qui ne figurent pas encore dans le fichier .md d'origine
    if db_meta and db_meta.get("user_submitted"):
        existing_keys = {
            (("python" if t_item["lang"] == "sequence" else t_item["lang"]).strip().lower(), t_item["code"].strip())
            for t_item in extracted_tabs
        }
        for db_lang, db_code, db_author, db_date in db_meta["user_submitted"]:
            if not db_code or (db_lang, db_code) in existing_keys:
                continue
            tab_lang = "sequence" if (db_lang in ("python", "py") and "Sequence(" in db_code) else db_lang
            extracted_tabs.append({
                "label": "Python (Sequence)" if tab_lang == "sequence" else db_lang.capitalize(),
                "lang": tab_lang,
                "code": db_code,
                "author": db_author,
                "code_date": db_date,
            })
            existing_keys.add((db_lang, db_code))
        if extracted_tabs and not replaced_first:
            working_md = working_md + f"\n\n{placeholder}\n\n"

    def repl_fenced(m):
        nonlocal has_sequence_widget
        code_lang = m.group(1).strip().lower()
        raw_code = m.group(2)

        if code_lang == 'text':
            esc = html.escape(raw_code.strip())
            return f'\n\n<div class="codehilite"><pre><code>{esc}</code></pre></div>\n\n'

        highlighted = highlight_code_block(raw_code.strip(), code_lang)
        is_python = code_lang in ('python', 'py')
        is_matlab = code_lang in ('matlab', 'octave')
        has_sequence = is_python and 'Sequence(' in raw_code

        if has_sequence:
            has_sequence_widget = True
            console_html = f"""
<div class="interactive-box">
    <h4>&#9881; {t("eval_console_title", lang)}</h4>
    <p style="font-size: 0.85rem; color: var(--text-muted);">
        {t("eval_console_desc", lang)}
    </p>
    <div class="test-controls">
        <div class="test-input-group">
            <label for="itemf-n">{t("compute_term_n", lang)}</label>
            <input type="number" id="itemf-n" value="10" min="0" max="1000" class="test-input">
            <button type="button" onclick="testItemf('{sid}')" class="test-button">{t("compute_itemf", lang)}</button>
        </div>
        <div class="test-input-group">
            <label for="containf-x">{t("test_value_x", lang)}</label>
            <input type="number" id="containf-x" value="55" class="test-input">
            <button type="button" onclick="testContainf('{sid}')" class="test-button">{t("test_containf", lang)}</button>
        </div>
    </div>
    <div id="test-result" class="test-output">{t("eval_result_ready", lang)}</div>
</div>
"""
            return f'\n\n{highlighted}\n{console_html}\n\n'
        elif is_python or is_matlab:
            esc_code = html.escape(raw_code.strip())
            runner_lang = 'matlab' if is_matlab else 'python'
            runner_html = f"""
<div class="code-runner" data-code="{esc_code}" data-lang="{runner_lang}">
    <div class="runner-controls">
        <button type="button" class="btn-run" onclick="runSnippet(this)">
            &#9654; {t("run_button", lang)}
        </button>
        <span class="run-status"></span>
    </div>
    <div class="run-output" style="display: none;"></div>
</div>
"""
            return f'\n\n{highlighted}\n{runner_html}\n\n'
        else:
            return f'\n\n{highlighted}\n\n'

    processed_md = re.sub(r'```([a-zA-Z0-9_\-+]+)\n(.*?)```', repl_fenced, working_md, flags=re.DOTALL)
    html_body = markdown.markdown(
        processed_md,
        extensions=[
            'markdown.extensions.extra',
            'markdown.extensions.tables',
            'markdown.extensions.toc'
        ]
    )

    if extracted_tabs:
        unified_html = _build_unified_programs_html(extracted_tabs, sid, lang)
        html_body = html_body.replace(f"<p>{placeholder}</p>", unified_html).replace(placeholder, unified_html)
        has_sequence_widget = True

    if not has_sequence_widget:
        try:
            import oeis
            if sid in oeis.oeis:
                fallback_console = f"""
<div class="interactive-box">
    <h4>&#9881; {t("eval_console_title", lang)}</h4>
    <p style="font-size: 0.85rem; color: var(--text-muted);">
        {t("eval_console_desc", lang)}
    </p>
    <div class="test-controls">
        <div class="test-input-group">
            <label for="itemf-n">{t("compute_term_n", lang)}</label>
            <input type="number" id="itemf-n" value="10" min="0" max="1000" class="test-input">
            <button type="button" onclick="testItemf('{sid}')" class="test-button">{t("compute_itemf", lang)}</button>
        </div>
        <div class="test-input-group">
            <label for="containf-x">{t("test_value_x", lang)}</label>
            <input type="number" id="containf-x" value="55" class="test-input">
            <button type="button" onclick="testContainf('{sid}')" class="test-button">{t("test_containf", lang)}</button>
        </div>
    </div>
    <div id="test-result" class="test-output">{t("eval_result_ready", lang)}</div>
</div>
"""
                html_body += "\n" + fallback_console
        except Exception:
            pass

    return html_body


@app.post("/api/run_code")
async def api_run_code(request: Request):
    """
    Exécute un bloc de code Python dans un sous-processus isolé
    avec timeout et capture de la sortie standard.
    """
    try:
        data = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"status": "error", "error": "Invalid JSON body"})

    code = data.get("code", "")
    if not code or not code.strip():
        return JSONResponse(status_code=400, content={"status": "error", "error": "No code provided"})

    env_name = (data.get("env") or data.get("language") or "").strip().lower()
    if env_name in EXECUTION_ENVIRONMENTS:
        runner = EXECUTION_ENVIRONMENTS[env_name]
    elif env_name and env_name != "auto":
        return {"status": "error", "error": f"No execution environment configured for '{env_name}'."}
    elif "Sequence(" in code:
        runner = sequence_env
    else:
        runner = python_env

    max_terms = data.get("max_terms")
    timeout = data.get("timeout")
    seq_id = data.get("seq_id")
    if max_terms is not None:
        return runner.execute_terms(
            code,
            max_terms=int(max_terms),
            timeout=float(timeout) if timeout is not None else 1.0,
            seq_id=seq_id,
        )
    return runner.execute(code, timeout=float(timeout) if timeout is not None else None)


@app.get("/api/sequence/{seq_id}/eval")
def api_eval_sequence(seq_id: str, itemf_n: int = None, containf_x: int = None):
    """
    Évalue en direct l'objet Sequence correspondant à seq_id dans le module oeis.
    """
    sid = seq_id.strip().upper()
    try:
        import oeis
        if sid not in oeis.oeis:
            return {"error": f"Sequence {sid} not found in Python module."}
        seq = oeis.oeis[sid]

        if itemf_n is not None:
            if seq.itemf:
                val = seq.itemf(itemf_n)
            else:
                val = seq[itemf_n]
            return {"sequence": sid, "type": "itemf", "n": itemf_n, "result": str(val)}

        if containf_x is not None:
            if seq.containf:
                is_in = seq.containf(containf_x)
            else:
                is_in = containf_x in seq
            return {"sequence": sid, "type": "containf", "x": containf_x, "result": bool(is_in)}

        return {"error": "Parameter itemf_n or containf_x required."}
    except Exception as e:
        return {"error": str(e)}


@app.post("/api/sequence/{seq_id}/update")
def api_update_sequence(
    seq_id: str,
    name: str = Form(None),
    definition_code: str = Form(None),
    iterf_code: str = Form(None),
    itemf_code: str = Form(None),
    containf_code: str = Form(None)
):
    """
    Met à jour une séquence dans la base de données SQLite et
    DÉCLENCHE LA RÉGÉNÉRATION IMMÉDIATE DU FICHIER MARKDOWN correspondant.
    """
    sid = seq_id.strip().upper()
    conn = get_db()
    cursor = conn.cursor()

    # 1. Mise à jour de la table sequences
    if name:
        cursor.execute("UPDATE sequences SET name = ? WHERE id = ?", (name, sid))

    # 2. Insertion d'une nouvelle implémentation
    if definition_code:
        today_str = datetime.date.today().strftime('%Y-%m-%d')
        cursor.execute("""
            INSERT INTO implementations (
                sequence_id, user_id, status, language, author, code_date, definition_code,
                iterf_code, itemf_code, containf_code, description, test_status
            ) VALUES (?, 1, 'approved', 'python', 'User', ?, ?, ?, ?, ?, ?, 'passed')
        """, (sid, today_str, definition_code, iterf_code, itemf_code, containf_code, name or ''))
        new_impl_id = cursor.lastrowid
        cursor.execute("UPDATE sequences SET current_implementation_id = ? WHERE id = ?", (new_impl_id, sid))

    conn.commit()

    # 3. CRÉATION / MISE À JOUR DU FICHIER MARKDOWN APRÈS MODIFICATION DE LA BD
    file_path, _ = generate_sequence_markdown(sid, conn=conn, output_dir=SEQUENCES_DIR)
    conn.close()

    return {
        "status": "success",
        "message": f"Sequence {sid} updated and Markdown file regenerated successfully.",
        "markdown_file": file_path
    }


@app.post("/api/create_and_serve/{seq_id}")
def api_create_and_serve(seq_id: str):
    """
    Génère le fichier Markdown pour une séquence inexistante en extrayant les données depuis OEIS,
    puis synchronise la base de données SQLite locale.
    """
    sid = seq_id.strip().upper()
    if sid.startswith('A') and sid[1:].isdigit():
        num = sid[1:]
        sid = f"A{num.zfill(6)}"
    else:
        raise HTTPException(status_code=400, detail="Invalid OEIS identifier format (expected: Axxxxxx)")

    conn = get_db()
    try:
        file_path, _ = generate_sequence_markdown(sid, conn=conn, output_dir=SEQUENCES_DIR)
        return {"status": "success", "sequence_id": sid, "markdown_file": file_path}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=f"Sequence {sid} not found on OEIS.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating {sid}: {str(e)}")
    finally:
        conn.close()


SUPPORTED_PROGRAM_LANGUAGES = [
    ("python", "Python"),
    ("maple", "Maple"),
    ("mathematica", "Mathematica"),
    ("pari", "PARI/GP"),
    ("sagemath", "SageMath"),
    ("magma", "Magma"),
    ("maxima", "Maxima"),
    ("haskell", "Haskell"),
    ("julia", "Julia"),
    ("gap", "GAP"),
    ("scala", "Scala"),
    ("c", "C"),
    ("cpp", "C++"),
    ("rust", "Rust"),
    ("go", "Go"),
    ("javascript", "JavaScript"),
    ("matlab", "MATLAB / Octave"),
    ("r", "R"),
]


def _render_login_form(lang: str, request: Request | None, error: str = "", login_val: str = "", next_url: str = "") -> HTMLResponse:
    is_fr = lang == "fr"
    title = "Connexion" if is_fr else "Log in"
    err_html = f'<div class="form-error">{html.escape(error)}</div>' if error else ""
    next_input = f'<input type="hidden" name="next" value="{html.escape(next_url)}">' if next_url else ""
    content = f"""
    <div class="auth-card">
        <h2 style="color: var(--oeis-blue); margin-bottom: 1rem;">&#128274; {title}</h2>
        {err_html}
        <form method="POST" action="/login">
            {next_input}
            <div class="form-group">
                <label for="login_id">{"Nom d'utilisateur ou email" if is_fr else "Username or email"}</label>
                <input type="text" id="login_id" name="login_id" value="{html.escape(login_val)}" required class="form-control" autofocus>
            </div>
            <div class="form-group">
                <label for="password">{"Mot de passe" if is_fr else "Password"}</label>
                <input type="password" id="password" name="password" required class="form-control">
            </div>
            <button type="submit" class="btn-primary" style="width: 100%; justify-content: center;">{title}</button>
        </form>
        <p style="margin-top: 1rem; font-size: 0.88rem; color: var(--text-muted); text-align: center;">
            {"Pas encore de compte ?" if is_fr else "No account yet?"}
            <a href="/register">{"Créer un compte" if is_fr else "Register"}</a>
        </p>
    </div>
    """
    return HTMLResponse(content=render_page(title, content, lang=lang, request=request))


def _render_register_form(lang: str, request: Request | None, error: str = "", username: str = "", email: str = "") -> HTMLResponse:
    is_fr = lang == "fr"
    title = "Inscription" if is_fr else "Register"
    err_html = f'<div class="form-error">{html.escape(error)}</div>' if error else ""
    content = f"""
    <div class="auth-card">
        <h2 style="color: var(--oeis-blue); margin-bottom: 1rem;">&#128100; {title}</h2>
        {err_html}
        <form method="POST" action="/register">
            <div class="form-group">
                <label for="username">{"Nom d'utilisateur" if is_fr else "Username"}</label>
                <input type="text" id="username" name="username" value="{html.escape(username)}" required minlength="2" maxlength="80" class="form-control" autofocus>
            </div>
            <div class="form-group">
                <label for="email">{"Adresse email" if is_fr else "Email address"}</label>
                <input type="email" id="email" name="email" value="{html.escape(email)}" required class="form-control">
            </div>
            <div class="form-group">
                <label for="password">{"Mot de passe (6 caractères min.)" if is_fr else "Password (min. 6 characters)"}</label>
                <input type="password" id="password" name="password" required minlength="6" class="form-control">
            </div>
            <div class="form-group">
                <label for="password_confirm">{"Confirmer le mot de passe" if is_fr else "Confirm password"}</label>
                <input type="password" id="password_confirm" name="password_confirm" required minlength="6" class="form-control">
            </div>
            <button type="submit" class="btn-primary" style="width: 100%; justify-content: center;">{"Créer mon compte" if is_fr else "Create account"}</button>
        </form>
        <p style="margin-top: 1rem; font-size: 0.88rem; color: var(--text-muted); text-align: center;">
            {"Déjà inscrit ?" if is_fr else "Already registered?"}
            <a href="/login">{"Se connecter" if is_fr else "Log in"}</a>
        </p>
    </div>
    """
    return HTMLResponse(content=render_page(title, content, lang=lang, request=request))


@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request = None, language: str = None, next: str = ""):
    lang = resolve_language(request, language)
    return _render_login_form(lang, request, next_url=next)


@app.post("/login", response_class=HTMLResponse)
def login_submit(
    request: Request,
    login_id: str = Form(...),
    password: str = Form(...),
    next: str = Form(""),
    language: str = None,
):
    lang = resolve_language(request, language)
    conn = get_db()
    try:
        user = authenticate_user(conn, login_id, password)
        if not user:
            err = "Identifiants invalides." if lang == "fr" else "Invalid username/email or password."
            return _render_login_form(lang, request, error=err, login_val=login_id, next_url=next)
        token = create_session(conn, user["id"])
    finally:
        conn.close()

    target = next if (next and next.startswith("/") and not next.startswith("//")) else ("/author/" + urllib.parse.quote(user["username"], safe=""))
    resp = RedirectResponse(url=target, status_code=303)
    resp.set_cookie(
        SESSION_COOKIE_NAME,
        token,
        max_age=SESSION_TTL_DAYS * 86400,
        httponly=True,
        samesite="lax",
        path="/",
    )
    return resp


@app.get("/register", response_class=HTMLResponse)
def register_page(request: Request = None, language: str = None):
    lang = resolve_language(request, language)
    return _render_register_form(lang, request)


@app.post("/register", response_class=HTMLResponse)
def register_submit(
    request: Request,
    username: str = Form(...),
    email: str = Form(...),
    password: str = Form(...),
    password_confirm: str = Form(...),
    language: str = None,
):
    lang = resolve_language(request, language)
    is_fr = lang == "fr"
    if password != password_confirm:
        err = "Les mots de passe ne correspondent pas." if is_fr else "Passwords do not match."
        return _render_register_form(lang, request, error=err, username=username, email=email)

    err_messages = {
        "invalid_username": "Nom d'utilisateur invalide (2 à 80 caractères, sans '/')." if is_fr else "Invalid username (2-80 characters, no '/').",
        "invalid_email": "Adresse email invalide." if is_fr else "Invalid email address.",
        "weak_password": "Le mot de passe doit contenir au moins 6 caractères." if is_fr else "Password must be at least 6 characters.",
        "username_taken": "Ce nom d'utilisateur est déjà pris." if is_fr else "This username is already taken.",
        "email_taken": "Cette adresse email est déjà utilisée." if is_fr else "This email address is already registered.",
    }

    conn = get_db()
    try:
        user, err_code = register_user(conn, username, email, password)
        if err_code:
            return _render_register_form(lang, request, error=err_messages.get(err_code, err_code), username=username, email=email)
        token = create_session(conn, user["id"])
    finally:
        conn.close()

    resp = RedirectResponse(url="/author/" + urllib.parse.quote(user["username"], safe=""), status_code=303)
    resp.set_cookie(
        SESSION_COOKIE_NAME,
        token,
        max_age=SESSION_TTL_DAYS * 86400,
        httponly=True,
        samesite="lax",
        path="/",
    )
    return resp


@app.post("/logout")
def logout_submit(request: Request):
    token = request.cookies.get(SESSION_COOKIE_NAME)
    if token:
        conn = get_db()
        try:
            delete_session(conn, token)
        finally:
            conn.close()
    resp = RedirectResponse(url="/", status_code=303)
    resp.delete_cookie(SESSION_COOKIE_NAME, path="/")
    return resp


@app.post("/profile/bio")
def update_profile_bio(request: Request, bio_markdown: str = Form("")):
    current_user = get_current_user_from_request(request)
    if not current_user:
        return RedirectResponse(url="/login", status_code=303)
    conn = get_db()
    try:
        conn.execute("UPDATE users SET bio_markdown = ? WHERE id = ?", (bio_markdown, current_user["id"]))
        conn.commit()
    finally:
        conn.close()
    return RedirectResponse(url="/author/" + urllib.parse.quote(current_user["username"], safe=""), status_code=303)


@app.post("/profile/bio/copy-oeis")
def copy_profile_bio_from_oeis(request: Request):
    """Copie le contenu de la page officielle oeis.org/wiki/User:<username> dans users.bio_markdown."""
    current_user = get_current_user_from_request(request)
    if not current_user:
        return RedirectResponse(url="/login", status_code=303)
    oeis_md = fetch_oeis_user_wiki_markdown(current_user["username"], force_refresh=True)
    if oeis_md:
        conn = get_db()
        try:
            conn.execute("UPDATE users SET bio_markdown = ? WHERE id = ?", (oeis_md, current_user["id"]))
            conn.commit()
        finally:
            conn.close()
    return RedirectResponse(url="/author/" + urllib.parse.quote(current_user["username"], safe=""), status_code=303)


def _render_program_form(
    lang: str,
    request: Request | None,
    action_url: str,
    heading: str,
    submit_label: str,
    seq_id: str = "",
    prog_lang: str = "python",
    code_type: str = "nth_term",
    definition_code: str = "",
    description: str = "",
    error: str = "",
    lock_seq_id: bool = False,
    cancel_url: str = "/",
) -> HTMLResponse:
    is_fr = lang == "fr"
    err_html = f'<div class="form-error">{html.escape(error)}</div>' if error else ""
    lang_options = []
    seen_langs = set()
    for val, lbl in SUPPORTED_PROGRAM_LANGUAGES:
        seen_langs.add(val)
        sel = " selected" if val == prog_lang else ""
        lang_options.append(f'<option value="{html.escape(val)}"{sel}>{html.escape(lbl)}</option>')
    if prog_lang and prog_lang not in seen_langs:
        lang_options.append(f'<option value="{html.escape(prog_lang)}" selected>{html.escape(prog_lang.capitalize())}</option>')

    sel_nth = " selected" if code_type == "nth_term" else ""
    sel_elems = " selected" if code_type == "sequence_elements" else ""
    readonly_attr = " readonly" if lock_seq_id else ""

    content = f"""
    <div class="program-form-card">
        <h2 style="color: var(--oeis-blue); margin-bottom: 1rem;">{html.escape(heading)}</h2>
        {err_html}
        <form method="POST" action="{html.escape(action_url)}">
            <div class="form-group">
                <label for="sequence_id">{"Suite OEIS (ex: A000045)" if is_fr else "OEIS Sequence (e.g. A000045)"}</label>
                <input type="text" id="sequence_id" name="sequence_id" value="{html.escape(seq_id)}" required placeholder="A000045" class="form-control"{readonly_attr}>
            </div>
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 1rem;">
                <div class="form-group">
                    <label for="prog_lang">{"Langage" if is_fr else "Language"}</label>
                    <select id="prog_lang" name="prog_lang" class="form-control">
                        {"".join(lang_options)}
                    </select>
                </div>
                <div class="form-group">
                    <label for="code_type">{"Type de code" if is_fr else "Code type"}</label>
                    <select id="code_type" name="code_type" class="form-control">
                        <option value="nth_term"{sel_nth}>{"Définition du n-ième terme" if is_fr else "n-th term definition"}</option>
                        <option value="sequence_elements"{sel_elems}>{"Calcul d'éléments de la suite" if is_fr else "Sequence elements generator"}</option>
                    </select>
                </div>
            </div>
            <div class="form-group">
                <label for="definition_code">{"Code source" if is_fr else "Source code"}</label>
                <textarea id="definition_code" name="definition_code" required class="form-control form-control-code">{html.escape(definition_code)}</textarea>
            </div>
            <div class="form-group">
                <label for="description">{"Description (optionnelle)" if is_fr else "Description (optional)"}</label>
                <input type="text" id="description" name="description" value="{html.escape(description)}" class="form-control">
            </div>
            <div style="display: flex; gap: 0.75rem; align-items: center;">
                <button type="submit" class="btn-primary">{html.escape(submit_label)}</button>
                <a href="{html.escape(cancel_url)}" class="btn-secondary">{"Annuler" if is_fr else "Cancel"}</a>
            </div>
        </form>
    </div>
    """
    return HTMLResponse(content=render_page(heading, content, lang=lang, request=request))


@app.get("/edit/{seq_id}")
def edit_sequence_redirect(seq_id: str):
    sid = normalize_seq_id(seq_id)
    return RedirectResponse(url=f"/programs/new?seq_id={urllib.parse.quote(sid)}", status_code=303)


@app.get("/programs/new", response_class=HTMLResponse)
def new_program_page(request: Request, seq_id: str = "", language: str = None):
    lang = resolve_language(request, language)
    current_user = get_current_user_from_request(request)
    if not current_user:
        next_path = f"/programs/new?seq_id={urllib.parse.quote(seq_id)}" if seq_id else "/programs/new"
        return RedirectResponse(url=f"/login?next={urllib.parse.quote(next_path)}", status_code=303)

    sid = normalize_seq_id(seq_id) if seq_id else ""
    cancel_url = "/author/" + urllib.parse.quote(current_user["username"], safe="")
    heading = "Ajouter un programme" if lang == "fr" else "Add a program"
    submit_label = "Enregistrer le programme" if lang == "fr" else "Save program"
    return _render_program_form(
        lang, request, "/programs/new", heading, submit_label,
        seq_id=sid, cancel_url=cancel_url,
    )


@app.post("/programs/new", response_class=HTMLResponse)
def create_program_submit(
    request: Request,
    sequence_id: str = Form(...),
    prog_lang: str = Form("python"),
    code_type: str = Form(""),
    definition_code: str = Form(...),
    description: str = Form(""),
    language: str = None,
):
    lang = resolve_language(request, language)
    current_user = get_current_user_from_request(request)
    if not current_user:
        return RedirectResponse(url="/login?next=/programs/new", status_code=303)

    sid = normalize_seq_id(sequence_id)
    clean_code = definition_code.strip()
    norm_lang = (prog_lang or "python").strip().lower()
    cancel_url = "/author/" + urllib.parse.quote(current_user["username"], safe="")
    heading = "Ajouter un programme" if lang == "fr" else "Add a program"
    submit_label = "Enregistrer le programme" if lang == "fr" else "Save program"

    if not re.match(r"^A\d{6}$", sid):
        err = "Identifiant de suite invalide (format attendu : A000045)." if lang == "fr" else "Invalid sequence ID (expected format: A000045)."
        return _render_program_form(
            lang, request, "/programs/new", heading, submit_label,
            seq_id=sequence_id, prog_lang=norm_lang, code_type=code_type,
            definition_code=definition_code, description=description, error=err, cancel_url=cancel_url,
        )
    if not clean_code:
        err = "Le code source ne peut pas être vide." if lang == "fr" else "Source code cannot be empty."
        return _render_program_form(
            lang, request, "/programs/new", heading, submit_label,
            seq_id=sid, prog_lang=norm_lang, code_type=code_type,
            definition_code=definition_code, description=description, error=err, cancel_url=cancel_url,
        )

    final_type = code_type if code_type in ("nth_term", "sequence_elements") else classify_code_type(clean_code, norm_lang)
    today_str = datetime.date.today().strftime("%b %d %Y")

    conn = get_db()
    try:
        cur = conn.cursor()
        if not cur.execute("SELECT 1 FROM sequences WHERE id = ?", (sid,)).fetchone():
            cur.execute("INSERT INTO sequences (id, name) VALUES (?, '')", (sid,))
        cur.execute(
            """
            INSERT INTO implementations (
                sequence_id, user_id, status, language, author, code_date, code_type,
                definition_code, description, test_status
            ) VALUES (?, ?, 'approved', ?, ?, ?, ?, ?, ?, 'untested')
            """,
            (sid, current_user["id"], norm_lang, current_user["username"], today_str, final_type, clean_code, description.strip()),
        )
        conn.commit()
    finally:
        conn.close()

    return RedirectResponse(url=cancel_url, status_code=303)


@app.get("/programs/{impl_id}/edit", response_class=HTMLResponse)
def edit_program_page(impl_id: int, request: Request, language: str = None):
    lang = resolve_language(request, language)
    current_user = get_current_user_from_request(request)
    if not current_user:
        return RedirectResponse(url=f"/login?next=/programs/{impl_id}/edit", status_code=303)

    conn = get_db()
    try:
        row = conn.execute(
            "SELECT id, sequence_id, user_id, language, code_type, definition_code, description FROM implementations WHERE id = ?",
            (impl_id,),
        ).fetchone()
    finally:
        conn.close()

    if not row:
        raise HTTPException(status_code=404, detail="Program not found")
    if row["user_id"] != current_user["id"]:
        raise HTTPException(status_code=403, detail="You can only edit your own programs")

    cancel_url = "/author/" + urllib.parse.quote(current_user["username"], safe="")
    heading = f"Modifier le programme ({row['sequence_id']})" if lang == "fr" else f"Edit program ({row['sequence_id']})"
    submit_label = "Enregistrer les modifications" if lang == "fr" else "Save changes"
    return _render_program_form(
        lang, request, f"/programs/{impl_id}/edit", heading, submit_label,
        seq_id=row["sequence_id"],
        prog_lang=(row["language"] or "python").lower(),
        code_type=row["code_type"] or "nth_term",
        definition_code=row["definition_code"] or "",
        description=row["description"] or "",
        lock_seq_id=True,
        cancel_url=cancel_url,
    )


@app.post("/programs/{impl_id}/edit", response_class=HTMLResponse)
def edit_program_submit(
    impl_id: int,
    request: Request,
    sequence_id: str = Form(""),
    prog_lang: str = Form("python"),
    code_type: str = Form(""),
    definition_code: str = Form(...),
    description: str = Form(""),
    language: str = None,
):
    lang = resolve_language(request, language)
    current_user = get_current_user_from_request(request)
    if not current_user:
        return RedirectResponse(url=f"/login?next=/programs/{impl_id}/edit", status_code=303)

    clean_code = definition_code.strip()
    norm_lang = (prog_lang or "python").strip().lower()
    cancel_url = "/author/" + urllib.parse.quote(current_user["username"], safe="")

    conn = get_db()
    try:
        row = conn.execute("SELECT id, sequence_id, user_id FROM implementations WHERE id = ?", (impl_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Program not found")
        if row["user_id"] != current_user["id"]:
            raise HTTPException(status_code=403, detail="You can only edit your own programs")
        if not clean_code:
            heading = f"Modifier le programme ({row['sequence_id']})" if lang == "fr" else f"Edit program ({row['sequence_id']})"
            submit_label = "Enregistrer les modifications" if lang == "fr" else "Save changes"
            err = "Le code source ne peut pas être vide." if lang == "fr" else "Source code cannot be empty."
            return _render_program_form(
                lang, request, f"/programs/{impl_id}/edit", heading, submit_label,
                seq_id=row["sequence_id"], prog_lang=norm_lang, code_type=code_type,
                definition_code=definition_code, description=description, error=err,
                lock_seq_id=True, cancel_url=cancel_url,
            )

        final_type = code_type if code_type in ("nth_term", "sequence_elements") else classify_code_type(clean_code, norm_lang)
        today_str = datetime.date.today().strftime("%b %d %Y")
        conn.execute(
            """
            UPDATE implementations
            SET language = ?, code_type = ?, definition_code = ?, description = ?, code_date = ?
            WHERE id = ? AND user_id = ?
            """,
            (norm_lang, final_type, clean_code, description.strip(), today_str, impl_id, current_user["id"]),
        )
        conn.commit()
    finally:
        conn.close()

    return RedirectResponse(url=cancel_url, status_code=303)


@app.post("/programs/{impl_id}/delete")
def delete_program_submit(impl_id: int, request: Request):
    current_user = get_current_user_from_request(request)
    if not current_user:
        return RedirectResponse(url="/login", status_code=303)

    conn = get_db()
    try:
        row = conn.execute("SELECT id, user_id FROM implementations WHERE id = ?", (impl_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Program not found")
        if row["user_id"] != current_user["id"]:
            raise HTTPException(status_code=403, detail="You can only delete your own programs")
        conn.execute("UPDATE sequences SET current_implementation_id = NULL WHERE current_implementation_id = ?", (impl_id,))
        conn.execute("DELETE FROM implementations WHERE id = ? AND user_id = ?", (impl_id, current_user["id"]))
        conn.commit()
    finally:
        conn.close()

    return RedirectResponse(url="/author/" + urllib.parse.quote(current_user["username"], safe=""), status_code=303)


@app.get("/author/{author_name:path}", response_class=HTMLResponse)
def author_page(
    author_name: str,
    request: Request = None,
    language: str = None,
    code_lang: str = None,
    offset: int = 0,
):
    """
    Affiche la page personnelle d'un auteur de code :
    - Contenu personnel en Markdown (modifiable par l'utilisateur connecté s'il s'agit de sa page)
    - Programmes rangés par langage (onglets comme sur les pages des séries) et paginés 50 par 50
    - Lien vers sa page utilisateur sur l'OEIS original (https://oeis.org/wiki/User:...)
    """
    lang = resolve_language(request, language)
    clean_author = urllib.parse.unquote(author_name).strip()
    if not clean_author:
        raise HTTPException(status_code=404, detail="Author not found")

    current_user = get_current_user_from_request(request)
    conn = get_db()
    rows = []
    profile_user = None
    try:
        cur = conn.cursor()
        impl_cols = {r[1] for r in cur.execute("PRAGMA table_info(implementations)").fetchall()}
        if "code_type" not in impl_cols or "author" not in impl_cols:
            ensure_db_schema(conn)
            impl_cols = {r[1] for r in cur.execute("PRAGMA table_info(implementations)").fetchall()}

        has_users = cur.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='users'"
        ).fetchone() is not None

        if has_users:
            user_cols = {r[1] for r in cur.execute("PRAGMA table_info(users)").fetchall()}
            bio_expr = "COALESCE(bio_markdown, '') AS bio_markdown" if "bio_markdown" in user_cols else "'' AS bio_markdown"
            u_row = cur.execute(
                f"SELECT id, username, {bio_expr} FROM users WHERE LOWER(username) = LOWER(?) LIMIT 1",
                (clean_author,),
            ).fetchone()
            if u_row:
                profile_user = {"id": u_row["id"], "username": u_row["username"], "bio_markdown": u_row["bio_markdown"]}

        code_type_expr = "i.code_type" if "code_type" in impl_cols else "NULL AS code_type"
        code_date_expr = "i.code_date" if "code_date" in impl_cols else "NULL AS code_date"
        lang_expr = "i.language" if "language" in impl_cols else "'python' AS language"
        author_expr = "i.author" if "author" in impl_cols else "NULL AS author"

        if has_users and "author" in impl_cols:
            rows = cur.execute(
                f"""
                SELECT i.id AS impl_id, i.user_id, i.sequence_id, s.name AS seq_name, {lang_expr}, {author_expr}, {code_date_expr},
                       {code_type_expr}, i.definition_code, u.username
                FROM implementations i
                LEFT JOIN users u ON i.user_id = u.id
                LEFT JOIN sequences s ON i.sequence_id = s.id
                WHERE LOWER(COALESCE(i.author, '')) = LOWER(?) OR LOWER(COALESCE(u.username, '')) = LOWER(?)
                ORDER BY i.sequence_id ASC, i.language ASC, i.id DESC
                """,
                (clean_author, clean_author),
            ).fetchall()
        elif "author" in impl_cols:
            rows = cur.execute(
                f"""
                SELECT i.id AS impl_id, i.user_id, i.sequence_id, s.name AS seq_name, {lang_expr}, {author_expr}, {code_date_expr},
                       {code_type_expr}, i.definition_code, NULL AS username
                FROM implementations i
                LEFT JOIN sequences s ON i.sequence_id = s.id
                WHERE LOWER(COALESCE(i.author, '')) = LOWER(?)
                ORDER BY i.sequence_id ASC, i.id DESC
                """,
                (clean_author,),
            ).fetchall()
    except Exception as e:
        import logging
        logging.exception("Error loading author page for %s: %s", clean_author, e)
    finally:
        conn.close()

    # Déduplication par (sequence_id, language, definition_code)
    unique_impls = []
    seen_keys: set[tuple[str, str, str]] = set()
    display_name = profile_user["username"] if profile_user else clean_author
    for r in rows:
        sid = r["sequence_id"]
        prog_lang = (r["language"] or "python").strip().lower()
        code_str = (r["definition_code"] or "").strip()
        key = (sid, prog_lang, code_str)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        if not profile_user:
            if r["author"]:
                display_name = r["author"]
            elif r["username"]:
                display_name = r["username"]
        unique_impls.append({
            "impl_id": r["impl_id"],
            "user_id": r["user_id"],
            "sequence_id": sid,
            "seq_name": r["seq_name"] or "",
            "language": prog_lang,
            "code_date": r["code_date"],
            "code_type": r["code_type"],
            "definition_code": code_str,
        })

    is_owner = bool(current_user and profile_user and current_user["id"] == profile_user["id"])
    bio_md = (profile_user["bio_markdown"] if profile_user else "") or ""
    oeis_fallback_md = None
    if not bio_md.strip():
        oeis_fallback_md = fetch_oeis_user_wiki_markdown(display_name)
    effective_bio_md = bio_md if bio_md.strip() else (oeis_fallback_md or "")
    bio_html = _render_safe_user_markdown(effective_bio_md)
    showing_oeis_fallback = bool(not bio_md.strip() and oeis_fallback_md)

    user_slug = "_".join(display_name.strip().split())
    oeis_user_url = f"https://oeis.org/wiki/User:{urllib.parse.quote(user_slug, safe='._-')}"

    seq_count = len({item["sequence_id"] for item in unique_impls})
    code_count = len(unique_impls)
    is_fr = lang == "fr"
    if is_fr:
        stats_text = f"{code_count} code(s) sur {seq_count} suite(s)"
        oeis_link_label = "Page OEIS originale"
        empty_msg = "Aucun code enregistré dans la base locale pour cet auteur."
        add_prog_label = "+ Ajouter un programme"
        edit_prog_label = "Modifier"
        delete_prog_label = "Supprimer"
        bio_edit_title = "Modifier ma page personnelle (Markdown)"
        bio_save_label = "Enregistrer la page personnelle"
        bio_placeholder = "Présentez-vous en Markdown (liens, formules, projets OEIS...)..."
        type_labels = {
            "sequence_elements": "éléments de la suite",
            "nth_term": "n-ième terme",
        }
    else:
        stats_text = f"{code_count} program(s) across {seq_count} sequence(s)"
        oeis_link_label = "Original OEIS page"
        empty_msg = "No code implementations recorded in the local database for this author."
        add_prog_label = "+ Add program"
        edit_prog_label = "Edit"
        delete_prog_label = "Delete"
        bio_edit_title = "Edit my personal page (Markdown)"
        bio_save_label = "Save personal page"
        bio_placeholder = "Write about yourself in Markdown (links, notes, OEIS projects...)..."
        type_labels = {
            "sequence_elements": "sequence elements",
            "nth_term": "n-th term",
        }

    bio_section_html = ""
    if bio_html or is_owner:
        oeis_banner_html = ""
        if showing_oeis_fallback:
            source_note = (
                f'Contenu issu de <a href="{oeis_user_url}" target="_blank" rel="noopener">oeis.org/wiki/User:{html.escape(user_slug)}</a>'
                if is_fr else
                f'Content from <a href="{oeis_user_url}" target="_blank" rel="noopener">oeis.org/wiki/User:{html.escape(user_slug)}</a>'
            )
            copy_btn_html = ""
            if is_owner:
                copy_btn_html = (
                    '<form method="POST" action="/profile/bio/copy-oeis" style="display:inline;margin:0;">'
                    '<button type="submit" class="btn-secondary">&#128203; copy from OEIS.org</button>'
                    '</form>'
                )
            oeis_banner_html = (
                f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;'
                f'margin-bottom:0.75rem;padding-bottom:0.5rem;border-bottom:1px solid var(--border-color);font-size:0.84rem;color:var(--text-muted);">'
                f'<span>&#127760; {source_note}</span>{copy_btn_html}</div>'
            )
        rendered_bio_block = f'{oeis_banner_html}<div class="markdown-body">{bio_html}</div>' if bio_html else ""
        editor_block = ""
        if is_owner:
            open_attr = " open" if not bio_html else ""
            editor_block = f"""
            <details style="margin-top: {'1rem' if bio_html else '0'};"{open_attr}>
                <summary style="cursor: pointer; font-weight: 600; color: var(--oeis-blue);">&#9998; {html.escape(bio_edit_title)}</summary>
                <form method="POST" action="/profile/bio" style="margin-top: 0.75rem;">
                    <div class="form-group">
                        <textarea name="bio_markdown" rows="6" placeholder="{html.escape(bio_placeholder)}" class="form-control">{html.escape(bio_md)}</textarea>
                    </div>
                    <button type="submit" class="btn-primary">{html.escape(bio_save_label)}</button>
                </form>
            </details>
            """
        bio_section_html = f'<div class="author-bio-card">{rendered_bio_block}{editor_block}</div>'

    # Regroupement par langage (onglets) et pagination 50 par 50
    page_size = 50
    offset = max(0, int(offset or 0))
    author_base_path = "/author/" + urllib.parse.quote(display_name, safe="")

    lang_counts: dict[str, int] = {}
    for item in unique_impls:
        lk = item["language"]
        lang_counts[lk] = lang_counts.get(lk, 0) + 1
    ordered_langs = sorted(lang_counts.keys(), key=lambda lk: (-lang_counts[lk], lk))
    lang_rank = {lk: idx for idx, lk in enumerate(ordered_langs)}

    selected_lang = (code_lang or "").strip().lower()
    if selected_lang and selected_lang not in lang_counts:
        selected_lang = ""

    if selected_lang:
        filtered_impls = [item for item in unique_impls if item["language"] == selected_lang]
    else:
        # En mode "Tous", ranger les programmes par langage puis par identifiant de suite
        filtered_impls = sorted(unique_impls, key=lambda item: (lang_rank.get(item["language"], 999), item["sequence_id"]))

    filtered_total = len(filtered_impls)
    last_offset = ((filtered_total - 1) // page_size) * page_size if filtered_total > 0 else 0
    if offset > last_offset:
        offset = last_offset
    page_impls = filtered_impls[offset:offset + page_size]
    start_idx = offset + 1 if page_impls else 0
    end_idx = offset + len(page_impls)

    def _author_url(target_lang: str = "", target_offset: int = 0) -> str:
        params = []
        if target_lang:
            params.append(f"code_lang={urllib.parse.quote(target_lang, safe='')}")
        if target_offset > 0:
            params.append(f"offset={target_offset}")
        if lang != "en":
            params.append(f"language={LANGUAGE_URL_PARAM[lang]}")
        return author_base_path + ("?" + "&".join(params) if params else "")

    lang_display_map = dict(SUPPORTED_PROGRAM_LANGUAGES)

    def _lang_label(lk: str) -> str:
        return lang_display_map.get(lk, lk.capitalize())

    pagination_html = ""
    if filtered_total > page_size:
        prev_offset = max(0, offset - page_size)
        next_offset = min(last_offset, offset + page_size)
        has_prev = offset > 0
        has_next = (offset + page_size) < filtered_total

        first_btn = (
            f'<a href="{_author_url(selected_lang, 0)}" class="page-btn" title="1–{min(page_size, filtered_total)}">&#171;</a>'
            if has_prev else '<span class="page-btn disabled">&#171;</span>'
        )
        prev_btn = (
            f'<a href="{_author_url(selected_lang, prev_offset)}" class="page-btn" title="-{page_size}">&#8249;</a>'
            if has_prev else '<span class="page-btn disabled">&#8249;</span>'
        )
        next_btn = (
            f'<a href="{_author_url(selected_lang, next_offset)}" class="page-btn" title="+{page_size}">&#8250;</a>'
            if has_next else '<span class="page-btn disabled">&#8250;</span>'
        )
        last_btn = (
            f'<a href="{_author_url(selected_lang, last_offset)}" class="page-btn" title="{last_offset + 1}–{filtered_total}">&#187;</a>'
            if has_next else '<span class="page-btn disabled">&#187;</span>'
        )
        pagination_html = (
            f'<nav class="seq-pagination" aria-label="Pagination">'
            f'{first_btn}{prev_btn}'
            f'<span class="page-range"><strong>{start_idx}–{end_idx}</strong> / {filtered_total}</span>'
            f'{next_btn}{last_btn}'
            f'</nav>'
        )

    cards_html: list[str] = []
    current_group_lang = None
    show_group_headings = not selected_lang and len(ordered_langs) > 1
    for item in page_impls:
        if show_group_headings and item["language"] != current_group_lang:
            current_group_lang = item["language"]
            grp_count = lang_counts[current_group_lang]
            cards_html.append(
                f'<h3 style="color: var(--oeis-blue); font-size: 1.05rem; margin: 1rem 0 0.6rem 0; '
                f'padding-bottom: 0.3rem; border-bottom: 1px solid var(--border-color);">'
                f'{html.escape(_lang_label(current_group_lang))} '
                f'<span style="color: var(--text-muted); font-weight: 400; font-size: 0.85rem;">({grp_count})</span></h3>'
            )
        sid = item["sequence_id"]
        seq_name_html = f'<span class="author-seq-name">— {html.escape(item["seq_name"])}</span>' if item["seq_name"] else ""
        badges = [f'<span class="author-lang-badge">{html.escape(_lang_label(item["language"]))}</span>']
        if item["code_type"]:
            type_label = type_labels.get(item["code_type"], item["code_type"])
            badges.append(f'<span class="author-type-badge">{html.escape(type_label)}</span>')
        if item["code_date"]:
            badges.append(f'<span class="code-date-badge">&#128197; {html.escape(item["code_date"])}</span>')
        highlighted = highlight_code_block(item["definition_code"], item["language"])
        owner_actions = ""
        if is_owner and item["user_id"] == current_user["id"]:
            confirm_msg = "Supprimer ce programme ?" if is_fr else "Delete this program?"
            owner_actions = (
                f'<div class="author-code-actions">'
                f'<a href="/programs/{item["impl_id"]}/edit" class="btn-secondary">&#9998; {html.escape(edit_prog_label)}</a>'
                f'<form method="POST" action="/programs/{item["impl_id"]}/delete" style="display:inline;margin:0;" onsubmit="return confirm({json.dumps(confirm_msg)});">'
                f'<button type="submit" class="btn-danger">&#128465; {html.escape(delete_prog_label)}</button>'
                f'</form>'
                f'</div>'
            )
        cards_html.append(
            f'<div class="author-code-card">'
            f'<div class="author-code-header">'
            f'<div><a href="/{html.escape(sid)}" class="author-seq-link">{html.escape(sid)}</a>{seq_name_html}</div>'
            f'<div class="author-code-badges">{"".join(badges)}</div>'
            f'</div>'
            f'{highlighted}'
            f'{owner_actions}'
            f'</div>'
        )

    if unique_impls:
        all_label = "Tous" if is_fr else "All"
        tab_links = [
            f'<a href="{_author_url("", 0)}" class="code-tab-btn{" active" if not selected_lang else ""}">'
            f'{all_label} ({code_count})</a>'
        ]
        for lk in ordered_langs:
            active_cls = " active" if selected_lang == lk else ""
            tab_links.append(
                f'<a href="{_author_url(lk, 0)}" class="code-tab-btn{active_cls}">'
                f'{html.escape(_lang_label(lk))} ({lang_counts[lk]})</a>'
            )
        top_pager = f'<div style="display: flex; justify-content: flex-end; margin-bottom: 0.75rem;">{pagination_html}</div>' if pagination_html else ""
        bottom_pager = f'<div style="display: flex; justify-content: flex-end; margin-top: 0.75rem;">{pagination_html}</div>' if pagination_html else ""
        body_list = (
            f'<div class="code-tabs-card">'
            f'<div class="code-tabs-nav">{"".join(tab_links)}</div>'
            f'<div style="padding: 1rem;">{top_pager}{"".join(cards_html)}{bottom_pager}</div>'
            f'</div>'
        )
    else:
        body_list = f'<div class="sequence-card"><p>{html.escape(empty_msg)}</p></div>'
    add_btn_html = f'<a href="/programs/new" class="btn-primary">{html.escape(add_prog_label)}</a>' if is_owner else ""

    content = f"""
    <div class="author-header-card">
        <div>
            <h1>&#128100; {html.escape(display_name)}</h1>
            <div class="author-stats">{html.escape(stats_text)}</div>
        </div>
        <div class="author-actions-bar">
            {add_btn_html}
            <a href="{oeis_user_url}" target="_blank" rel="noopener" class="author-oeis-link">
                &#127760; {html.escape(oeis_link_label)}
            </a>
        </div>
    </div>
    {bio_section_html}
    {body_list}
    """

    response = HTMLResponse(content=render_page(display_name, content, lang=lang, request=request))
    if request and ("language" in request.query_params or "lang" in request.query_params):
        response.set_cookie("language", lang, max_age=31536000, path="/")
    return response


@app.get("/{seq_id}", response_class=HTMLResponse)
def sequence_page(seq_id: str, request: Request = None, direct: bool = False, language: str = None):
    """
    Page d'affichage d'une séquence avec support i18n :
    1. Si le fichier Markdown existe, le lit et le convertit en HTML à la volée.
    2. S'il n'existe pas, affiche immédiatement 'Please wait...' pendant l'extraction
       et la génération du fichier .md, puis recharge et sert la page HTML.
    """
    lang = resolve_language(request, language)

    # Nettoyage de l'ID (ex: A45 -> A000045)
    sid = seq_id.strip().upper()
    if sid.startswith('A') and sid[1:].isdigit():
        num = sid[1:]
        sid = f"A{num.zfill(6)}"
    else:
        raise HTTPException(status_code=404, detail="Invalid OEIS identifier format (expected: Axxxxxx)")

    wants_markdown = request and "text/markdown" in request.headers.get("accept", "").lower()

    md_file_path = os.path.join(SEQUENCES_DIR, f"{sid}.md")

    # Si le fichier Markdown n'existe pas encore
    if not os.path.exists(md_file_path):
        if direct or wants_markdown:
            # Mode direct sans écran d'attente (pour tests, agents ou fallback sans JS)
            conn = get_db()
            try:
                generate_sequence_markdown(sid, conn=conn, output_dir=SEQUENCES_DIR)
            except ValueError:
                raise HTTPException(status_code=404, detail=f"Sequence {sid} not found on OEIS.")
            finally:
                conn.close()
        else:
            # Affichage de l'écran "Please wait" pendant le processus de création
            loading_html = f"""
            <noscript>
                <meta http-equiv="refresh" content="0;url=/{sid}?direct=true">
            </noscript>
            <div class="please-wait-card">
                <div class="spinner"></div>
                <h2 class="please-wait-title">{t("please_wait_title", lang, sid=sid)}</h2>
                <p class="please-wait-subtitle">
                    {t("please_wait_not_stored", lang)}<br>
                    {t("please_wait_fetching", lang)}
                </p>
                <div class="please-wait-badge" id="wait-badge">{t("please_wait_badge", lang)}</div>
                <div id="error-container" style="display: none; margin-top: 1.5rem;"></div>
            </div>
            <script>
            (async function() {{
                try {{
                    const response = await fetch('/api/create_and_serve/{sid}', {{
                        method: 'POST',
                        headers: {{ 'Content-Type': 'application/json' }}
                    }});
                    if (response.ok) {{
                        window.location.replace('/{sid}');
                    }} else {{
                        const err = await response.json().catch(() => ({{}}));
                        const badge = document.getElementById('wait-badge');
                        if (badge) badge.style.display = 'none';
                        const spinner = document.querySelector('.spinner');
                        if (spinner) spinner.style.display = 'none';
                        const errDiv = document.getElementById('error-container');
                        if (errDiv) {{
                            errDiv.style.display = 'block';
                            errDiv.innerHTML = '<div style="color: #dc2626; font-weight: 600; margin-bottom: 1rem;">❌ ' + 
                                (err.detail || "Unable to retrieve sequence from OEIS.") + 
                                '</div><a href="/" style="display: inline-block; padding: 0.4rem 1.2rem; background: var(--oeis-blue); color: white; border-radius: 6px; text-decoration: none;">' + {json.dumps(html.escape(t("back_to_home", lang)))} + '</a>';
                        }}
                    }}
                }} catch (e) {{
                    const badge = document.getElementById('wait-badge');
                    if (badge) badge.style.display = 'none';
                    const spinner = document.querySelector('.spinner');
                    if (spinner) spinner.style.display = 'none';
                    const errDiv = document.getElementById('error-container');
                    if (errDiv) {{
                        errDiv.style.display = 'block';
                        errDiv.innerHTML = '<div style="color: #dc2626; font-weight: 600;">❌ Network error during generation.</div>';
                    }}
                }}
            }})();
            </script>
            """
            return render_page(f"Sequence {sid} - Please wait", loading_html, seq_id=sid, lang=lang, request=request)

    # Si le fichier Markdown existe déjà mais est périmé (changement de schéma ou > 30 jours),
    # on le regénère à la volée pour mettre à jour la base (codes, types, comptes auteurs) et le .md.
    if os.path.exists(md_file_path) and is_sequence_page_stale(md_file_path):
        conn = get_db()
        try:
            generate_sequence_markdown(sid, conn=conn, output_dir=SEQUENCES_DIR)
        except Exception as e:
            import logging
            logging.warning("Impossible de regénérer la page périmée %s : %s", sid, e)
        finally:
            conn.close()

    # Lecture du fichier Markdown
    with open(md_file_path, "r", encoding="utf-8") as f:
        md_text = f.read()

    if wants_markdown:
        tokens = len(md_text.split()) * 4 // 3
        return Response(
            content=md_text,
            media_type="text/markdown; charset=utf-8",
            headers={
                "Content-Type": "text/markdown; charset=utf-8",
                "x-markdown-tokens": str(tokens),
            }
        )

    # Conversion à la volée du Markdown en HTML avec coloration syntaxique et widgets d'exécution
    html_body = render_sequence_markdown_to_html(md_text, sid, lang)

    # Barre d'actions avec i18n
    actions_bar = f"""
    <div class="sequence-actions">
        <div class="btn-group">
            <a href="/raw/{sid}.md" target="_blank">&#128196; {t("view_raw_markdown", lang)}</a>
            <a href="https://oeis.org/{sid}" target="_blank" rel="noopener">&#127760; {t("official_oeis_page", lang)}</a>
            <a href="/edit/{sid}">&#9998; {t("submit_implementation", lang)}</a>
        </div>
    </div>
    """

    full_content = f"""
    {actions_bar}
    <div class="sequence-card markdown-body">
        {html_body}
    </div>
    """

    response = HTMLResponse(content=render_page(f"{sid}", full_content, query=sid, seq_id=sid, lang=lang, request=request))
    if request and ("language" in request.query_params or "lang" in request.query_params):
        response.set_cookie("language", lang, max_age=31536000, path="/")
    return response


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=True)


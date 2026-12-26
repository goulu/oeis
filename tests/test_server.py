"""
Tests pour les routes de src/server.py :
- Affichage de l'écran 'Please wait...' pour une séquence inexistante
- Génération à la volée via /api/create_and_serve/{seq_id}
- Affichage de la séquence une fois le fichier Markdown créé
"""

import os
import json
import unittest
from starlette.requests import Request

from src.server import (
    sequence_page,
    api_create_and_serve,
    robots_txt,
    sitemap_xml,
    api_catalog,
    mcp_server_card,
    agent_skills_index,
    ai_catalog,
    agent_card,
    auth_md,
    index_page,
    hints_page,
    search_page,
    render_sequence_markdown_to_html,
    highlight_code_block,
    api_run_code,
    SEQUENCES_DIR,
)
from src.i18n import resolve_language, t, build_language_switch_url


class TestServerSequenceFlow(unittest.TestCase):

    def test_robots_txt(self):
        res = robots_txt()
        content = res if isinstance(res, str) else res.body.decode('utf-8')
        self.assertIn("User-agent:", content)
        self.assertIn("Allow: /", content)
        self.assertIn("Disallow: /api/", content)
        self.assertIn("Disallow: /search", content)
        self.assertIn("Content-Signal: ai-train=no, search=yes, ai-input=yes", content)
        self.assertIn("Sitemap: https://oeis.drgoulu.com/sitemap.xml", content)
        self.assertIn("User-agent: OAI-SearchBot", content)
        self.assertIn("User-agent: GPTBot", content)

    def test_sitemap_xml(self):
        res = sitemap_xml()
        self.assertEqual(res.status_code, 200)
        self.assertIn("application/xml", res.media_type)
        content = res.body.decode('utf-8')
        self.assertIn('<?xml version="1.0" encoding="UTF-8"?>', content)
        self.assertIn('<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">', content)
        self.assertIn('<loc>https://oeis.drgoulu.com/</loc>', content)

    def test_api_catalog(self):
        res = api_catalog()
        self.assertEqual(res.status_code, 200)
        self.assertIn("application/linkset+json", res.media_type)
        data = json.loads(res.body.decode('utf-8'))
        self.assertIn("linkset", data)
        self.assertEqual(data["linkset"][0]["anchor"], "https://oeis.drgoulu.com/")

    def test_mcp_server_card(self):
        res = mcp_server_card()
        self.assertEqual(res.status_code, 200)
        data = json.loads(res.body.decode('utf-8'))
        self.assertIn("serverInfo", data)
        self.assertEqual(data["serverInfo"]["name"], "oeis-mcp")

    def test_agent_skills_index(self):
        res = agent_skills_index()
        self.assertEqual(res.status_code, 200)
        data = json.loads(res.body.decode('utf-8'))
        self.assertIn("skills", data)
        self.assertTrue(len(data["skills"]) > 0)

    def test_ai_catalog(self):
        res = ai_catalog()
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.headers.get("Access-Control-Allow-Origin"), "*")
        data = json.loads(res.body.decode('utf-8'))
        self.assertEqual(data.get("specVersion"), "1.0")
        self.assertIn("entries", data)

    def test_agent_card(self):
        res = agent_card()
        self.assertEqual(res.status_code, 200)
        data = json.loads(res.body.decode('utf-8'))
        self.assertEqual(data["name"], "OEIS Python Agent")
        self.assertIn("supportedInterfaces", data)

    def test_auth_md(self):
        res = auth_md()
        self.assertEqual(res.status_code, 200)
        self.assertIn("text/markdown", res.media_type)
        content = res.body.decode('utf-8')
        self.assertIn("# auth.md", content)

    def test_link_headers_and_markdown_negotiation(self):
        # 1. HTML request on homepage has Link headers
        scope_html = {'type': 'http', 'headers': [(b'accept', b'text/html')]}
        res_html = index_page(Request(scope_html))
        self.assertEqual(res_html.status_code, 200)
        self.assertIn('rel="api-catalog"', res_html.headers.get("link", ""))
        self.assertIn('rel="service-doc"', res_html.headers.get("link", ""))

        # 2. Markdown negotiation on homepage
        scope_md = {'type': 'http', 'headers': [(b'accept', b'text/markdown')]}
        res_md = index_page(Request(scope_md))
        self.assertEqual(res_md.status_code, 200)
        self.assertIn("text/markdown", res_md.headers.get("content-type", ""))
        self.assertIn("x-markdown-tokens", res_md.headers)

        # 3. Markdown negotiation on sequence page
        res_seq_md = sequence_page("A000045", Request(scope_md))
        self.assertEqual(res_seq_md.status_code, 200)
        self.assertIn("text/markdown", res_seq_md.headers.get("content-type", ""))
        self.assertIn("x-markdown-tokens", res_seq_md.headers)

    def test_homepage_sequences_table(self):
        scope_html = {'type': 'http', 'headers': [(b'accept', b'text/html')]}
        res_html = index_page(Request(scope_html))
        self.assertEqual(res_html.status_code, 200)
        content = res_html.body.decode('utf-8')
        # Check welcome text is removed
        self.assertNotIn("Welcome to the OEIS Python Clone", content)
        self.assertNotIn("Collaborative platform for infinite integer sequences integrating the Sequence class", content)
        # Check table columns are present
        self.assertIn("Number</th>", content)
        self.assertIn("Title</th>", content)
        self.assertIn("First terms</th>", content)
        self.assertIn("Code</th>", content)
        # Check sequences table presence and badges
        self.assertIn('<table class="sequences-table">', content)
        self.assertIn('<a href="/A000045">A000045</a>', content)
        self.assertIn('class="badge-code-s"', content)

    def test_on_demand_sequence_generation(self):
        sid = "A022307"
        md_file = os.path.join(SEQUENCES_DIR, f"{sid}.md")

        # 1. Nettoyage préliminaire si le fichier existe
        if os.path.exists(md_file):
            os.remove(md_file)

        self.assertFalse(os.path.exists(md_file))

        # 2. Requête sur une séquence inexistante : doit afficher l'écran 'Please wait...'
        html_waiting = sequence_page(sid)
        content_waiting = html_waiting if isinstance(html_waiting, str) else html_waiting.body.decode('utf-8')

        self.assertIn("Please wait", content_waiting)
        self.assertIn("please-wait-card", content_waiting)
        self.assertIn("spinner", content_waiting)
        self.assertIn(f"/api/create_and_serve/{sid}", content_waiting)

        # 3. Appel de l'API de génération à la volée
        res = api_create_and_serve(sid)
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["sequence_id"], sid)
        self.assertTrue(os.path.exists(md_file))

        # 4. Nouvelle requête : la page Markdown est maintenant servie en HTML
        html_served = sequence_page(sid)
        content_served = html_served if isinstance(html_served, str) else html_served.body.decode('utf-8')

        self.assertNotIn('<div class="please-wait-card">', content_served)
        self.assertIn("DATA", content_served)
        self.assertIn(sid, content_served)

    def test_i18n_language_resolution_and_rendering(self):
        # 1. URL parameter override for Spanish (full name and 2-letter code)
        res_es = index_page(language="spanish")
        content_es = res_es.body.decode('utf-8')
        self.assertIn('lang="es"', content_es)
        self.assertIn("Número</th>", content_es)
        self.assertIn("Título</th>", content_es)
        self.assertIn("Primeros términos</th>", content_es)
        self.assertIn("Código</th>", content_es)
        self.assertIn("Buscar", content_es)

        # 2. URL parameter override for French
        res_fr = index_page(language="french")
        content_fr = res_fr.body.decode('utf-8')
        self.assertIn('lang="fr"', content_fr)
        self.assertIn("Numéro</th>", content_fr)
        self.assertIn("Titre</th>", content_fr)
        self.assertIn("Premiers termes</th>", content_fr)
        self.assertIn("Code</th>", content_fr)
        self.assertIn("Rechercher", content_fr)

        # 3. URL parameter override for German
        res_de = index_page(language="german")
        content_de = res_de.body.decode('utf-8')
        self.assertIn('lang="de"', content_de)
        self.assertIn("Nummer</th>", content_de)
        self.assertIn("Titel</th>", content_de)
        self.assertIn("Erste Terme</th>", content_de)
        self.assertIn("Code</th>", content_de)
        self.assertIn("Suchen", content_de)

        # 4. Accept-Language header fallback when no URL parameter is provided
        scope_browser_fr = {
            'type': 'http',
            'path': '/',
            'headers': [(b'accept-language', b'fr-CH,fr;q=0.9,en;q=0.8')],
            'query_string': b'',
        }
        res_browser_fr = index_page(Request(scope_browser_fr))
        content_browser_fr = res_browser_fr.body.decode('utf-8')
        self.assertIn('lang="fr"', content_browser_fr)
        self.assertIn("Numéro</th>", content_browser_fr)

        scope_browser_de = {
            'type': 'http',
            'path': '/',
            'headers': [(b'accept-language', b'de-DE,de;q=0.9,en;q=0.8')],
            'query_string': b'',
        }
        res_browser_de = index_page(Request(scope_browser_de))
        content_browser_de = res_browser_de.body.decode('utf-8')
        self.assertIn('lang="de"', content_browser_de)
        self.assertIn("Nummer</th>", content_browser_de)

        # 5. Fallback to English when unsupported language or no header
        scope_browser_ja = {
            'type': 'http',
            'path': '/',
            'headers': [(b'accept-language', b'ja-JP,ja;q=0.9')],
            'query_string': b'',
        }
        res_browser_ja = index_page(Request(scope_browser_ja))
        content_browser_ja = res_browser_ja.body.decode('utf-8')
        self.assertIn('lang="en"', content_browser_ja)
        self.assertIn("Number</th>", content_browser_ja)

        # 6. Hints page i18n
        res_hints_fr = hints_page(language="french")
        content_hints_fr = res_hints_fr.body.decode('utf-8')
        self.assertIn("Aide et syntaxe de recherche", content_hints_fr)

        res_hints_es = hints_page(language="spanish")
        content_hints_es = res_hints_es.body.decode('utf-8')
        self.assertIn("Consejos y sintaxis de búsqueda", content_hints_es)

        res_hints_de = hints_page(language="german")
        content_hints_de = res_hints_de.body.decode('utf-8')
        self.assertIn("Suchhinweise und Syntax", content_hints_de)

        # 7. Language switch URL builder
        self.assertEqual(
            build_language_switch_url("https://oeis.org/", "spanish"),
            "https://oeis.org/?language=spanish"
        )
        self.assertEqual(
            build_language_switch_url("https://oeis.org/?language=spanish", "english"),
            "https://oeis.org/?language=english"
        )

    def test_render_sequence_markdown_code_blocks(self):
        # 1. Maple code block highlighted with pygments
        maple_md = "```maple\nwith(combinat): fibonacci(n);\n```"
        html_maple = render_sequence_markdown_to_html(maple_md, "A999999", "en")
        self.assertIn('class="codehilite"', html_maple)
        self.assertNotIn('class="btn-run"', html_maple)

        # 2. Mathematica code block highlighted with pygments
        math_md = "```mathematica\nTable[Fibonacci[n], {n, 0, 20}]\n```"
        html_math = render_sequence_markdown_to_html(math_md, "A999999", "en")
        self.assertIn('class="codehilite"', html_math)
        self.assertNotIn('class="btn-run"', html_math)

        # 3. Standard Python snippet receives Run button
        py_normal_md = "```python\ndef a(n):\n    return n * (n + 1) // 2\nprint([a(i) for i in range(10)])\n```"
        html_py_normal = render_sequence_markdown_to_html(py_normal_md, "A000096", "en")
        self.assertIn('class="code-runner"', html_py_normal)
        self.assertIn('class="btn-run"', html_py_normal)
        self.assertNotIn('interactive-box', html_py_normal)

        # 4. Sequence(...) Python snippet receives Live Sequence Evaluation Console widget instead of Run button
        py_seq_md = "```python\nA000045 = Sequence(\n    name='Fibonacci',\n    iterf=lambda: ...,\n)\n```"
        html_py_seq = render_sequence_markdown_to_html(py_seq_md, "A000045", "en")
        self.assertIn('class="interactive-box"', html_py_seq)
        self.assertNotIn('class="btn-run"', html_py_seq)

    def test_api_run_code(self):
        import asyncio

        async def run_snippet(code_str):
            async def dummy_receive():
                return {
                    "type": "http.request",
                    "body": json.dumps({"code": code_str}).encode("utf-8"),
                }
            req = Request({"type": "http", "method": "POST"}, receive=dummy_receive)
            resp = await api_run_code(req)
            if isinstance(resp, dict):
                return resp
            return json.loads(resp.body.decode("utf-8"))

        # Valid execution
        res = asyncio.run(run_snippet("print('OEIS_TEST_OUTPUT_' + str(6 * 7))"))
        self.assertEqual(res["status"], "success")
        self.assertIn("OEIS_TEST_OUTPUT_42", res["output"])

        # Execution with error
        res_err = asyncio.run(run_snippet("raise ValueError('SampleError')"))
        self.assertIn("ValueError: SampleError", res_err["output"])

    def test_render_page_french_js_no_unescaped_quotes(self):
        from src.server import render_page
        html_fr = render_page("A000045", "<p>test</p>", seq_id="A000045", lang="fr")
        self.assertNotIn("'N'appartient", html_fr)
        self.assertIn('"N\'appartient PAS \\u00e0 la suite"', html_fr)

    def test_unified_python_implementation_and_programs_tabs(self):
        md = (
            "### PYTHON IMPLEMENTATION\n"
            "#### Main definition:\n"
            "```python\n"
            "A000045 = Sequence(math2.fibonacci_gen, math2.fibonacci)\n"
            "```\n"
            "### PROGRAMS\n"
            "#### Maple\n"
            "```maple\n"
            "combinat[fibonacci](n);\n"
            "```\n"
            "#### Other Programs\n"
            "- **(Python)** :\n"
            "```python\n"
            "a = lambda n: n\n"
            "```\n"
        )
        rendered = render_sequence_markdown_to_html(md, "A000045", "en")
        self.assertEqual(rendered.count('class="code-tabs-card"'), 1)
        self.assertEqual(rendered.count('class="code-tab-btn'), 3)
        self.assertEqual(rendered.count('class="btn-run"'), 1)
        self.assertEqual(rendered.count('code-tabs-output'), 1)
        self.assertIn("Python (Sequence)", rendered)
        self.assertIn("Maple", rendered)
        self.assertIn("Python", rendered)

    def test_unrunnable_languages_disable_run_button(self):
        md = (
            "### PROGRAMS\n"
            "#### Other Programs\n"
            "- **(Axiom)** :\n"
            "```axiom\n"
            "[fibonacci(n) for n in 0..10]\n"
            "```\n"
            "- **(Magma)** :\n"
            "```magma\n"
            "[Fibonacci(n): n in [0..10]];\n"
            "```\n"
            "- **(SageMath)** :\n"
            "```sagemath\n"
            "[fibonacci(n) for n in range(10)]\n"
            "```\n"
        )
        rendered = render_sequence_markdown_to_html(md, "A000045", "en")
        self.assertIn('data-lang="axiom" data-code="[fibonacci(n) for n in 0..10]" data-runnable="false"', rendered)
        self.assertIn('data-lang="magma" data-code="[Fibonacci(n): n in [0..10]];" data-runnable="false"', rendered)
        self.assertIn('data-lang="sagemath" data-code="[fibonacci(n) for n in range(10)]" data-runnable="true"', rendered)
        # First tab (axiom) has no environment -> Run button is disabled
        self.assertIn('onclick="runActiveTab(this, \'A000045\')" disabled>', rendered)

    def test_code_author_and_date_outside_code_box(self):
        md = (
            "### PROGRAMS\n"
            "#### Maple\n"
            "```maple\n"
            "A051876:=n->n*(11*n - 10); seq(A051876(n), n=0..50); # _Wesley Ivan Hurt_, Feb 25 2014\n"
            "```\n"
            "#### Mathematica\n"
            "```mathematica\n"
            "Table[n (11 n - 10), {n, 0, 50}] (* _Wesley Ivan Hurt_, Feb 25 2014 *)\n"
            "```\n"
            "#### Other Programs\n"
            "- **(PARI)** :\n"
            "```pari\n"
            "a(n)=n*(11*n-10) \\\\ _Charles R Greathouse IV_, Jul 19 2011\n"
            "```\n"
        )
        rendered = render_sequence_markdown_to_html(md, "A051876", "fr")
        # Author links and dates are rendered outside the code box (.code-tab-meta)
        self.assertIn('href="/author/Wesley%20Ivan%20Hurt"', rendered)
        self.assertIn("Wesley Ivan Hurt", rendered)
        self.assertIn("Feb 25 2014", rendered)
        self.assertIn('href="/author/Charles%20R%20Greathouse%20IV"', rendered)
        self.assertIn("Jul 19 2011", rendered)
        # Comments must be stripped from data-code and from inside code boxes
        self.assertIn('data-code="A051876:=n-&gt;n*(11*n - 10); seq(A051876(n), n=0..50);"', rendered)
        self.assertIn('data-code="Table[n (11 n - 10), {n, 0, 50}]"', rendered)
        self.assertIn('data-code="a(n)=n*(11*n-10)"', rendered)
        self.assertNotIn("_Wesley Ivan Hurt_", rendered)
        self.assertNotIn("_Charles R Greathouse IV_", rendered)

    def test_author_page_lists_codes_and_oeis_link(self):
        import re
        from src.server import author_page
        resp = author_page("Wesley Ivan Hurt", language="fr")
        self.assertEqual(resp.status_code, 200)
        body = resp.body.decode("utf-8")
        self.assertIn("Wesley Ivan Hurt", body)
        self.assertIn("https://oeis.org/wiki/User:Wesley_Ivan_Hurt", body)
        self.assertIn('href="/A051876"', body)
        plain_body = re.sub(r"<[^>]+>", "", body)
        self.assertIn("Table[n (11 n - 10), {n, 0, 50}]", plain_body)

    def test_index_page_pagination_by_50(self):
        from src.server import index_page
        resp0 = index_page(offset=0, language="en")
        self.assertEqual(resp0.status_code, 200)
        html0 = resp0.body.decode("utf-8")
        self.assertEqual(html0.count('<td class="col-id">'), 50)
        self.assertIn("<strong>1–50</strong>", html0)
        self.assertIn('href="/?offset=50"', html0)
        self.assertNotIn("Sorted by last modification", html0)

        resp50 = index_page(offset=50, language="fr")
        self.assertEqual(resp50.status_code, 200)
        html50 = resp50.body.decode("utf-8")
        self.assertEqual(html50.count('<td class="col-id">'), 50)
        self.assertIn("<strong>51–100</strong>", html50)
        self.assertIn('href="/?language=french"', html50)
        self.assertIn('href="/?offset=100&language=french"', html50)

    def test_sequence_page_expiration(self):
        import datetime
        import tempfile
        from src.server import is_sequence_page_stale, PAGE_EXPIRATION_EPOCH, PAGE_MAX_AGE_DAYS

        with tempfile.TemporaryDirectory() as tmp_dir:
            md_path = os.path.join(tmp_dir, "A343708.md")
            # 1. Absent -> périmé
            self.assertTrue(is_sequence_page_stale(md_path))

            with open(md_path, "w", encoding="utf-8") as f:
                f.write("# A343708\n")

            # 2. Antérieur à PAGE_EXPIRATION_EPOCH -> périmé
            old_ts = PAGE_EXPIRATION_EPOCH.timestamp() - 3600
            os.utime(md_path, (old_ts, old_ts))
            self.assertTrue(is_sequence_page_stale(md_path, now_ts=PAGE_EXPIRATION_EPOCH.timestamp() + 60))

            # 3. Récent (après PAGE_EXPIRATION_EPOCH et < 30 jours) -> frais
            fresh_ts = max(PAGE_EXPIRATION_EPOCH.timestamp(), datetime.datetime.now(datetime.timezone.utc).timestamp()) + 10
            os.utime(md_path, (fresh_ts, fresh_ts))
            self.assertFalse(is_sequence_page_stale(md_path, now_ts=fresh_ts + 3600))

            # 4. Plus de 30 jours après sa génération -> périmé
            after_month = fresh_ts + (PAGE_MAX_AGE_DAYS * 86400) + 60
            self.assertTrue(is_sequence_page_stale(md_path, now_ts=after_month))

    def test_author_page_unknown_author_returns_200(self):
        from src.server import author_page
        resp = author_page("Giorgos Kalogeropoulos", language="fr")
        self.assertEqual(resp.status_code, 200)
        body = resp.body.decode("utf-8")
        self.assertIn("Giorgos Kalogeropoulos", body)
        self.assertIn("https://oeis.org/wiki/User:Giorgos_Kalogeropoulos", body)

    def test_auth_profile_bio_and_program_crud(self):
        import tempfile
        import src.server as srv
        from starlette.requests import Request
        from fastapi import HTTPException

        def _make_req(path: str = "/", cookie_token: str | None = None) -> Request:
            headers = []
            if cookie_token:
                headers.append((b"cookie", f"{srv.SESSION_COOKIE_NAME}={cookie_token}".encode("utf-8")))
            return Request({
                "type": "http",
                "method": "GET",
                "path": path,
                "headers": headers,
                "query_string": b"",
            })

        def _extract_cookie(resp) -> str | None:
            for k, v in resp.raw_headers:
                if k.lower() == b"set-cookie":
                    val = v.decode("utf-8")
                    if val.startswith(f"{srv.SESSION_COOKIE_NAME}="):
                        return val.split("=", 1)[1].split(";", 1)[0]
            return None

        orig_db = srv.DB_PATH
        orig_init = srv._SCHEMA_INITIALIZED
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                srv.DB_PATH = os.path.join(tmp_dir, "test_auth.db")
                srv._SCHEMA_INITIALIZED = False

                # 1. Register user Alice
                req0 = _make_req("/register")
                reg_resp = srv.register_submit(
                    req0, username="Alice Euler", email="alice@example.com",
                    password="secret123", password_confirm="secret123", language="fr",
                )
                self.assertEqual(reg_resp.status_code, 303)
                self.assertEqual(reg_resp.headers["location"], "/author/Alice%20Euler")
                alice_token = _extract_cookie(reg_resp)
                self.assertTrue(alice_token)

                # 2. Logout & Login with email
                logout_resp = srv.logout_submit(_make_req("/logout", alice_token))
                self.assertEqual(logout_resp.status_code, 303)
                self.assertIsNone(srv.get_current_user_from_request(_make_req("/", alice_token)))

                login_resp = srv.login_submit(
                    _make_req("/login"), login_id="alice@example.com",
                    password="secret123", next="", language="fr",
                )
                self.assertEqual(login_resp.status_code, 303)
                alice_token = _extract_cookie(login_resp)
                self.assertIsNotNone(srv.get_current_user_from_request(_make_req("/", alice_token)))

                # 3. Update personal page Markdown bio (with raw <script> sanitized)
                bio_resp = srv.update_profile_bio(
                    _make_req("/profile/bio", alice_token),
                    bio_markdown="## À propos\n**Mathématicienne** <script>alert(1)</script>",
                )
                self.assertEqual(bio_resp.status_code, 303)

                page_owner = srv.author_page("Alice Euler", request=_make_req("/author/Alice%20Euler", alice_token), language="fr")
                html_owner = page_owner.body.decode("utf-8")
                self.assertIn("<strong>Mathématicienne</strong>", html_owner)
                self.assertNotIn("<script>alert(1)</script>", html_owner)
                self.assertIn("Modifier ma page personnelle (Markdown)", html_owner)
                self.assertIn("+ Ajouter un programme", html_owner)

                # Anonymous visitor sees bio, NOT edit controls
                page_anon = srv.author_page("Alice Euler", request=_make_req("/author/Alice%20Euler"), language="fr")
                html_anon = page_anon.body.decode("utf-8")
                self.assertIn("<strong>Mathématicienne</strong>", html_anon)
                self.assertNotIn("Modifier ma page personnelle (Markdown)", html_anon)
                self.assertNotIn("+ Ajouter un programme", html_anon)

                # 4. Add a program for A000045
                add_resp = srv.create_program_submit(
                    _make_req("/programs/new", alice_token),
                    sequence_id="45", prog_lang="python", code_type="nth_term",
                    definition_code="def a(n):\n    return n", description="Test", language="fr",
                )
                self.assertEqual(add_resp.status_code, 303)

                conn = srv.get_db()
                impl_row = conn.execute("SELECT id, sequence_id, language, definition_code FROM implementations WHERE sequence_id = 'A000045'").fetchone()
                conn.close()
                self.assertIsNotNone(impl_row)
                impl_id = impl_row["id"]
                self.assertEqual(impl_row["definition_code"], "def a(n):\n    return n")

                # 5. Edit own program
                edit_resp = srv.edit_program_submit(
                    impl_id, _make_req(f"/programs/{impl_id}/edit", alice_token),
                    sequence_id="A000045", prog_lang="pari", code_type="nth_term",
                    definition_code="a(n) = fibonacci(n)", description="Updated", language="fr",
                )
                self.assertEqual(edit_resp.status_code, 303)
                conn = srv.get_db()
                updated = conn.execute("SELECT language, definition_code FROM implementations WHERE id = ?", (impl_id,)).fetchone()
                conn.close()
                self.assertEqual(updated["language"], "pari")
                self.assertEqual(updated["definition_code"], "a(n) = fibonacci(n)")

                # 6. Another user (Bob) cannot edit or delete Alice's program (403)
                bob_reg = srv.register_submit(
                    _make_req("/register"), username="Bob Gauss", email="bob@example.com",
                    password="secret456", password_confirm="secret456", language="fr",
                )
                bob_token = _extract_cookie(bob_reg)
                with self.assertRaises(HTTPException) as ctx_edit:
                    srv.edit_program_submit(
                        impl_id, _make_req(f"/programs/{impl_id}/edit", bob_token),
                        sequence_id="A000045", prog_lang="python", code_type="nth_term",
                        definition_code="hacked", description="", language="fr",
                    )
                self.assertEqual(ctx_edit.exception.status_code, 403)

                with self.assertRaises(HTTPException) as ctx_del:
                    srv.delete_program_submit(impl_id, _make_req(f"/programs/{impl_id}/delete", bob_token))
                self.assertEqual(ctx_del.exception.status_code, 403)

                # 7. Alice deletes her own program
                del_resp = srv.delete_program_submit(impl_id, _make_req(f"/programs/{impl_id}/delete", alice_token))
                self.assertEqual(del_resp.status_code, 303)
                conn = srv.get_db()
                remaining = conn.execute("SELECT COUNT(*) FROM implementations WHERE id = ?", (impl_id,)).fetchone()[0]
                conn.close()
                self.assertEqual(remaining, 0)
        finally:
            srv.DB_PATH = orig_db
            srv._SCHEMA_INITIALIZED = orig_init

    def test_oeis_wiki_fallback_and_copy_to_bio_markdown(self):
        import tempfile
        from unittest.mock import patch
        import src.server as srv
        from starlette.requests import Request

        sample_wiki_html = """
        <div id="mw-content-text"><div class="mw-content-ltr mw-parser-output" lang="en" dir="ltr">
        <p>I'm a computer scientist and <a href="/wiki/Frequency">OEIS contributor</a>.</p>
        <ul><li>First item</li><li>Second <b>bold</b> item</li></ul>
        </div><div class="printfooter">Retrieved from</div></div>
        """
        extracted = srv.extract_oeis_wiki_page_markdown(sample_wiki_html)
        self.assertIsNotNone(extracted)
        self.assertIn("[OEIS contributor](https://oeis.org/wiki/Frequency)", extracted)
        self.assertIn("- First item", extracted)
        self.assertIn("**bold**", extracted)
        self.assertIsNone(srv.extract_oeis_wiki_page_markdown('<div class="noarticletext">empty</div>'))

        def _make_req(path: str = "/", cookie_token: str | None = None) -> Request:
            headers = []
            if cookie_token:
                headers.append((b"cookie", f"{srv.SESSION_COOKIE_NAME}={cookie_token}".encode("utf-8")))
            return Request({"type": "http", "method": "GET", "path": path, "headers": headers, "query_string": b""})

        def _extract_cookie(resp) -> str | None:
            for k, v in resp.raw_headers:
                if k.lower() == b"set-cookie":
                    val = v.decode("utf-8")
                    if val.startswith(f"{srv.SESSION_COOKIE_NAME}="):
                        return val.split("=", 1)[1].split(";", 1)[0]
            return None

        orig_db = srv.DB_PATH
        orig_init = srv._SCHEMA_INITIALIZED
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                srv.DB_PATH = os.path.join(tmp_dir, "test_oeis_bio.db")
                srv._SCHEMA_INITIALIZED = False

                reg = srv.register_submit(
                    _make_req("/register"), username="Philippe Guglielmetti",
                    email="philippe@example.com", password="secret123", password_confirm="secret123", language="fr",
                )
                token = _extract_cookie(reg)

                with patch.object(srv, "fetch_oeis_user_wiki_markdown", return_value=extracted):
                    # Anonymous visitor sees OEIS content, NOT copy button
                    anon_html = srv.author_page("Philippe Guglielmetti", request=_make_req("/author/Philippe%20Guglielmetti"), language="fr").body.decode("utf-8")
                    self.assertIn("OEIS contributor", anon_html)
                    self.assertNotIn("copy from OEIS.org", anon_html)

                    # Logged-in owner sees OEIS content AND "copy from OEIS.org" button
                    owner_html = srv.author_page("Philippe Guglielmetti", request=_make_req("/author/Philippe%20Guglielmetti", token), language="fr").body.decode("utf-8")
                    self.assertIn("OEIS contributor", owner_html)
                    self.assertIn("copy from OEIS.org", owner_html)
                    self.assertIn('action="/profile/bio/copy-oeis"', owner_html)

                    # Clicking "copy from OEIS.org" persists it to bio_markdown
                    copy_resp = srv.copy_profile_bio_from_oeis(_make_req("/profile/bio/copy-oeis", token))
                    self.assertEqual(copy_resp.status_code, 303)

                conn = srv.get_db()
                saved_bio = conn.execute("SELECT bio_markdown FROM users WHERE username = 'Philippe Guglielmetti'").fetchone()[0]
                conn.close()
                self.assertEqual(saved_bio, extracted)

                # Now bio_markdown is non-empty -> no longer shows OEIS fallback / copy button
                after_html = srv.author_page("Philippe Guglielmetti", request=_make_req("/author/Philippe%20Guglielmetti", token), language="fr").body.decode("utf-8")
                self.assertIn("OEIS contributor", after_html)
                self.assertNotIn("copy from OEIS.org", after_html)
        finally:
            srv.DB_PATH = orig_db
            srv._SCHEMA_INITIALIZED = orig_init

    def test_search_page_pagination_when_more_than_50_results(self):
        from unittest.mock import patch
        import src.server as srv

        fake_all = [
            {"id": f"A{i:06d}", "name": f"Seq {i}", "terms": "1, 2, 3", "score": 100 - (i % 10), "match_desc": "match"}
            for i in range(1, 126)
        ]

        def fake_search_paginated(query_str, limit=50, offset=0):
            return fake_all[offset:offset + limit], len(fake_all)

        with patch.object(srv.search_engine, "search_paginated", side_effect=fake_search_paginated):
            resp0 = srv.search_page(q="2027", language="fr", offset=0)
            html0 = resp0.body.decode("utf-8")
            self.assertIn('class="seq-pagination"', html0)
            self.assertIn("<strong>1–50</strong> / 125", html0)
            self.assertIn('href="/search?q=2027&offset=50&language=french"', html0)

            resp50 = srv.search_page(q="2027", language="en", offset=50)
            html50 = resp50.body.decode("utf-8")
            self.assertIn("<strong>51–100</strong> / 125", html50)
            self.assertIn('href="/search?q=2027"', html50)
            self.assertIn('href="/search?q=2027&offset=100"', html50)

        # <= 50 results -> no pagination bar
        with patch.object(srv.search_engine, "search_paginated", return_value=(fake_all[:12], 12)):
            resp_small = srv.search_page(q="2027", language="fr", offset=0)
            html_small = resp_small.body.decode("utf-8")
            self.assertNotIn('class="seq-pagination"', html_small)

    def test_author_page_language_tabs_and_pagination(self):
        import tempfile
        from unittest.mock import patch
        import src.server as srv

        orig_db = srv.DB_PATH
        orig_init = srv._SCHEMA_INITIALIZED
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                srv.DB_PATH = os.path.join(tmp_dir, "test_author_pag.db")
                srv._SCHEMA_INITIALIZED = False
                conn = srv.get_db()
                cur = conn.cursor()
                cur.execute(
                    "INSERT INTO users (username, email, password_hash, role) VALUES ('Robert Israel', 'ri@oeis.local', 'x', 'contributor')"
                )
                uid = cur.lastrowid
                # 60 Maple programs + 15 Python programs
                for i in range(1, 61):
                    sid = f"A{i:06d}"
                    cur.execute("INSERT OR IGNORE INTO sequences (id, name) VALUES (?, ?)", (sid, f"Seq {i}"))
                    cur.execute(
                        "INSERT INTO implementations (sequence_id, user_id, status, language, author, definition_code) VALUES (?, ?, 'approved', 'maple', 'Robert Israel', ?)",
                        (sid, uid, f"f := n -> n + {i};"),
                    )
                for i in range(61, 76):
                    sid = f"A{i:06d}"
                    cur.execute("INSERT OR IGNORE INTO sequences (id, name) VALUES (?, ?)", (sid, f"Seq {i}"))
                    cur.execute(
                        "INSERT INTO implementations (sequence_id, user_id, status, language, author, definition_code) VALUES (?, ?, 'approved', 'python', 'Robert Israel', ?)",
                        (sid, uid, f"def a(n): return n + {i}"),
                    )
                conn.commit()
                conn.close()

                with patch.object(srv, "fetch_oeis_user_wiki_markdown", return_value=None):
                    # 1. Default view: All (75), paginated 1-50
                    html_all = srv.author_page("Robert Israel", language="fr", offset=0).body.decode("utf-8")
                    self.assertIn("Tous (75)", html_all)
                    self.assertIn("Maple (60)", html_all)
                    self.assertIn("Python (15)", html_all)
                    self.assertEqual(html_all.count('class="author-code-card"'), 50)
                    self.assertIn("<strong>1–50</strong> / 75", html_all)
                    self.assertIn('offset=50', html_all)

                    # 2. Maple tab, page 2 (offset=50): 10 programs (51-60 / 60)
                    html_maple2 = srv.author_page("Robert Israel", language="en", code_lang="maple", offset=50).body.decode("utf-8")
                    self.assertEqual(html_maple2.count('class="author-code-card"'), 10)
                    self.assertIn("<strong>51–60</strong> / 60", html_maple2)
                    self.assertIn('href="/author/Robert%20Israel?code_lang=maple"', html_maple2)

                    # 3. Python tab (15 programs <= 50): all 15 shown, no pagination
                    html_py = srv.author_page("Robert Israel", language="en", code_lang="python", offset=0).body.decode("utf-8")
                    self.assertEqual(html_py.count('class="author-code-card"'), 15)
                    self.assertNotIn('class="seq-pagination"', html_py)
        finally:
            srv.DB_PATH = orig_db
            srv._SCHEMA_INITIALIZED = orig_init


if __name__ == "__main__":
    unittest.main()


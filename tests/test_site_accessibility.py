from __future__ import annotations

import pathlib
import re

from visual_sentiment_mcp.dashboard import render_studio_html
from visual_sentiment_mcp.lan_share import render_lan_signin_gate_html

ROOT = pathlib.Path(__file__).resolve().parent.parent
SITE_DIR = ROOT / "site"
HTML_PAGES = ["index.html", "architecture.html", "tools.html", "privacy.html"]
LOCALES = ["en", "es", "fr", "de", "ja", "ko", "zh", "ar", "pt", "hi"]


def test_site_html_landmarks_skip_links_and_locale_controls() -> None:
    for page_name in HTML_PAGES:
        text = (SITE_DIR / page_name).read_text(encoding="utf-8")
        assert '<html lang="en" dir="ltr">' in text, f"{page_name} missing lang/dir"
        assert 'class="skip-link" href="#main-content"' in text, f"{page_name} missing skip link"
        assert '<header class="site-header" role="banner">' in text
        assert '<nav class="nav" aria-label="Primary navigation">' in text
        assert '<main id="main-content" class="container" tabindex="-1">' in text
        assert 'id="site-live-status"' in text and 'aria-live="polite"' in text
        assert '<footer class="footer" role="contentinfo">' in text
        assert 'id="site-lang-select"' in text
        assert 'id="nav-toggle"' in text and 'aria-controls="nav-links"' in text
        assert '<script src="i18n.js" defer></script>' in text
        for loc in LOCALES:
            assert f'value="{loc}"' in text, f"{page_name} missing locale option {loc}"

    tools_html = (SITE_DIR / "tools.html").read_text(encoding="utf-8")
    assert 'class="table-wrap"' in tools_html
    assert '<th scope="col">Tool</th>' in tools_html


def test_site_css_and_i18n_js_compliance() -> None:
    css = (SITE_DIR / "styles.css").read_text(encoding="utf-8")
    assert ".skip-link" in css
    assert ":focus-visible" in css
    assert ".table-wrap" in css
    assert "@media (max-width: 760px)" in css
    assert "@media (prefers-reduced-motion: reduce)" in css

    js = (SITE_DIR / "i18n.js").read_text(encoding="utf-8")
    for loc in LOCALES:
        assert re.search(rf'\b{loc}\b', js), f"Missing {loc} in site/i18n.js"
    assert "Intl.Locale" in js
    assert "navigator.languages" in js
    assert '"rtl"' in js


def test_studio_dashboard_aria_keyboard_and_locale() -> None:
    html = render_studio_html().decode("utf-8")
    assert '<html lang="en" dir="ltr">' in html
    assert 'class="skip-link" href="#center-pane"' in html
    assert 'role="banner"' in html
    assert 'role="tablist"' in html
    assert html.count('role="tab"') >= 3
    assert html.count('role="tabpanel"') >= 3
    assert 'role="dialog" aria-modal="true" aria-labelledby="vlm-modal-title"' in html
    assert 'role="dialog" aria-modal="true" aria-labelledby="install-modal-title"' in html
    assert 'id="studio-lang-select"' in html
    assert ":focus-visible" in html
    assert "@media (prefers-reduced-motion: reduce)" in html
    assert "@media (max-width: 960px)" in html
    assert "Intl.Locale" in html
    assert "navigator.languages" in html
    for loc in LOCALES:
        assert f'value="{loc}"' in html


def test_lan_gate_aria_and_locale_auto_init() -> None:
    gate = render_lan_signin_gate_html(
        "Roshi's Visual Sentiment Studio",
        canonical_hostname="roshi.visual-sentiment.local",
    ).decode("utf-8")
    assert '<html lang="en" dir="ltr">' in gate
    assert 'class="skip-link" href="#main-gate"' in gate
    assert '<main id="main-gate"' in gate
    assert '<label for="tok-input"' in gate
    assert 'id="err-box" role="alert" aria-live="polite"' in gate
    assert 'id="status-msg" role="status" aria-live="polite"' in gate
    assert 'id="gate-lang-select"' in gate
    assert ":focus-visible" in gate
    assert "@media (prefers-reduced-motion: reduce)" in gate
    assert "Intl.Locale" in gate
    assert "navigator.languages" in gate
    for loc in LOCALES:
        assert f'value="{loc}"' in gate

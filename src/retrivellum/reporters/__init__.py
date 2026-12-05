"""Report renderers for Retrivellum (HTML, Markdown, JSON, Rich terminal)."""

from retrivellum.reporters.html import render_html_report, write_html_report
from retrivellum.reporters.json import render_json_report, write_json_report
from retrivellum.reporters.markdown import render_markdown_report, write_markdown_report
from retrivellum.reporters.terminal import (
    render_comparison_terminal,
    render_query_explanation_terminal,
)

__all__ = [
    "render_comparison_terminal",
    "render_html_report",
    "render_json_report",
    "render_markdown_report",
    "render_query_explanation_terminal",
    "write_html_report",
    "write_json_report",
    "write_markdown_report",
]

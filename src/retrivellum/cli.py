"""Minimal CLI bootstrap entrypoint for Retrivellum."""

from __future__ import annotations

import typer

from retrivellum.version import __version__

app = typer.Typer(
    name="retrivellum",
    help="Every retrieval change. Explained. RAG regression testing and evidence-alignment CLI.",
    no_args_is_help=True,
    add_completion=False,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"retrivellum {__version__}")
        raise typer.Exit(code=0)


@app.callback()
def root_options(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="Show the Retrivellum version and exit.",
    ),
) -> None:
    """Retrivellum CLI root command."""


def main() -> None:
    """Console script entry point."""
    app()


if __name__ == "__main__":
    main()

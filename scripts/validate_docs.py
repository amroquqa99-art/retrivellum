"""Validate documentation links, SVG safety, YAML/CFF manifests, and license consistency."""

from __future__ import annotations

import argparse
import re
import sys
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from pathlib import Path

import yaml

_MARKDOWN_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+[\"'][^\"']*[\"'])?\)")
_HTML_ASSET_RE = re.compile(r"""(?:src|srcset)=["']([^"']+)["']""")
_FENCED_CODE_RE = re.compile(r"```.*?```", re.DOTALL)
_SVG_DISALLOWED_RE = re.compile(r"(<script\b|<foreignobject\b|javascript:)", re.IGNORECASE)
_SVG_URL_RE = re.compile(r"https?://[^\s\"'<>]+", re.IGNORECASE)
_ALLOWED_SVG_URLS = frozenset(
    {
        "http://www.w3.org/2000/svg",
        "http://www.w3.org/1999/xlink",
    }
)


def _iter_markdown_files(root: Path) -> Iterable[Path]:
    readme = root / "README.md"
    if readme.is_file():
        yield readme
    docs_dir = root / "docs"
    if docs_dir.is_dir():
        yield from sorted(docs_dir.rglob("*.md"))


def _strip_target(raw_target: str) -> str:
    target = raw_target.strip().strip("<>")
    if "#" in target:
        target = target.split("#", 1)[0]
    if "?" in target:
        target = target.split("?", 1)[0]
    return target.strip()


def _is_external_or_anchor(target: str) -> bool:
    return (
        not target
        or target.startswith("#")
        or target.startswith("http://")
        or target.startswith("https://")
        or target.startswith("mailto:")
        or target.startswith("data:")
    )


def validate_svgs(root: Path) -> list[str]:
    errors: list[str] = []
    assets_dir = root / "assets"
    if not assets_dir.is_dir():
        return errors

    for svg_path in sorted(assets_dir.rglob("*.svg")):
        content = svg_path.read_text(encoding="utf-8")
        try:
            parsed = ET.fromstring(content)
        except ET.ParseError as exc:
            errors.append(f"{svg_path.relative_to(root)}: invalid XML ({exc})")
            continue

        if not parsed.tag.endswith("svg"):
            errors.append(f"{svg_path.relative_to(root)}: root tag is not <svg>")

        match = _SVG_DISALLOWED_RE.search(content)
        if match is not None:
            errors.append(f"{svg_path.relative_to(root)}: disallowed token {match.group(1)!r}")
        for url in _SVG_URL_RE.findall(content):
            if url not in _ALLOWED_SVG_URLS:
                errors.append(f"{svg_path.relative_to(root)}: disallowed external URL {url!r}")
    return errors


def validate_yaml_files(root: Path) -> list[str]:
    errors: list[str] = []
    candidates: list[Path] = []
    github_dir = root / ".github"
    if github_dir.is_dir():
        candidates.extend(sorted(github_dir.rglob("*.yml")))
        candidates.extend(sorted(github_dir.rglob("*.yaml")))

    for static_name in ("CITATION.cff", "retrivellum.yaml"):
        candidate = root / static_name
        if candidate.is_file():
            candidates.append(candidate)

    for yaml_path in candidates:
        try:
            yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            errors.append(f"{yaml_path.relative_to(root)}: invalid YAML ({exc})")
    return errors


def validate_markdown_links(root: Path) -> list[str]:
    errors: list[str] = []
    for md_path in _iter_markdown_files(root):
        text = md_path.read_text(encoding="utf-8")
        stripped = _FENCED_CODE_RE.sub("", text)

        raw_targets: list[str] = []
        raw_targets.extend(_MARKDOWN_LINK_RE.findall(stripped))
        raw_targets.extend(_HTML_ASSET_RE.findall(stripped))

        for raw_target in raw_targets:
            # Handle srcset comma/space entries conservatively while ignoring pure external URLs.
            candidate_token = raw_target.split(",")[0].strip().split()[0]
            if _is_external_or_anchor(candidate_token):
                continue
            target_rel = _strip_target(candidate_token)
            if _is_external_or_anchor(target_rel):
                continue
            resolved = (md_path.parent / target_rel).resolve()
            if not resolved.exists():
                errors.append(
                    f"{md_path.relative_to(root)}: broken relative reference {raw_target!r}"
                )
    return errors


def validate_license_consistency(root: Path) -> list[str]:
    errors: list[str] = []
    license_file = root / "LICENSE"
    pyproject_file = root / "pyproject.toml"
    readme_file = root / "README.md"

    if not license_file.is_file():
        errors.append("LICENSE file is missing")
    elif "MIT" not in license_file.read_text(encoding="utf-8"):
        errors.append("LICENSE does not declare MIT")

    if not pyproject_file.is_file():
        errors.append("pyproject.toml file is missing")
    elif "MIT" not in pyproject_file.read_text(encoding="utf-8"):
        errors.append("pyproject.toml does not declare MIT license")

    if not readme_file.is_file():
        errors.append("README.md file is missing")
    elif "MIT" not in readme_file.read_text(encoding="utf-8"):
        errors.append("README.md does not reference MIT license")

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("."),
        help="Repository root directory to validate.",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()

    errors: list[str] = []
    errors.extend(validate_svgs(root))
    errors.extend(validate_yaml_files(root))
    errors.extend(validate_markdown_links(root))
    errors.extend(validate_license_consistency(root))

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    print(f"Docs validation passed for {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

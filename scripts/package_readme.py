"""Pin the relative links and images of a README to the release tag, for PyPI and npm.

PyPI and npmjs.com show the README without the repository around it, where a relative path leads nowhere. This
rewrites each one as an absolute URL at the tag v<version> (the version of src/harnesstax/__init__.py beside the
README): images from raw.githubusercontent.com, links to github.com. It runs on the copy that gets packaged, never on
the repository's own README:

    git archive v0.1.0 | tar -x -C /tmp/release
    python3 scripts/package_readme.py /tmp/release/README.md

It stops, changing nothing, if a path is not in that copy.
"""

import re
import sys
from pathlib import Path

REPO = "HarnessTax/harnesstax"
# A path in an HTML attribute (src="..."), or in a Markdown link or image ([text](...), ![alt](...)).
ATTRIBUTE = re.compile(r'\b(src|srcset|href)="([^"]+)"')
MARKDOWN = re.compile(r"(!?)(\[[^\]]*\])\(([^)\s]+)\)")


def pin(readme: Path) -> tuple[str, list[str]]:
    """The text of `readme` with each relative path an absolute URL at the release tag, and those URLs."""
    root = readme.resolve().parent
    version = re.search(r'__version__ = "([^"]+)"', (root / "src" / "harnesstax" / "__init__.py").read_text())[1]
    tag, pinned = f"v{version}", []

    def url(path: str, image: bool) -> str:
        if re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*:|#|/", path):  # a URL, an anchor or an absolute path: kept
            return path
        file = path.split("#")[0]
        if not (root / file).exists():
            sys.exit(f"{readme}: {path} is not in {root}")
        if image:
            pinned.append(f"https://raw.githubusercontent.com/{REPO}/{tag}/{file}")
        else:
            pinned.append(f"https://github.com/{REPO}/{'tree' if (root / file).is_dir() else 'blob'}/{tag}/{path}")
        return pinned[-1]

    text = readme.read_text()
    text = ATTRIBUTE.sub(lambda m: f'{m[1]}="{url(m[2], m[1] != "href")}"', text)
    return MARKDOWN.sub(lambda m: f"{m[1]}{m[2]}({url(m[3], m[1] == '!')})", text), pinned


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    readme = Path(sys.argv[1])
    text, pinned = pin(readme)
    readme.write_text(text)
    for url in pinned:
        print(url)

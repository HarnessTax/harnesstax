"""Run HarnessTax from this repository: `python3 integrations/run_harnesstax.py [arguments]`. The plug-ins call it.

A plug-in's hook runs in the user's project folder, and `python3 -m harnesstax` would put that folder first on the
module path, where a project file such as json.py would take the place of Python's own module. A script's own
folder comes first instead, and this script swaps it for the repository's src/ before importing anything else.
"""

import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parent.parent / "src")

from harnesstax.cli import main  # noqa: E402  (after the path is set)

sys.exit(main())

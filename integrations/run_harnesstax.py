"""Run HarnessTax from this repository: `python3 integrations/run_harnesstax.py [arguments]`. The plug-ins call it.

A plug-in's hook runs in the user's project folder, and `python3 -m harnesstax` would put that folder first on the
module path, where a project file such as json.py would take the place of Python's own module. A script's own
folder comes first instead, and this script swaps it for the repository's src/ before importing anything else.

`harnesstax all` reads the logs in several processes. Where each starts as a new Python (on macOS, and on Linux from
Python 3.14), it runs this script again for its path, but not the command.
"""

import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parent.parent / "src")

if __name__ == "__main__":  # not in a process that reads logs, which imports this script under another name
    from harnesstax.cli import main

    sys.exit(main())

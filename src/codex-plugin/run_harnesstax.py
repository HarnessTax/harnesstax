"""Run HarnessTax in Codex's plug-in: `python3 codex-plugin/run_harnesstax.py [arguments]` in the plug-in's folder,
the repository's src/. Codex installs that folder alone: it asks to trust a plug-in's hooks again whenever the copy
it made of the plug-in changes, and a copy of the whole repository would change with every clone, through its .git.

Like integrations/run_harnesstax.py, which the other plug-ins run, it swaps its own folder on the module path for
the plug-in's folder before importing anything else, so that no file of the user's project, where a hook runs, takes
the place of one of Python's modules. Processes that read logs run it again for its path, not the command.
"""

import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parent.parent)

if __name__ == "__main__":  # not in a process that reads logs, which imports this script under another name
    from harnesstax.cli import main

    sys.exit(main())

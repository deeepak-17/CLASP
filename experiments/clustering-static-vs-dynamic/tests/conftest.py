"""Test this repository's packages, not whatever checkout the shared .venv's
editable installs point at (see real_driver.REPO_PACKAGE_SRC)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import real_driver  # noqa: E402

real_driver.pin_repo_packages()

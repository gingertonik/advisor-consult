"""Load the plugin directory as the package ``advisor_consult`` (the dir name has a dash).

Mirrors hermes_cli/plugins_loader.py: spec_from_file_location with submodule_search_locations,
so the plugin's relative imports resolve the same way under test as under Hermes.
"""
import importlib.util
import sys
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parent.parent
NAME = "advisor_consult"


def load():
    if NAME in sys.modules:
        return sys.modules[NAME]
    spec = importlib.util.spec_from_file_location(
        NAME, PLUGIN_DIR / "__init__.py", submodule_search_locations=[str(PLUGIN_DIR)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[NAME] = module
    spec.loader.exec_module(module)
    return module

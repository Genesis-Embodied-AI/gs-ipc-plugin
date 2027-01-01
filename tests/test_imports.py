import subprocess
import sys

import pytest


@pytest.mark.no_init
def test_plugin_imports():
    # A separate process, since the plugin must import before 'gs.init' runs and without side effects.
    script = """
import importlib
import pkgutil

import gs_ipc

for module in pkgutil.walk_packages(gs_ipc.__path__, "gs_ipc."):
    importlib.import_module(module.name)
"""
    subprocess.run([sys.executable, "-c", script], check=True)

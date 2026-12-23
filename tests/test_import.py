"""The package works without Blender, and says so when Blender is needed."""

import subprocess
import sys


def test_without_blender():
    code = """
import sys
sys.modules["bpy"] = None
from speckle import SpeckleImage
SpeckleImage((20, 10), 4, seed=0).gen_pattern()
try:
    from speckle import VirtExp
except ImportError as error:
    assert "README" in str(error), error
else:
    raise AssertionError("VirtExp was imported without bpy")
"""
    subprocess.run([sys.executable, "-c", code], check=True)

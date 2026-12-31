# -*- coding: utf-8 -*-

import subprocess
import sys
from pathlib import Path

import pytest

import amrex.space3d as amr


def test_concatenate():
    pltname = amr.concatenate("plt", 1000, 5)
    assert pltname == "plt01000"


def test_print():
    print("hello from everyone")
    amr.Print("byeee from IO processor")


@pytest.mark.skipif(
    not list(Path(amr.__file__).parents[1].glob("space2d/amrex_2d_pybind.*")),
    reason="needs a build with AMReX_SPACEDIM=2",
)
def test_import_two_dimensionalities():
    """This is not supported and must raise, not crash the interpreter."""
    code = "import amrex.space3d; import amrex.space2d"
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert out.returncode == 1, out.stderr
    assert "ImportError: Cannot import pyAMReX" in out.stderr

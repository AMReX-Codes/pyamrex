#!/usr/bin/env python3
#
# Copyright 2026 The AMReX Community
#
# License: BSD-3-Clause-LBNL
#
"""Generate .pyi stub files for a package with nanobind bindings.

This wraps nanobind's stub generator, which only describes what is implemented
in C++. pyAMReX adds methods to the bound classes that are written in Python,
e.g., ``MultiFab.to_xp``. Those need to be in the stubs, too, for our Sphinx
documentation and for auto-completion.

Usage: update_stub.py <output directory> <module> [<module> ...]
"""

import ast
import enum
import importlib
import sys
import types
from pathlib import Path

from nanobind.stubgen import StubGen


class PackageStubGen(StubGen):
    def put(self, value, name=None, parent=None):
        """Describe module attributes that nanobind skips."""
        if isinstance(parent, enum.EnumType) and name in ("__repr__", "__str__"):
            # keep the ones of enum.Enum: our Sphinx documentation executes the
            # stubs and prints enum values in default arguments
            return
        if isinstance(parent, types.ModuleType):
            if name == "xp":  # the array module matching the build, e.g., NumPy
                self.bind(value.__name__, name=name, export=True)
                return
            if name == "__version__":
                self.put_value(value, name, parent)
                return
        super().put(value, name, parent)

    def put_function(self, fn, name=None, parent=None):
        """Describe Python functions that were added to a class as its members.

        nanobind looks at the module that defines a function. If this is not
        the module of the class, it writes an import instead of a method.
        """
        is_member = len(self.stack) > 1 and isinstance(self.stack[-2], (type, property))
        if is_member and name:
            if isinstance(fn, types.FunctionType):
                fn = self.as_member(fn, name)
            elif isinstance(fn, (classmethod, staticmethod)):
                if isinstance(fn.__func__, types.FunctionType):
                    fn = type(fn)(self.as_member(fn.__func__, name))
        super().put_function(fn, name, parent)

    def as_member(self, fn, name):
        """Copy a function as if it was defined under this name in our module."""
        member = types.FunctionType(
            fn.__code__, fn.__globals__, name, fn.__defaults__, fn.__closure__
        )
        member.__kwdefaults__ = fn.__kwdefaults__
        member.__annotations__ = fn.__annotations__
        member.__doc__ = fn.__doc__
        member.__module__ = self.module.__name__
        return member

    def get(self):
        """Add what is needed to import the stub like a regular Python module.

        Our Sphinx documentation does this. The evaluation of annotations needs
        to be postponed, because classes refer to themselves and to classes that
        are defined later. ``automodule`` needs ``__all__``.
        """
        stub = super().get()
        tree = ast.parse(stub)

        names = set()
        for node in tree.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                names.add(node.name)
            elif isinstance(node, ast.AnnAssign):
                names.add(node.target.id)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                names.update(alias.asname for alias in node.names)
        public = sorted(
            name for name in names & vars(self.module).keys() if name[0] != "_"
        )

        # the docstring must stay the first statement
        lines = stub.splitlines(keepends=True)
        pos = tree.body[0].end_lineno if ast.get_docstring(tree) else 0
        header = [
            "from __future__ import annotations\n\n",
            f"__all__: list[str] = {public}\n\n",
        ]
        return "".join(lines[:pos] + header + lines[pos:])


def write_stubs(module, package_dir):
    """Write the stub of a module and of all its submodules."""
    getattr(module, "xp", None)  # added to the module on first access

    submodules = [
        member
        for member in vars(module).values()
        if isinstance(member, types.ModuleType)
        and member.__name__.rpartition(".")[0] == module.__name__
    ]

    name = module.__name__.rpartition(".")[2]
    if submodules or hasattr(module, "__path__"):
        package_dir = package_dir / name
        path = package_dir / "__init__.pyi"
    else:
        path = package_dir / f"{name}.pyi"

    stub = PackageStubGen(module)
    stub.put(module)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(stub.get(), encoding="utf-8")
    print(f"{module.__name__}: {path}")

    for submodule in submodules:
        write_stubs(submodule, package_dir)


if __name__ == "__main__":
    output_dir = Path(sys.argv[1])
    for module_name in sys.argv[2:]:
        parents = module_name.split(".")[:-1]
        write_stubs(
            importlib.import_module(module_name), output_dir.joinpath(*parents)
        )

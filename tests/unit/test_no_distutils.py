# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import ast
import pathlib
import unittest

MONAILABEL_ROOT = pathlib.Path(__file__).parent.parent.parent / "monailabel"


class TestNoDistutils(unittest.TestCase):
    """distutils was removed from the Python 3.12 stdlib (PEP 632).
    The monailabel package must not import it and depend on the setuptools shim."""

    def test_no_distutils_import_in_runtime_modules(self):
        violations = []
        for py_file in sorted(MONAILABEL_ROOT.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and "distutils" in node.module:
                    violations.append(f"{py_file.relative_to(MONAILABEL_ROOT)}: from {node.module} import ...")
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if "distutils" in alias.name:
                            violations.append(f"{py_file.relative_to(MONAILABEL_ROOT)}: import {alias.name}")
        if violations:
            self.fail(
                "distutils was removed from the Python 3.12 stdlib (PEP 632). "
                "Remove these imports:\n" + "\n".join(violations)
            )


if __name__ == "__main__":
    unittest.main()

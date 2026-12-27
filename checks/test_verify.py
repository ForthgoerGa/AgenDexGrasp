import ast
from pathlib import Path
import tempfile
import tomllib
import unittest
from unittest.mock import patch

import verify


class VerifyBoundariesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = tomllib.loads(verify.RULES_PATH.read_text(encoding="utf-8"))

    def test_dag_prevents_public_to_trusted_edges(self) -> None:
        closure = verify.validate_dag(self.config)
        for public_mod in ("dg_contracts", "dg_sdk", "dg_primitives", "skills", "entries"):
            for dep in closure[public_mod]:
                self.assertFalse(self.config["modules"][dep]["path"].startswith("trusted/"))

    def test_public_cannot_import_trusted_or_engine(self) -> None:
        bad_trusted = ast.parse("import dg_sim\n")
        with self.assertRaises(ValueError):
            verify.check_python_imports(
                self.config,
                Path("library/skills/src/skills/example.py"),
                bad_trusted,
                "skills",
                Path("library/skills"),
            )
        bad_engine = ast.parse("import omni.usd\n")
        with self.assertRaises(ValueError):
            verify.check_python_imports(
                self.config,
                Path("packages/dg_sdk/src/dg_sdk/example.py"),
                bad_engine,
                "dg_sdk",
                Path("packages/dg_sdk"),
            )

    def test_text_assets_in_binary_roots_receive_hygiene_checks(self) -> None:
        samples = (
            "/" + "Users/example/file",
            "10." + "0.0.1",
            "fd00" + "::1",
            "-----BEGIN " + "PRIVATE KEY-----",
            "ghp_" + "example",
        )
        with tempfile.TemporaryDirectory() as tmp, patch.object(verify, "REPO_ROOT", Path(tmp)):
            root = Path(tmp) / "assets/robots"
            root.mkdir(parents=True)
            for suffix in (".urdf", ".txt", ".csv"):
                path = root / ("example" + suffix)
                for sample in samples:
                    with self.subTest(suffix=suffix, sample=sample):
                        path.write_text("header\n" + sample, encoding="utf-8")
                        with self.assertRaisesRegex(ValueError, rf"example{suffix}:2 forbidden"):
                            verify.check_structure(self.config)
                path.unlink()

    def test_comments_allow_shebang_license_and_invariants_and_ignore_strings(self) -> None:
        verify.check_python_comments(
            Path("example.py"),
            "#!/usr/bin/env python3\n"
            "# SPDX-License-Identifier: Apache-2.0\n"
            "# INVARIANT: Rotations preserve distances.\n"
            "x = '# TODO a string'\n",
        )

    def test_comments_reject_invalid_forms_and_tags_with_line_numbers(self) -> None:
        for comment in (
            "# plain text", "#!python", "# INVARIANT:   ", "# SPDX-License-Identifier: ",
            "# SPDX-License-Identifier: MIT more", "x = 0  # prose",
            *(f"# INVARIANT: Radius is positive. {tag}" for tag in ("TODO", "FIXME", "HACK", "XXX")),
        ):
            with self.subTest(comment=comment), self.assertRaisesRegex(ValueError, r"example\.pyi:2 "):
                verify.check_python_comments(Path("example.pyi"), "\n" + comment)
        with self.assertRaisesRegex(ValueError, "forbidden comment tag"):
            verify.check_python_comments(Path("example.py"), "#!python TODO")

    def test_structure_checks_source_and_stub_comments_in_each_checked_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.object(verify, "REPO_ROOT", Path(tmp)):
            for root in verify.CHECKED_ROOTS:
                for suffix in verify.PYTHON_SUFFIXES:
                    with self.subTest(root=root, suffix=suffix):
                        path = Path(tmp) / root / ("example" + suffix)
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_text("# narrative\n", encoding="utf-8")
                        with self.assertRaisesRegex(ValueError, "invalid Python comment"):
                            verify.check_structure(self.config)
                        path.unlink()

    def test_hygiene_blocks_private_paths_and_tokens(self) -> None:
        home_sample = "/" + "home/alice/secret.txt"
        with self.assertRaises(ValueError):
            verify.check_hygiene(Path("README.md"), home_sample)
        ip_sample = "192." + "168.1.42"
        with self.assertRaises(ValueError):
            verify.check_hygiene(Path("README.md"), ip_sample)


if __name__ == "__main__":
    unittest.main()

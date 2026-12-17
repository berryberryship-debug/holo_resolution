"""Patch tests/test_qpsi_bridge.py : imports + JsonReportTests.

Usage :
    cd ~/holo_resolution
    python patch_qpsi_tests.py

Idempotent dans le cas nominal. N'écrit le fichier qu'à la toute fin.
"""

import re
from pathlib import Path

TARGET = Path("tests/test_qpsi_bridge.py")
text = TARGET.read_text(encoding="utf-8")

# 1) Imports
old_imports = (
    "import json\n"
    "import tempfile\n"
    "import unittest\n"
    "from pathlib import Path\n"
)
new_imports = (
    "import json\n"
    "import stat\n"
    "import tempfile\n"
    "import unittest\n"
    "from pathlib import Path\n"
    "from unittest.mock import patch\n"
)
if new_imports not in text:
    if old_imports not in text:
        raise SystemExit("Imports bloc introuvable — abandon.")
    text = text.replace(old_imports, new_imports, 1)

# 2) Remplacement de la classe JsonReportTests
new_class = '''# ============================================================================
# JSON report serialization
# ============================================================================

class JsonReportTests(unittest.TestCase):
    """Tests for safe and atomic JSON report serialization."""

    def test_json_report_is_written_and_readable(self):
        payload = {
            "project": "HOLO-RESOLUTION",
            "module": "QPSI",
            "samples": 100,
            "valid": True,
        }

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"

            write_json_report(
                str(path),
                payload,
            )

            self.assertTrue(path.exists())

            with path.open(
                "r",
                encoding="utf-8",
            ) as handle:
                recovered = json.load(handle)

        self.assertEqual(
            recovered,
            payload,
        )

    def test_json_report_rejects_nan(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"

            with self.assertRaises(ValueError):
                write_json_report(
                    str(path),
                    {"value": np.nan},
                )

    def test_json_report_rejects_infinity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"

            with self.assertRaises(ValueError):
                write_json_report(
                    str(path),
                    {"value": np.inf},
                )

    def test_json_report_rejects_empty_path(self):
        with self.assertRaises(ValueError):
            write_json_report(
                " ",
                {"valid": True},
            )

    def test_json_report_rejects_non_dictionary_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"

            with self.assertRaises(ValueError):
                write_json_report(
                    str(path),
                    [1, 2, 3],
                )

    def test_invalid_nan_does_not_modify_existing_report(self):
        original = b'{"original": true}\\n'

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            path.write_bytes(original)

            with self.assertRaises(ValueError):
                write_json_report(
                    str(path),
                    {"value": np.nan},
                )

            self.assertEqual(
                path.read_bytes(),
                original,
            )

    def test_nonserializable_payload_does_not_modify_existing_report(self):
        original = b'{"original": true}\\n'

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            path.write_bytes(original)

            with self.assertRaises(TypeError):
                write_json_report(
                    str(path),
                    {"unsupported": object()},
                )

            self.assertEqual(
                path.read_bytes(),
                original,
            )

    def test_replace_failure_preserves_existing_report(self):
        original = b'{"original": true}\\n'

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            path.write_bytes(original)

            with patch(
                "qpsi_audit.os.replace",
                side_effect=OSError("Simulated atomic replacement failure"),
            ):
                with self.assertRaises(OSError):
                    write_json_report(
                        str(path),
                        {"replacement": True},
                    )

            self.assertEqual(
                path.read_bytes(),
                original,
            )

    def test_temporary_file_is_removed_after_replace_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            path.write_text(
                '{"original": true}\\n',
                encoding="utf-8",
            )

            with patch(
                "qpsi_audit.os.replace",
                side_effect=OSError("Simulated replacement failure"),
            ):
                with self.assertRaises(OSError):
                    write_json_report(
                        str(path),
                        {"replacement": True},
                    )

            remaining_files = {
                entry.name
                for entry in Path(directory).iterdir()
            }

            self.assertEqual(
                remaining_files,
                {"report.json"},
            )

    def test_existing_file_permissions_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"

            path.write_text(
                '{"original": true}\\n',
                encoding="utf-8",
            )

            expected_mode = 0o640
            path.chmod(expected_mode)

            write_json_report(
                str(path),
                {"replacement": True},
            )

            actual_mode = stat.S_IMODE(
                path.stat().st_mode
            )

            self.assertEqual(
                actual_mode,
                expected_mode,
            )

    def test_new_destination_is_created(self):
        payload = {
            "project": "HOLO-RESOLUTION",
            "valid": True,
        }

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "new_report.json"

            self.assertFalse(path.exists())

            write_json_report(
                str(path),
                payload,
            )

            self.assertTrue(path.is_file())

            with path.open(
                "r",
                encoding="utf-8",
            ) as handle:
                recovered = json.load(handle)

            self.assertEqual(
                recovered,
                payload,
            )


'''

pattern = re.compile(
    r"# =+\n# JSON report serialization\n# =+\n\nclass JsonReportTests\(unittest\.TestCase\):.*?(?=\n# =+\n# V7\.4 NPZ import)",
    re.DOTALL,
)

matches = list(pattern.finditer(text))

if len(matches) != 1:
    raise SystemExit(
        f"Nombre de blocs JsonReportTests inattendu : {len(matches)}. "
        "Aucune modification effectuée."
    )

match = matches[0]
text = text[:match.start()] + new_class + text[match.end():]

TARGET.write_text(text, encoding="utf-8")
print("Patch appliqué avec succès à", TARGET)

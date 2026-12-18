# Copyright 2026 The verl contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Content and lifecycle checks for settled CPU environment archives."""

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[3] / "verl/experimental/nav_agent/archive.py"
SPEC = importlib.util.spec_from_file_location("nav_archive_test", SOURCE)
archive = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(archive)


class ArchiveTests(unittest.TestCase):
    def test_selective_retention_preserves_only_requested_details_and_external_targets(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            target = root / "session"
            target.mkdir()
            archive.begin_environment_archive(target, "session")
            (target / "events.jsonl").write_text("event")
            (target / "result.json").write_text("result")
            (target / "controller").mkdir()
            (target / "controller/evaluator.json").write_text("metrics")
            (target / "agent-events.jsonl").write_text("unselected detailed events")
            external = root / "external"
            external.mkdir()
            (external / "keep").write_text("do not delete through symlink")
            (target / "workspace").symlink_to(external, target_is_directory=True)
            (target / "tmp").mkdir()
            (target / "tmp/runtime").write_text("temporary")
            archive.finish_environment_archive(target, "session", "completed", "controller")
            assert (external / "keep").read_text() == "do not delete through symlink"
            assert not (target / "workspace").exists()
            assert not (target / "agent-events.jsonl").exists()
            assert not (target / "tmp").exists()
            manifest = json.loads((target / archive.MANIFEST).read_text())
            assert manifest["contents"] == ["controller", "summary"]
            assert {entry["path"] for entry in manifest["files"]} == {
                "controller",
                "controller/evaluator.json",
                "events.jsonl",
                "result.json",
            }

    def test_retention_policy_rejects_typos_and_conflicting_modes(self):
        for value in [None, "", "native,tokens", "full,summary", "token", "tokens,", [], [1]]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                archive.parse_contents(value)
        assert archive.parse_contents("tokens, events,tokens") == ("events", "summary", "tokens")

    def test_manifest_hashes_bytes_and_records_external_links_without_traversal(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            target = root / "training/episodes/step_000001/session"
            target.mkdir(parents=True)
            archive.begin_environment_archive(target, "session")
            (target / "events.jsonl").write_text('{"event":"created"}\n')
            (target / "result.json").write_text('{"status":"failed"}\n')
            workspace = target / "workspace"
            workspace.mkdir()
            (workspace / "observation.png").write_bytes(bytes(range(256)))
            (workspace / "notes.md").write_text("navigation notes")
            (target / "episode.json").write_text("GPU receipt excluded from CPU scope")
            (target / ".tokens.json.gz.partial.tmp").write_text("GPU write in progress")
            external = root / "external"
            external.mkdir()
            (external / "private").write_bytes(b"external data must not be hashed")
            (workspace / "shared").symlink_to(external, target_is_directory=True)
            (workspace / "missing").symlink_to(external / "nonexistent")
            result = archive.finish_environment_archive(target, "session", "failed")
            self.assertTrue(result["complete"])
            self.assertEqual(result["scope"], "environment")
            manifest = json.loads((target / archive.MANIFEST).read_text())
            entries = {item["path"]: item for item in manifest["files"]}
            self.assertEqual(
                entries["workspace/shared"], {"path": "workspace/shared", "kind": "symlink", "target": str(external)}
            )
            self.assertEqual(entries["workspace/missing"]["kind"], "symlink")
            self.assertFalse(any("private" in name for name in entries))
            self.assertEqual(
                entries["workspace/observation.png"]["sha256"], hashlib.sha256(bytes(range(256))).hexdigest()
            )
            self.assertEqual(entries["workspace/observation.png"]["size"], 256)
            self.assertFalse(any(name in entries for name in archive.CONTROL_FILES | archive.RL_FILES))
            self.assertNotIn(".tokens.json.gz.partial.tmp", entries)
            self.assertEqual(manifest["status"], "failed")
            self.assertFalse((target / archive.PENDING).exists())
            marker = json.loads((target / archive.COMPLETE).read_text())
            self.assertEqual(
                marker["manifest_sha256"], hashlib.sha256((target / archive.MANIFEST).read_bytes()).hexdigest()
            )

    def test_changed_file_never_gets_complete_marker(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary)
            archive.begin_environment_archive(target, "session")
            (target / "events.jsonl").write_text("event")
            (target / "result.json").write_text("result")
            original = archive.sha256_file

            def mutate(path):
                digest = original(path)
                path.write_text(path.read_text() + "changed")
                return digest

            with patch.object(archive, "sha256_file", side_effect=mutate):
                with self.assertRaisesRegex(RuntimeError, "changed during hashing"):
                    archive.finish_environment_archive(target, "session", "completed")
            self.assertTrue((target / archive.PENDING).exists())
            self.assertFalse((target / archive.COMPLETE).exists())

    def test_missing_terminal_record_cannot_claim_environment_complete(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary)
            archive.begin_environment_archive(target, "session")
            (target / "events.jsonl").write_text("event")
            with self.assertRaises(FileNotFoundError):
                archive.finish_environment_archive(target, "session", "completed")
            self.assertFalse((target / archive.COMPLETE).exists())

    def test_destination_validation_preserves_default_and_does_not_resolve_final_symlink(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            self.assertEqual(archive.session_directory(root, "s"), root / "s")
            target = root / "s"
            target.symlink_to(root / "elsewhere")
            self.assertEqual(archive.session_directory(root, "s", str(target)), target)
            for value in ["s", str(root / "other"), str(root / "parent/../s"), 2]:
                with self.assertRaises(ValueError):
                    archive.session_directory(root, "s", value)


if __name__ == "__main__":
    unittest.main()

"""Environment-checker tests use fixtures; no Jetson or model weights required."""
from pathlib import Path
import json
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import check_jetson_environment as check


class JetsonEnvironmentTests(unittest.TestCase):
    def test_copied_snapshots_match_source_git_blobs(self):
        config = json.loads((ROOT / "environment/jetson_profiles.json").read_text())
        for ref in config["profiles"].values():
            self.assertEqual(check.snapshot_blob(ROOT / ref["requirements_file"]), ref["source_blob"])
            if ref["environment_file"]:
                self.assertEqual(check.snapshot_blob(ROOT / ref["environment_file"]),
                                 ref["environment_source_blob"])

    def test_both_recorded_snapshots_are_parsed(self):
        for name in ("nano", "nx"):
            pins, vcs = check.requirements(ROOT / f"requirements-jetson-{name}.txt")
            self.assertEqual(pins["torch"], "2.8.0")
            self.assertEqual(pins["torchvision"], "0.23.0")
            self.assertEqual(pins["numpy"], "1.26.4")
            self.assertEqual(vcs["torchreid"]["commit"], "f8cd150fdf77e8d9e1ed143b7f308c2c609ded50")

    def test_only_torch_wheel_local_suffixes_are_accepted(self):
        self.assertTrue(check.package_matches("torch", "2.8.0+nv25.08", "2.8.0"))
        self.assertFalse(check.package_matches("torch", "2.7.0", "2.8.0"))
        self.assertFalse(check.package_matches("numpy", "1.26.4+local", "1.26.4"))

    def test_missing_packages_and_wrong_vcs_commit_are_reported(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "requirements.txt"
            path.write_text("numpy==1.26.4\ntorchreid @ git+https://example.invalid/repo.git@" + "a"*40)
            dist = type("Distribution", (), {"version": "1.4.0", "read_text": lambda *args: '{}'})()
            with patch.object(check.metadata, "version", side_effect=check.metadata.PackageNotFoundError), \
                 patch.object(check.metadata, "distribution", return_value=dist):
                result = check.compare_packages(path)
            self.assertEqual(result["status"], "mismatch")
            self.assertEqual({d["package"] for d in result["differences"]}, {"numpy", "torchreid"})

    def test_generic_orin_does_not_prove_nano_or_nx(self):
        self.assertIsNone(check.device_kind("Orin"))
        self.assertIsNone(check.device_kind("NVIDIA Jetson Nano Developer Kit"))
        self.assertEqual(check.device_kind("NVIDIA Jetson Orin Nano Developer Kit"), "orin-nano")
        self.assertEqual(check.device_kind("NVIDIA Jetson Orin NX"), "orin-nx")

    def test_runtime_process_failure_is_not_a_pass(self):
        with patch.object(check, "run_command", return_value=dict(returncode=-11, stdout="", stderr="probe failed")):
            self.assertEqual(check.runtime_probe()["status"], "failed")

    def fake_report(self, *, metadata_only=False, pip_ok=True):
        def command(args):
            if args[0] == "dpkg-query":
                output = {"nvidia-jetpack": "6.2.1+b38", "nvidia-l4t-core": "36.4.4-20250616085344"}[args[-1]]
                return dict(returncode=0, stdout=output, stderr="")
            if args[0] != sys.executable:
                return dict(returncode=0, stdout="fixture", stderr="")
            return dict(returncode=0 if pip_ok else 1, stderr="",
                        stdout="ok" if pip_ok else "torchreid 1.4.0 requires tb-nightly, which is not installed.")
        with patch.object(check.platform, "python_version", return_value="3.10.12"), \
             patch.object(check, "hardware", return_value=dict(status="match")), \
             patch.object(check, "compare_packages", return_value=dict(status="match", current={})), \
             patch.object(check, "runtime_probe", return_value=dict(status="passed", torch_cuda="12.6")), \
             patch.object(check, "run_command", side_effect=command), \
             patch("mtmc_fall.environment.verify_environment", return_value={}):
            return check.report("orin-nx", metadata_only)

    def test_metadata_only_cannot_validate_gpu(self):
        result = self.fake_report(metadata_only=True)
        self.assertEqual(result["status"], "needs_review")
        self.assertEqual(result["runtime"]["status"], "not_run")
        self.assertFalse(result["integrated_e2e_validated"])

    def test_known_dependency_warning_is_not_silenced(self):
        result = self.fake_report(pip_ok=False)
        self.assertEqual(result["status"], "needs_review")
        self.assertEqual(result["pip_check"]["status"], "failed")

    def test_snapshot_pass_never_marks_e2e_validated(self):
        result = self.fake_report()
        self.assertEqual(result["status"], "checks_passed")
        self.assertFalse(result["integrated_e2e_validated"])


if __name__ == "__main__":
    unittest.main()

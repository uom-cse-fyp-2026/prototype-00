"""VM-side control-plane tests; fake tmux and signals, no compiler downloads."""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import jobs
import model_assets
import qwen_prompt_inputs


class JobControlTests(unittest.TestCase):
    def test_qwen_benchmark_forwards_inspector_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = root / "benchmark"
            arguments = ["model_assets.py", "benchmark", "--binary", str(root / "native"),
                         "--results", str(results), "--inspector", "hierarchical_selective", "--profile-inspector"]
            projection = {"weight_shape": [2, 2], "tensor": "k_proj", "activations": "synthetic"}

            def run_benchmark(*_args, **_kwargs):
                results.mkdir()

            with mock.patch.object(sys, "argv", arguments), \
                    mock.patch.object(model_assets, "CACHE", root / "hub"), \
                    mock.patch.object(model_assets, "enter_model_environment"), \
                    mock.patch.object(model_assets, "checkpoint", return_value=root), \
                    mock.patch.object(model_assets, "export_projection", return_value=projection), \
                    mock.patch.object(model_assets.subprocess, "run", side_effect=run_benchmark) as native, \
                    contextlib.redirect_stdout(io.StringIO()):
                model_assets.main()
            positional, _ = native.call_args
            command = positional[0]
            self.assertEqual(command[1], "projection-bench")
            self.assertEqual(command[command.index("--inspector") + 1], "hierarchical_selective")
            self.assertIn("--profile-inspector", command)

    def test_qwen_shared_comparison_captures_and_launches_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = root / "comparison"
            arguments = ["model_assets.py", "benchmark", "--binary", str(root / "native"),
                         "--results", str(results), "--compare-inspectors", "--prompts"]
            files = {split: root / f"{split}.f32" for split in ("calibration", "evaluation")}
            capture = {"splits": {split: {"window_count": 8} for split in files}}
            projection = {"weight_shape": [2, 2], "tensor": "k_proj"}

            def run_benchmark(*_args, **_kwargs):
                results.mkdir()

            with mock.patch.object(sys, "argv", arguments), \
                    mock.patch.object(model_assets, "CACHE", root / "hub"), \
                    mock.patch.object(model_assets, "enter_model_environment"), \
                    mock.patch.object(model_assets, "checkpoint", return_value=root), \
                    mock.patch.object(model_assets, "export_projection", return_value=projection) as export, \
                    mock.patch.object(qwen_prompt_inputs, "capture_inputs", return_value=(files, capture)) as hook, \
                    mock.patch.object(model_assets.subprocess, "run", side_effect=run_benchmark) as native, \
                    contextlib.redirect_stdout(io.StringIO()):
                model_assets.main()
            export.assert_called_once()
            hook.assert_called_once()
            native.assert_called_once()
            positional, _ = native.call_args
            command = positional[0]
            self.assertIn("--compare-inspectors", command)
            self.assertNotIn("--inspector", command)
            self.assertEqual(command[command.index("--calibration-inputs") + 1], str(files["calibration"]))
            self.assertEqual(command[command.index("--evaluation-inputs") + 1], str(files["evaluation"]))

    def test_rejects_path_traversal(self):
        for job in ("../other", "/tmp/other", "not-a-job"):
            with self.assertRaises(ValueError):
                jobs.read_state(job)

    def test_guard_blocks_other_command_but_allows_worker(self):
        state = {"id": "owned-job", "task": "setup"}
        with mock.patch.object(jobs, "read_state", return_value=(None, state)), \
                mock.patch.object(jobs, "is_running", return_value=True), \
                mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError):
                jobs.guard()
            os.environ["NM_JOB_ID"] = "owned-job"
            jobs.guard()

    def test_reused_worker_pid_is_not_signalled(self):
        state = {"status": "running", "worker_pid": 123, "worker_start_ticks": "old", "session": "owned"}
        with mock.patch.object(jobs, "read_state", return_value=(None, state)), \
                mock.patch.object(jobs, "process_identity", return_value="new"), \
                mock.patch.object(jobs, "session_exists", return_value=False), \
                mock.patch.object(jobs.os, "kill") as kill, \
                contextlib.redirect_stdout(io.StringIO()):
            jobs.stop()
            kill.assert_not_called()

    def test_orphaned_child_keeps_job_active(self):
        state = {"status": "running", "worker_pid": 123, "worker_start_ticks": "worker",
                 "child_pid": 124, "child_start_ticks": "child", "session": "owned"}
        with mock.patch.object(jobs, "process_identity", side_effect=lambda pid: "child" if pid == 124 else None):
            self.assertTrue(jobs.is_running(state))

    def test_new_job_preserves_arguments_without_shell_interpolation(self):
        with tempfile.TemporaryDirectory(prefix="nm job ") as tmp:
            root = Path(tmp)
            control = root / ".nm"
            directory = root / "results/jobs"
            with mock.patch.object(jobs, "ROOT", root), mock.patch.object(jobs, "CONTROL", control), \
                    mock.patch.object(jobs, "JOBS", directory), mock.patch.object(jobs, "LATEST", control / "latest-job.json"), \
                    mock.patch.object(jobs.shutil, "which", return_value="/usr/bin/tmux"), \
                    mock.patch.object(jobs, "tmux") as tmux, \
                    mock.patch.dict(os.environ, {"JOBS": "16", "LINK_JOBS": "2", "NM_MODEL_DOWNLOAD_WORKERS": "5"}), \
                    contextlib.redirect_stdout(io.StringIO()):
                args = ["--results", "two words; $(touch sentinel)"]
                jobs.start("qwen-bench", args, True)
                _, state = jobs.read_state()
                self.assertEqual(state["arguments"], args)
                self.assertEqual(state["status"], "starting")
                self.assertEqual(state["build_environment"], {
                    "JOBS": "16", "LINK_JOBS": "2", "NM_MODEL_DOWNLOAD_WORKERS": "5",
                })
                self.assertFalse((root / "sentinel").exists())
                # Bootstrap Python may have an older unittest.mock: unpack
                # (positional_args, keyword_args) instead of accessing .args.
                commands = [positional[0] for positional, _keywords in tmux.call_args_list]
                self.assertEqual(commands, ["new-session", "set-option", "respawn-pane"])
                first_positional, _keywords = tmux.call_args_list[0]
                self.assertEqual(first_positional[-1], "exec /bin/sleep 86400")

    def test_replacement_is_launched_before_old_session_is_killed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = {"id": "previous", "status": "succeeded", "session": "old-session"}
            with mock.patch.object(jobs, "ROOT", root), mock.patch.object(jobs, "CONTROL", root / ".nm"), \
                    mock.patch.object(jobs, "JOBS", root / "jobs"), mock.patch.object(jobs, "LATEST", root / ".nm/latest-job.json"), \
                    mock.patch.object(jobs.shutil, "which", return_value="/usr/bin/tmux"), \
                    mock.patch.object(jobs, "guard"), mock.patch.object(jobs, "read_state", return_value=(None, old)), \
                    mock.patch.object(jobs, "session_exists", return_value=True), \
                    mock.patch.object(jobs, "is_running", return_value=False), \
                    mock.patch.object(jobs, "tmux") as tmux, contextlib.redirect_stdout(io.StringIO()):
                jobs.start("all", [], True)
                commands = [positional[0] for positional, _keywords in tmux.call_args_list]
                self.assertEqual(commands, ["new-session", "set-option", "respawn-pane", "kill-session"])
                last_positional, _keywords = tmux.call_args
                self.assertEqual(last_positional[-1], "=old-session")

    def test_dead_startup_pane_does_not_block_retry(self):
        with mock.patch.object(jobs, "session_exists", return_value=True), \
                mock.patch.object(jobs, "tmux", return_value=SimpleNamespace(returncode=0, stdout="1\n")):
            self.assertFalse(jobs.is_running({"status": "starting", "session": "owned"}))

    def test_launch_error_is_saved_and_old_session_is_not_killed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            error = jobs.subprocess.CalledProcessError(1, ["tmux"], stderr="server exited unexpectedly")
            with mock.patch.object(jobs, "ROOT", root), mock.patch.object(jobs, "CONTROL", root / ".nm"), \
                    mock.patch.object(jobs, "JOBS", root / "jobs"), mock.patch.object(jobs, "LATEST", root / ".nm/latest-job.json"), \
                    mock.patch.object(jobs.shutil, "which", return_value="/usr/bin/tmux"), \
                    mock.patch.object(jobs, "session_exists", return_value=False), \
                    mock.patch.object(jobs, "tmux", side_effect=error) as tmux:
                with self.assertRaisesRegex(RuntimeError, "server exited unexpectedly"):
                    jobs.start("all", [], True)
                directory, state = jobs.read_state()
                self.assertEqual(state["status"], "failed_to_start")
                self.assertEqual(state["exit_code"], 1)
                self.assertIn("server exited unexpectedly", (directory / "console.log").read_text())
                self.assertEqual([positional[0] for positional, _keywords in tmux.call_args_list], ["new-session"])

    def test_duplicate_start_does_not_launch_tmux(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch.object(jobs, "CONTROL", root / ".nm"), mock.patch.object(jobs, "JOBS", root / "jobs"), \
                    mock.patch.object(jobs.shutil, "which", return_value="/usr/bin/tmux"), \
                    mock.patch.object(jobs, "guard", side_effect=RuntimeError("busy")), \
                    mock.patch.object(jobs, "tmux") as tmux:
                with self.assertRaises(RuntimeError):
                    jobs.start("all", [], True)
                tmux.assert_not_called()


if __name__ == "__main__":
    unittest.main()

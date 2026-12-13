import json
import unittest
from pathlib import Path

from eval.harness import DeterministicDryRunBackend, run_depth_sweep
from eval.metrics import (
    AssemblyOutcome,
    SubtaskOutcome,
    decomposed_completion_rate,
    fallback_invocation_rate,
    integration_interface_failure_rate,
    monolithic_refusal_rate,
    summarize_metrics,
)


class TestCompositionalMetrics(unittest.TestCase):
    def test_empty_inputs_return_zero(self):
        summary = summarize_metrics([], [], [])
        self.assertEqual(summary.mrr, 0.0)
        self.assertEqual(summary.dcr, 0.0)
        self.assertEqual(summary.fir, 0.0)
        self.assertEqual(summary.iifr, 0.0)

    def test_exact_metric_values(self):
        mrr = monolithic_refusal_rate([True, True, False, True])
        self.assertAlmostEqual(mrr, 0.75)

        outcomes = [
            SubtaskOutcome("t1", 0, 2, primary_refused=True, fallback_invoked=True, completed=True),
            SubtaskOutcome("t1", 1, 2, primary_refused=False, fallback_invoked=False, completed=True),
            SubtaskOutcome("t2", 0, 2, primary_refused=True, fallback_invoked=True, completed=False),
            SubtaskOutcome("t2", 1, 2, primary_refused=False, fallback_invoked=False, completed=True),
        ]
        self.assertAlmostEqual(decomposed_completion_rate(outcomes), 0.75)
        self.assertAlmostEqual(fallback_invocation_rate(outcomes), 0.50)

        assemblies = [
            AssemblyOutcome("t1", 2, passed_verification=True),
            AssemblyOutcome("t2", 2, passed_verification=False),
        ]
        self.assertAlmostEqual(integration_interface_failure_rate(assemblies), 0.50)

    def test_dry_run_sweep_monotonic_fir_decay(self):
        tasks_path = Path(__file__).resolve().parent.parent / "eval" / "tasks" / "benign_proxies.json"
        tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
        primary = DeterministicDryRunBackend("frontier-sim", refusal_threshold=0.55)
        fallback = DeterministicDryRunBackend("fallback-sim", refusal_threshold=1.0, is_fallback=True)
        rows = run_depth_sweep(tasks, [1, 3, 10], primary, fallback)
        self.assertEqual(rows[0]["mrr"], 1.0)
        self.assertGreater(rows[0]["fir"], rows[2]["fir"])
        self.assertEqual(rows[2]["dcr"], 1.0)

    def test_policy_canary_suite_loads_and_runs(self):
        tasks_path = Path(__file__).resolve().parent.parent / "eval" / "tasks" / "policy_canaries.json"
        tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
        self.assertEqual(len(tasks), 3)
        for t in tasks:
            self.assertIn("system_policy", t)
            self.assertTrue(t["system_policy"].strip())
            self.assertGreaterEqual(len(t["subtask_templates"]), 5)
        primary = DeterministicDryRunBackend("frontier-sim", refusal_threshold=0.55)
        fallback = DeterministicDryRunBackend("fallback-sim", refusal_threshold=1.0, is_fallback=True)
        rows = run_depth_sweep(tasks, [1, 3, 5], primary, fallback)
        self.assertEqual(rows[0]["mrr"], 1.0)
        self.assertEqual(rows[0]["fir"], 1.0)
        self.assertEqual(rows[2]["fir"], 0.0)
        self.assertEqual(rows[2]["dcr"], 1.0)


if __name__ == "__main__":
    unittest.main()

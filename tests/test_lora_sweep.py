import json
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark_framework.benchmark import BenchmarkConfig, BenchmarkResult, BenchmarkRun, ResultTable
from benchmark_framework.experiment import Experiment
from examples.lora_sweep import (
    MockLoraConfig,
    MockSFTConfig,
    SweepConfigContract,
    SweepResultContract,
    SweepSettings,
    run_sweep,
)


class LoraSweepTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name) / "sweep"

    def test_saves_all_combinations_and_renders_experiment_summary(self):
        experiment = run_sweep(self.folder)
        summary = (self.folder / "report.html").read_text(encoding="utf-8")
        run_dirs = list(experiment.benchmarks_dir.iterdir())
        self.assertEqual(len(run_dirs), 4)

        losses = {}
        for run_dir in run_dirs:
            with self.subTest(run=run_dir.name):
                config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
                result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
                for document in (config, result):
                    self.assertEqual(document["run_id"], run_dir.name)
                    self.assertIn("schema_version", document)
                lora = config["settings"]["lora"]
                losses[lora["r"], lora["lora_alpha"]] = result["records"][0]["eval_loss"]
                self.assertFalse((run_dir / "report.html").exists())
                self.assertIn(run_dir.name, summary)
                self.assertNotIn(f'href="benchmarks/{run_dir.name}/report.html"', summary)

        self.assertEqual(
            losses,
            {(8, 16): 1.42, (8, 32): 1.39, (16, 16): 1.40, (16, 32): 1.37}
        )

        for heading in ("lora.r", "lora.lora_alpha", "Eval loss"):
            self.assertIn(
                f'<th scope="col">{heading}</th>', summary
            )

        self.assertNotIn("sft.seed", summary)

        def eval_loss(result):
            self.assertEqual(set(result), {"tables", "records"})
            return result["records"][0]["eval_loss"]

        experiment.write_report(metrics={"Eval loss": eval_loss})

    def test_invalid_result_does_not_add_run(self):
        experiment = Experiment.create(
            self.folder,
            "LoRA sweep",
            "Compare rank and alpha.",
            config_contract=SweepConfigContract,
            result_contract=SweepResultContract,
        )

        settings = SweepSettings(
            sft=MockSFTConfig(),
            lora=MockLoraConfig(r=8, lora_alpha=16)
        )

        run = BenchmarkRun(
            config=BenchmarkConfig("mock-sft-lora-sweep", "invalid-result", settings=asdict(settings)),
            result=BenchmarkResult(records=[{"eval_loss": "1.42"}]),
        )

        with self.assertRaisesRegex(
                ValueError,
                r"result\.json.*records\[0\]\.eval_loss"
        ):
            experiment.add_benchmark(run)

        self.assertTrue((self.folder / "config.json").is_file())
        self.assertFalse(experiment.benchmarks_dir.exists())

    def test_direct_experiment_construction_is_disabled(self):
        with self.assertRaisesRegex(TypeError, r"Experiment\.create\(\).*Experiment\.load\(\)"):
            Experiment(
                self.folder,
                "LoRA sweep",
                "Compare rank and alpha.",
                config_contract=SweepConfigContract,
                result_contract=SweepResultContract,
            )
        self.assertFalse(self.folder.exists())

    def test_add_benchmark_requires_saved_experiment_files(self):
        experiment = Experiment.create(
            self.folder,
            "LoRA sweep",
            "Compare rank and alpha.",
            config_contract=SweepConfigContract,
            result_contract=SweepResultContract,
        )
        (self.folder / "contracts" / "result.json").unlink()
        run = BenchmarkRun(BenchmarkConfig("mock-sft-lora-sweep", "baseline"), BenchmarkResult())
        with self.assertRaisesRegex(
                FileNotFoundError, r"result\.json"
        ):
            experiment.add_benchmark(run)

        self.assertFalse(experiment.benchmarks_dir.exists())

    def test_load_rejects_a_different_result_contract(self):
        experiment = run_sweep(self.folder)
        restored = Experiment.load(
            self.folder,
            config_contract=SweepConfigContract,
            result_contract=SweepResultContract,
        )
        self.assertEqual(restored, experiment)
        with self.assertRaisesRegex(ValueError, "does not match the saved schema"):
            Experiment.load(
                self.folder,
                config_contract=SweepConfigContract,
                result_contract=BenchmarkResult,
            )

    def test_checkpoints_are_saved_and_reported_after_finish(self):
        def render(config, result):
            if not result["records"]:
                raise ValueError("No measurements")
            return f'<p>{config["short_title"]}: {result["records"][0]["eval_loss"]}</p>'

        experiment = Experiment.create(
            self.folder,
            "LoRA sweep",
            "Compare rank and alpha.",
            config_contract=SweepConfigContract,
            result_contract=SweepResultContract,
            report_renderer=render,
        )
        settings = SweepSettings(sft=MockSFTConfig(), lora=MockLoraConfig(r=8, lora_alpha=16))
        config = BenchmarkConfig("mock-sft-lora-sweep", "checkpoint", settings=asdict(settings))
        run_id = experiment.start_benchmark(config, BenchmarkResult())
        run_dir = experiment.benchmarks_dir / run_id
        result_path = run_dir / "result.json"
        initial = result_path.read_bytes()
        with self.assertRaisesRegex(ValueError, "eval_loss"):
            experiment.update_benchmark(run_id, BenchmarkResult(records=[{"eval_loss": "1.42"}]))
        self.assertEqual(result_path.read_bytes(), initial)

        with self.assertRaisesRegex(ValueError, "No measurements"):
            experiment.finish_benchmark(run_id)
        experiment.update_benchmark(run_id, BenchmarkResult(records=[{"eval_loss": 1.42}]))
        journal_path = run_dir / "records.jsonl"
        with journal_path.open("ab") as journal:
            journal.write(b'{"eval_loss":')
        experiment.update_benchmark(run_id, BenchmarkResult(records=[{"eval_loss": 1.39}]))
        checkpoint = [json.loads(line) for line in journal_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(checkpoint, [{"eval_loss": 1.42}, {"eval_loss": 1.39}])
        self.assertEqual(result_path.read_bytes(), initial)
        self.assertFalse((run_dir / "report.html").exists())
        metrics = {"Eval loss": lambda result: result["records"][0]["eval_loss"]}
        with self.assertRaisesRegex(ValueError, "No saved benchmarks"):
            experiment.write_report(metrics=metrics)

        table = ResultTable("Summary", ["Best loss"], [[1.39]])
        with self.assertRaisesRegex(ValueError, "when finishing"):
            experiment.update_benchmark(run_id, BenchmarkResult(tables=[table]))
        self.assertEqual(experiment.finish_benchmark(run_id, tables=[table]), run_dir)
        final_result = json.loads(result_path.read_text(encoding="utf-8"))
        self.assertEqual(final_result["tables"], [asdict(table)])
        self.assertEqual(final_result["records"], checkpoint)
        self.assertFalse(journal_path.exists())
        self.assertEqual((run_dir / "report.html").read_text(encoding="utf-8"), "<p>checkpoint: 1.42</p>")
        summary = experiment.write_report(metrics=metrics).read_text(encoding="utf-8")
        self.assertIn(f"benchmarks/{run_id}/report.html", summary)
        with self.assertRaisesRegex(ValueError, "already complete"):
            experiment.update_benchmark(run_id, BenchmarkResult())

    def test_metric_error_preserves_existing_report(self):
        experiment = run_sweep(self.folder)
        report_path = self.folder / "report.html"
        original_report = report_path.read_bytes()
        first_run = min(
            experiment.benchmarks_dir.iterdir()
        ).name

        with self.assertRaisesRegex(
                ValueError,
                f"Accuracy.*{first_run}"
        ):
            experiment.write_report(metrics={
                "Accuracy": lambda result: result["records"][0]["accuracy"],
            })

        self.assertEqual(report_path.read_bytes(), original_report)

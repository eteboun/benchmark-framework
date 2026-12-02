"""Run a simulated LoRA rank and alpha sweep without training dependencies."""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass, field
from itertools import product
from pathlib import Path

from benchmark_framework.benchmark import BenchmarkConfig, BenchmarkResult, BenchmarkRun, ResultTable
from benchmark_framework.experiment import Experiment


@dataclass(frozen=True)
class MockSFTConfig:
    learning_rate: float = 2e-4
    max_steps: int = 100
    seed: int = 42


@dataclass(frozen=True)
class MockLoraConfig:
    r: int
    lora_alpha: int
    use_rslora: bool = False


@dataclass
class SweepSettings:
    sft: MockSFTConfig
    lora: MockLoraConfig


@dataclass(frozen=True)
class SweepConfigContract(BenchmarkConfig):
    settings: SweepSettings = field(kw_only=True)


@dataclass(frozen=True)
class SweepMeasurement:
    eval_loss: float


@dataclass
class SweepResultContract:
    tables: list[ResultTable]
    records: list[SweepMeasurement]


# Fixed fixture values exercise the pipeline without simulating model quality.
MOCK_EVAL_LOSSES = {
    (8, 16): 1.42,
    (8, 32): 1.39,
    (16, 16): 1.40,
    (16, 32): 1.37,
}


def run_sweep(output_dir: Path) -> Experiment:
    experiment = Experiment.create(
        output_dir,
        "LoRA Rank ve Alpha Parametre Taraması",
        "Rank 8 ve 16 ile alpha 16 ve 32 değerlerinin tüm kombinasyonları "
        "aynı SFT ayarlarıyla kaydedilir. Eval loss değerleri sabit test "
        "verisidir. Eğitim veya değerlendirme çalıştırılmaz.",
        config_contract=SweepConfigContract,
        result_contract=SweepResultContract,
    )
    sft = MockSFTConfig()

    for rank, alpha in product((8, 16), (16, 32)):
        lora = MockLoraConfig(r=rank, lora_alpha=alpha)
        config = BenchmarkConfig(
            benchmark="mock-sft-lora-sweep",
            short_title=f"r{rank}-alpha{alpha}",
            note="Simulated result from fixed test data.",
            settings=asdict(SweepSettings(sft=sft, lora=lora)),
            environment={"simulated": True},
        )
        measurement = SweepMeasurement(
            eval_loss=MOCK_EVAL_LOSSES[rank, alpha]
        )
        result = BenchmarkResult(
            tables=[ResultTable("Simulated evaluation", ["Eval loss"], [[measurement.eval_loss]])],
            records=[asdict(measurement)],
        )
        experiment.add_benchmark(
            BenchmarkRun(config=config, result=result)
        )

    experiment.write_report(
        metrics={
            "Eval loss": lambda result: result["records"][0]["eval_loss"]
        }
    )
    return experiment


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="Directory for a new experiment")
    args = parser.parse_args()
    experiment = run_sweep(args.output_dir)
    print(experiment.folder_path)


if __name__ == "__main__":
    main()

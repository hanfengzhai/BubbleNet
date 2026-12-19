from __future__ import annotations

import argparse
import json
from pathlib import Path

from bubblenet.config import BubbleNetConfig
from bubblenet.data import BubbleFieldDataset
from bubblenet.trainer import BubbleNetTrainer


class BubbleNetRunner:
    """Command-line workflow runner for BubbleNet."""

    @staticmethod
    def build_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(description="Train and evaluate BubbleNet in PyTorch 2.")
        parser.add_argument("--data", type=Path, default=Path("Data/singlebubbledata_TDN.mat"))
        parser.add_argument("--mode", choices=["dnn", "semi_pinn", "pinn_v2"], default="semi_pinn")
        parser.add_argument("--samples", type=int, default=2000)
        parser.add_argument("--adam-steps", type=int, default=500)
        parser.add_argument("--lbfgs-steps", type=int, default=50)
        parser.add_argument("--seed", type=int, default=1234)
        parser.add_argument("--device", default="auto")
        parser.add_argument("--output-json", type=Path, default=None)
        return parser

    def execute(self, args: argparse.Namespace) -> dict[str, float]:
        dataset = BubbleFieldDataset.from_mat(args.data)
        train_set = dataset.sample_subset(min(args.samples, dataset.coords.shape[0]), seed=args.seed)
        lb, ub = dataset.bounds()
        config = BubbleNetConfig(
            mode=args.mode,
            adam_steps=args.adam_steps,
            lbfgs_steps=args.lbfgs_steps,
            seed=args.seed,
            device=args.device,
        )
        trainer = BubbleNetTrainer(config, lb, ub)
        summary = trainer.fit(train_set)
        metrics = trainer.evaluate(train_set)
        metrics["initial_loss"] = summary.initial_loss
        metrics["final_loss"] = summary.final_loss
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        return metrics


if __name__ == "__main__":
    runner = BubbleNetRunner()
    parsed = runner.build_parser().parse_args()
    result = runner.execute(parsed)
    print(json.dumps(result, indent=2))

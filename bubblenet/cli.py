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
        parser.add_argument("--data", type=Path, default=Path("Data/singlebubble_noNorm.mat"))
        parser.add_argument("--mode", choices=["dnn", "semi_pinn", "pinn_v2"], default="semi_pinn")
        parser.add_argument("--samples", type=int, default=2000)
        parser.add_argument("--eval-samples", type=int, default=500)
        parser.add_argument("--split-mode", choices=["random", "time"], default="random")
        parser.add_argument("--normalization", choices=["none", "shared_velocity", "independent_tdn"], default="none")
        parser.add_argument("--normalize-per-step", action="store_true", help="Alias for --normalization shared_velocity")
        parser.add_argument("--to-si", action="store_true", help="Convert spatial/time coordinates to meters and seconds")
        parser.add_argument("--restore-physical", action="store_true", help="Invert saved TDN scales back to physical units")
        parser.add_argument("--adam-steps", type=int, default=500)
        parser.add_argument("--lbfgs-steps", type=int, default=50)
        parser.add_argument("--pde-weight", type=float, default=1.0)
        parser.add_argument("--poisson-weight", type=float, default=0.0)
        parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
        parser.add_argument("--seed", type=int, default=1234)
        parser.add_argument("--device", default="auto")
        parser.add_argument("--output-json", type=Path, default=None)
        return parser

    def execute(self, args: argparse.Namespace) -> dict[str, float]:
        normalization = args.normalization
        if args.normalize_per_step and normalization == "none":
            normalization = "shared_velocity"
        dataset = BubbleFieldDataset.from_mat(
            args.data,
            normalization=normalization,
            to_si=args.to_si,
            restore_physical=args.restore_physical,
        )
        if args.split_mode == "time":
            train_set, eval_set = dataset.split_by_time(
                eval_fraction=0.2,
                max_train=args.samples,
                max_eval=args.eval_samples,
                seed=args.seed,
            )
        else:
            total = dataset.coords.shape[0]
            n_train = min(args.samples, max(1, total - 1))
            n_eval = min(args.eval_samples, max(1, total - n_train))
            train_set, eval_set = dataset.split_train_eval(n_train, n_eval, seed=args.seed)

        lb, ub = dataset.bounds()
        config = BubbleNetConfig(
            mode=args.mode,
            adam_steps=args.adam_steps,
            lbfgs_steps=args.lbfgs_steps,
            pde_weight=args.pde_weight,
            poisson_weight=args.poisson_weight,
            dtype=args.dtype,
            seed=args.seed,
            device=args.device,
        )
        trainer = BubbleNetTrainer(config, lb, ub)
        summary = trainer.fit(train_set)
        metrics = trainer.evaluate(eval_set)
        metrics["initial_loss"] = summary.initial_loss
        metrics["final_loss"] = summary.final_loss
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        return metrics


if __name__ == "__main__":
    runner = BubbleNetRunner()
    parsed = runner.build_parser().parse_args()
    print(json.dumps(runner.execute(parsed), indent=2))

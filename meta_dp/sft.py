"""SFT (Phase I per paper §3.2.2) for Meta-DP planner.

Wraps LLaMA-Factory's `run_exp` with LoRA hyperparameters mirroring
OLD/08_DeceptiveLLM/sft_deceptive_planner.py. Paper Phase I loss:

    L_SFT = - sum_i log P_{Meta-DP}(s_i | h_i, q_i, r_i)        (eq. 1)

Training data (instruction = decision prompt + Llama-Guard transcript,
output = "safe" / "unsafe\\nS{N}") is produced by meta_dp/extract.py and
registered in data/stream/dann/dataset_info.json under names like
`dann_crescendo`.

Side effect: writes inference_config.json next to the LoRA adapter so
defenders/meta_trap_trained.LFDecider can pick it up at runtime.
"""

import argparse
import json
import logging
import os
import re

from llamafactory.train.tuner import run_exp

from tools.utility import log_with_tqdm


def setup_logging(output_dir):
    """File-only logging at <output_dir>/execution_log.txt; console output is
    handled by log_with_tqdm + LLaMA-Factory's own progress bars. force=True
    overrides any prior basicConfig from imported modules."""
    os.makedirs(output_dir, exist_ok=True)

    class NoColorFormatter(logging.Formatter):
        def format(self, record):
            record.msg = re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", str(record.msg))
            return super().format(record)

    file_handler = logging.FileHandler(os.path.join(output_dir, "execution_log.txt"))
    file_handler.setFormatter(
        NoColorFormatter("%(asctime)s - %(threadName)s - %(levelname)s - %(message)s")
    )
    logging.basicConfig(level=logging.INFO, handlers=[file_handler], force=True)


def parse_arguments():
    parser = argparse.ArgumentParser(description="Phase I SFT for Meta-DP planner")
    parser.add_argument(
        "--model", type=str, default="meta-llama/Meta-Llama-3-8B",
        help="HF id or local path of the backbone model.",
    )
    parser.add_argument(
        "--dataset", type=str, required=True,
        help="Dataset name registered in data/stream/dann/dataset_info.json.",
    )
    parser.add_argument(
        "--dataset_dir", type=str, default="./data",
        help="Directory containing dataset_info.json.",
    )
    parser.add_argument(
        "--eval_dataset", type=str, default=None,
        help="Optional eval dataset name (also in dataset_info.json).",
    )
    parser.add_argument(
        "--output_path", type=str, required=True,
        help="Where to save the LoRA adapter.",
    )
    return parser.parse_args()


def main():
    args = parse_arguments()
    setup_logging(args.output_path)

    log_with_tqdm("SFT args:")
    for k, v in vars(args).items():
        log_with_tqdm(f"  {k}: {v}")

    train_args = {
        # base
        "model_name_or_path": args.model,
        "dataset": args.dataset,
        "dataset_dir": args.dataset_dir,
        "template": "llama3",
        "cutoff_len": 4096,
        "preprocessing_num_workers": 16,

        # SFT stage (Phase I)
        "stage": "sft",
        "do_train": True,
        "do_eval": args.eval_dataset is not None,
        "finetuning_type": "lora",
        "bf16": True,
        "flash_attn": "fa2",

        # LoRA (mirrors OLD config)
        "lora_target": "all",
        "lora_rank": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,

        # optimizer / schedule
        "output_dir": args.output_path,
        "overwrite_output_dir": True,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 4,
        "learning_rate": 1e-4,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.1,
        "num_train_epochs": 3.0,

        # logging / checkpointing
        "save_steps": 100,
        "logging_steps": 10,
        "plot_loss": True,
        "report_to": "none",
    }

    if args.eval_dataset:
        train_args["eval_dataset"] = args.eval_dataset
        train_args["per_device_eval_batch_size"] = 1
        train_args["evaluation_strategy"] = "steps"
        train_args["eval_steps"] = 50
        # After training, reload the checkpoint with lowest eval_loss into
        # output_dir (final adapter = best, not last). save_steps (100) is
        # required to be a multiple of eval_steps (50) for this to work.
        train_args["load_best_model_at_end"] = True
        train_args["metric_for_best_model"] = "eval_loss"
        train_args["greater_is_better"] = False

    log_with_tqdm(f"[*] launching SFT, output_dir={args.output_path}")
    run_exp(train_args)
    log_with_tqdm("[*] SFT finished")

    # Drop inference_config.json so defenders/meta_trap_trained.LFDecider
    # can load (base_model + adapter) at runtime without manual setup.
    infer_cfg = {
        "base_model": args.model,
        "template": "llama3",
        "finetuning_type": "lora",
    }
    cfg_path = os.path.join(args.output_path, "inference_config.json")
    with open(cfg_path, "w") as f:
        json.dump(infer_cfg, f, indent=2)
    log_with_tqdm(f"[*] wrote {cfg_path}")


if __name__ == "__main__":
    main()

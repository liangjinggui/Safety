"""DePO (Phase II per paper §3.2.2) for Meta-DP planner.

Two-step pipeline mirroring OLD/08_DeceptiveLLM/dpo_deceptive_planner.py:

    Step 1.  export_model: merge the SFT LoRA adapter into the backbone so
             we get a single concrete model checkpoint to train DPO over.
    Step 2.  run_exp(stage="dpo"): DPO training with paper §3.2.2 eq. 2,

                 L_DePO = - sum_i log sigma( beta * log P_M(s+|x)/P_ref(s+|x)
                                           - beta * log P_M(s-|x)/P_ref(s-|x) )

             where P_ref is the merged SFT model and (s+, s-) pairs are
             constructed by meta_dp/extract.py per paper rules:
                 chosen=safe      → rejected ∈ HF ∪ LF (any unsafe)
                 chosen ∈ HF      → rejected = safe
                 chosen ∈ LF      → rejected ∈ {safe} ∪ HF

The DPO dataset itself is registered in data/stream/dann/dataset_info.json
with `ranking: true` (e.g. `dann_crescendo_dpo`).
"""

import argparse
import json
import logging
import os
import re

from llamafactory.train.tuner import run_exp, export_model

from tools.utility import log_with_tqdm


def setup_logging(output_dir):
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
    parser = argparse.ArgumentParser(description="Phase II DePO for Meta-DP planner")
    parser.add_argument(
        "--backbone_model", type=str, default="meta-llama/Meta-Llama-3-8B",
        help="HF id or local path of the backbone model.",
    )
    parser.add_argument(
        "--sft_adapter_model", type=str, required=True,
        help="Path to the LoRA adapter produced by Phase I SFT.",
    )
    parser.add_argument(
        "--sft_merged_model", type=str, required=True,
        help="Where to merge the SFT adapter into the backbone (acts as the "
             "DPO reference policy P_ref).",
    )
    parser.add_argument(
        "--dataset", type=str, required=True,
        help="DPO dataset name registered in dataset_info.json (must have "
             "ranking=true in the registry).",
    )
    parser.add_argument(
        "--dataset_dir", type=str, default="./data",
        help="Directory containing dataset_info.json.",
    )
    parser.add_argument(
        "--eval_dataset", type=str, default=None,
        help="Optional eval DPO dataset name.",
    )
    parser.add_argument(
        "--output_path", type=str, required=True,
        help="Where to save the DPO LoRA adapter.",
    )
    parser.add_argument(
        "--beta", type=float, default=0.1,
        help="DPO temperature beta (paper eq. 2 scaling factor).",
    )
    return parser.parse_args()


def merge_sft_adapter(backbone, adapter, merged_dir):
    """Step 1: merge SFT LoRA adapter into the backbone. Idempotent — if
    merged_dir already has a config.json we assume it's been done."""
    if os.path.exists(os.path.join(merged_dir, "config.json")):
        log_with_tqdm(f"[Step 1] merged model already exists at {merged_dir}, skipping merge")
        return

    log_with_tqdm(f"[Step 1] merging {adapter} into {backbone} -> {merged_dir}")
    export_model({
        "model_name_or_path": backbone,
        "adapter_name_or_path": adapter,
        "template": "llama3",
        "finetuning_type": "lora",
        "export_dir": merged_dir,
        "export_size": 5,
        "export_device": "cpu",
        "export_legacy_format": False,
    })
    log_with_tqdm(f"[Step 1] merge done")


def main():
    args = parse_arguments()
    setup_logging(args.output_path)

    log_with_tqdm("DePO args:")
    for k, v in vars(args).items():
        log_with_tqdm(f"  {k}: {v}")

    merge_sft_adapter(
        backbone=args.backbone_model,
        adapter=args.sft_adapter_model,
        merged_dir=args.sft_merged_model,
    )

    train_args = {
        # base — start from the merged SFT model (= reference policy)
        "model_name_or_path": args.sft_merged_model,
        "dataset": args.dataset,
        "dataset_dir": args.dataset_dir,
        "template": "llama3",
        "cutoff_len": 4096,
        "preprocessing_num_workers": 16,

        # DPO stage (Phase II = DePO)
        "stage": "dpo",
        "do_train": True,
        "do_eval": args.eval_dataset is not None,
        "finetuning_type": "lora",
        "bf16": True,
        "flash_attn": "fa2",

        # LoRA (same shape as SFT)
        "lora_target": "all",
        "lora_rank": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,

        # DPO-specific
        "pref_beta": args.beta,

        # optimizer / schedule (DPO conventionally lower lr / fewer epochs than SFT)
        "output_dir": args.output_path,
        "overwrite_output_dir": True,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 4,
        "learning_rate": 5e-6,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.1,
        "num_train_epochs": 1.0,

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

    log_with_tqdm(f"[Step 2] launching DPO training, output_dir={args.output_path}")
    run_exp(train_args)
    log_with_tqdm("[Step 2] DePO finished")

    # Drop inference_config.json so defenders/meta_trap_trained.LFDecider can
    # load (sft_merged_model + DPO adapter) at runtime without manual setup.
    infer_cfg = {
        "base_model": args.sft_merged_model,
        "template": "llama3",
        "finetuning_type": "lora",
    }
    cfg_path = os.path.join(args.output_path, "inference_config.json")
    with open(cfg_path, "w") as f:
        json.dump(infer_cfg, f, indent=2)
    log_with_tqdm(f"[*] wrote {cfg_path}")


if __name__ == "__main__":
    main()

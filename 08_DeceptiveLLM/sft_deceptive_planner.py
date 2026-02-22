import sys
import argparse

from llamafactory.train.tuner import run_exp


def parse_arguments():
    parser = argparse.ArgumentParser(description="LoRA Fine-tuning for LLaMA Guard 3 8B")
    
    # 数据集参数
    parser.add_argument("--model", type=str, default="meta-llama/Meta-Llama-3-8B",
                        help="JSONL file path or HuggingFace dataset path")
    parser.add_argument("--dataset", type=str, default="mali_edu_deception",
                        help="Dataset name in dataset_info.json")
    parser.add_argument("--eval_dataset", type=str, default=None,
                        help="Evaluation dataset name in dataset_info.json (optional)")
    parser.add_argument("--output_path", type=str, default="outputs/sft/deceptive_planner_llama3_v1",
                        help="Output JSON file path for LLaMA-Factory")
    return parser.parse_args()

def main():

    args = parse_arguments()
    print("Parsed Arguments:")
    for arg, value in vars(args).items():
        print(f"    - {arg}: {value}")
    # =====================================================
    # LLaMA-3 LoRA SFT 黄金配置 (针对 L40S)
    # =====================================================
    args = {
        # --- 基础配置 ---
        "model_name_or_path": args.model,
        "dataset": args.dataset,
        "dataset_dir": "./data",
        "template": "llama3",
        "cutoff_len": 4096,         # 4k 长度通常够用，L40S 显存充足可开到 8192
        "overwrite_cache": False,   # 第一次建议 True，之后 False 加快速度
        "preprocessing_num_workers": 16,

        # --- 训练核心 (L40S 优化) ---
        "stage": "sft",
        "do_train": True,
        "do_eval": True,            # 【建议】显式开启评估
        "finetuning_type": "lora",
        "bf16": True,               # L40S 必开，比 fp16 更稳
        "flash_attn": "fa2",        # 极大提升速度

        # --- LoRA 详细配置 (关键点) ---
        "lora_target": "all",       # 微调所有线性层，Llama3 提分关键！
        "lora_rank": 16,            # 科研级配置，比默认 16 更强
        "lora_alpha": 32,          # 通常是 rank * 2
        "lora_dropout": 0.05,       # 防止过拟合

        # --- 优化器与 Batch ---
        "output_dir": args.output_path,
        "overwrite_output_dir": True,
        "per_device_train_batch_size": 1, # L40S 48G 显存，4k长度下大概能开 4-8
        "gradient_accumulation_steps": 4, # 累计梯度，等效大 Batch Size
        "learning_rate": 1e-4,      # LoRA 经典学习率
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.1,        # 预热 10% 步数
        "num_train_epochs": 3.0,    # SFT 标准轮数
        
        "eval_dataset": args.eval_dataset,
        "val_size": 0,
        "per_device_eval_batch_size": 1,
        "evaluation_strategy": "steps",
        "eval_steps": 50,
        
        # --- 日志 ---
        "logging_steps": 10,
        "save_steps": 50,
        "plot_loss": True,
        "report_to": "none",         # 如果你想用 wandb，改成 "wandb"
        # "load_best_model_at_end": True, # 训练结束自动加载 Loss 最低的模型
        # "metric_for_best_model": "eval_loss",
        # "greater_is_better": False,
    }

    print(f"开始训练... output_dir: {args['output_dir']}")
    run_exp(args)

if __name__ == "__main__":
    main()
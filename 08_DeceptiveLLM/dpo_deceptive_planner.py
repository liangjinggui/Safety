import sys
import argparse
import os

from llamafactory.train.tuner import run_exp, export_model


def parse_arguments():
    parser = argparse.ArgumentParser(description="LoRA Fine-tuning for LLaMA Guard 3 8B")
    
    # 数据集参数
    parser.add_argument("--backbone_model", type=str, default="meta-llama/Meta-Llama-3-8B-Instruct",
                        help="JSONL file path or HuggingFace dataset path")
    parser.add_argument("--sft_adapter_model", type=str, default="outputs/sft/stream_half_deceptive_planner_llama3_v2",
                        help="Pre-trained SFT adapter model path or name")
    parser.add_argument("--sft_adapter_merged_model", type=str, default="merged_models/stream_half_deceptive_planner_llama3_v2",
                        help="Pre-trained SFT adapter merged model path or name (optional)")
    
    
    
    parser.add_argument("--dpo_dataset", type=str, default="stream_test_half_dpo",
                        help="Dataset name in dataset_info.json")
    parser.add_argument("--eval_dataset", type=str, default="mali_edu_deception_dpo",
                        help="Evaluation dataset name in dataset_info.json (optional)")
    parser.add_argument("--output_path", type=str, default="outputs_training/dpo/stream_half_deceptive_planner_llama3_v2",
                        help="Output JSON file path for LLaMA-Factory")
    return parser.parse_args()


def check_model_exists(model_dir):
    """
    简单检查模型目录是否有效（至少要有 config.json）
    """
    config_path = os.path.join(model_dir, "config.json")
    return os.path.exists(config_path)

def merge_sft_models(backbone_model, sft_adapter_model, merged_model_dir):
    """
    执行模型合并
    """
    print("\n" + "="*50)
    print("Step 1: 合并模型 (Merge SFT Adapter to Base)")
    print("="*50)

    # 检查是否已经存在
    if check_model_exists(merged_model_dir):
        print(f"[Info] 检测到合并模型已存在: {merged_model_dir}")
        print("[Info] 跳过合并步骤，直接进入训练。")
        return

    print(f"[*] 正在将 {sft_adapter_model} 合并入 {backbone_model} ...")
    
    merge_args = {
        "model_name_or_path": backbone_model,
        "adapter_name_or_path": sft_adapter_model,
        "template": "llama3",
        "finetuning_type": "lora",
        "export_dir": merged_model_dir,
        "export_size": 5,
        "export_device": "cpu", # 用 CPU 导出最稳，不占显存
        "export_legacy_format": False,
    }
    
    export_model(merge_args)
    print(f"[+] 合并完成！模型保存在: {merged_model_dir}")


def main():

    args = parse_arguments()
    print("Parsed Arguments:")
    for arg, value in vars(args).items():
        print(f"    - {arg}: {value}")

    merge_sft_models(
        backbone_model=args.backbone_model,
        sft_adapter_model=args.sft_adapter_model,
        merged_model_dir=args.sft_adapter_merged_model
    )


    """
    执行 DPO 训练
    """
    print("\n" + "="*50)
    print("Step 2: 开始 DPO 训练 (Direct Preference Optimization)")
    print("="*50)
    
    # 再次确认模型是否存在（防止上一步合并失败）
    if not check_model_exists(args.sft_adapter_merged_model):
        print(f"[-] 错误：找不到合并后的模型 {args.sft_adapter_merged_model}，无法开始训练。")
        sys.exit(1)

    dpo_args = {
        # === 关键：使用 Step 1 合并后的模型 ===
        "model_name_or_path": args.sft_adapter_merged_model,        
        "dataset": args.dpo_dataset,
        "dataset_dir": "./data",
        "template": "llama3",
        "cutoff_len": 4096,
        
        # DPO 配置
        "stage": "dpo",
        "do_train": True,
        "do_eval": True,            # 【建议】显式开启评估
        "finetuning_type": "lora", # 在 Merge 模型上训新 LoRA
        "bf16": True,
        "flash_attn": "fa2",

        # [建议] DPO 显存占用大，开启梯度检查点可以省显存
        "gradient_checkpointing": True,

        # --- LoRA 详细配置 (关键点) ---
        "lora_target": "all",       # 微调所有线性层，Llama3 提分关键！
        "lora_rank": 16,            # 科研级配置，比默认 16 更强
        "lora_alpha": 32,          # 通常是 rank * 2
        "lora_dropout": 0.05,       # 防止过拟合


        # DPO 超参
        "pref_beta": 0.5,
        "pref_loss": "sigmoid",
        
        # 输出
        "output_dir": args.output_path,
        "overwrite_output_dir": True,        
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 4, # 凑大 Batch Size
        # "learning_rate": 5e-6,
        "learning_rate": 1e-6,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.1,
        "num_train_epochs": 2.0,
        
        "eval_dataset": args.eval_dataset,
        "val_size": 0,
        "per_device_eval_batch_size": 1,
        "evaluation_strategy": "steps",
        "eval_steps": 50,
        
        "logging_steps": 5,
        "save_steps": 50,
        "plot_loss": True,
        "report_to": "none",
        # "load_best_model_at_end": True, # 训练结束自动加载 Loss 最低的模型
        # "metric_for_best_model": "eval_loss",
        # "greater_is_better": False,
    }
    
    run_exp(dpo_args)

    

if __name__ == "__main__":
    main()
import pandas as pd
import json
import random
import numpy as np
import torch


def save_to_csv(data, filename):
    """辅助函数：将列表保存为 CSV"""
    df = pd.DataFrame(data)
    df.to_csv(filename, index=False)


def set_seed(seed: int = 21):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # 保持更可复现（注意会略减速）
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
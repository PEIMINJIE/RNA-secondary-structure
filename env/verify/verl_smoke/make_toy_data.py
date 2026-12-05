"""造一份极小的 verl 格式数据（两位数加法），只用来验证 verl 训练链路能跑通，与本仓库实验无关。

奖励走 verl 自带的 gsm8k 规则打分（data_source=openai/gsm8k，答案写在 #### 之后）。
用法: python make_toy_data.py <输出目录>
"""
import os
import random
import sys

import pandas as pd

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
rng = random.Random(0)
rows = []
for i in range(64):
    a, b = rng.randint(10, 99), rng.randint(10, 99)
    rows.append({
        "data_source": "openai/gsm8k",
        "prompt": [{"role": "user", "content": f"What is {a} + {b}? Think briefly, then write the final answer after '####'."}],
        "ability": "math",
        "reward_model": {"style": "rule", "ground_truth": str(a + b)},
        "extra_info": {"split": "train" if i < 48 else "test", "index": i},
    })
df = pd.DataFrame(rows)
df.iloc[:48].to_parquet(os.path.join(out, "train.parquet"))
df.iloc[48:].to_parquet(os.path.join(out, "val.parquet"))
print(f"train 48 / val 16 -> {out}")

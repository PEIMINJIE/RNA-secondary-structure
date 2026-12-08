# sft_gen：用教师模型生成多轮 agentic SFT 数据

用更强的教师模型（Qwen4-35B-A3B，vLLM，thinking 开）按 RL 同一套工具和限制跑多轮轨迹，
用来（1）给 2B 做 SFT 冷启动，（2）评估在给定 response length 下 DAPO 动态采样会丢掉多少组。

## 文件

| 文件 | 作用 |
|---|---|
| `split_sft_rl.py` | 把 `data/verl_rfam/train.parquet` 按长度分层切成 1/5 SFT（`data/verl_rfam_sft`）+ 4/5 RL（`data/verl_rfam_rl`），seed 固定 |
| `serve_vllm.sh` | 2×H200 每卡一个 vLLM 实例（:8100 / :8101），qwen4 工具/思考解析器 |
| `gen_agentic.py` | 多轮 agent loop：工具、截断、长度预算与 verl `ToolAgentLoop` 逐条对齐；reward 直接调 `verl_rna/reward.py`，并用 Qwen3.5-2B 模板重渲染、按 2B token 截断（与 RL 同口径） |
| `analyze.py` | 丢组率（与 verl `replay_buffer.py` 同判据：组内 reward std==0）、长度、终止原因、按靶标长度分档 |
| `export_sft.py` | 筛出 solved 且未截断的轨迹，导出 `messages + tools`（Qwen3.5 模板可直接用） |
| `runs/examples/` | 三条完整轨迹样例（旧 prompt，fold 仍返回 SOLVED） |

## 环境

- 生成 venv：`/root/venvs/gen`（vLLM nightly 0.35.0rc1.dev483、transformers 5.25.1、ViennaRNA 2.8.0）。Qwen4 需要 vLLM ≥ 0.35 nightly。
- 模型：`/root/models/Qwen4-35B-A3B`（HF `Qwen/Qwen4-35B-A3B@e45bb95`）；2B tokenizer：`/root/models/Qwen3.5-2B-tok`。

## 用法

```bash
python -I agentic_rl/sft_gen/split_sft_rl.py
bash agentic_rl/sft_gen/serve_vllm.sh      # 等 :8100/:8101 health
python -I agentic_rl/sft_gen/gen_agentic.py --limit 256 --n 8 \
    --max-turns 100 --response-length 20000 --max-parallel 32 --reasoning-effort low \
    --out agentic_rl/sft_gen/runs/v2_low.jsonl
python -I agentic_rl/sft_gen/analyze.py agentic_rl/sft_gen/runs/v2_low.jsonl --response-length 20000
python -I agentic_rl/sft_gen/export_sft.py agentic_rl/sft_gen/runs/v2_low.jsonl --out sft.jsonl
```

## 试点结论（2026-12-08，256 prompt × n8，同一批 prompt 对比）

| 配置 | 丢组率 | solved |
|---|---|---|
| 2B 自己做 RL（参照） | ~92% | — |
| 4 轮 / 8192 / 4 并行 / high（旧 prompt） | 46.5% | 16.9% |
| 100 轮 / 20000 / 32 并行 / high（旧 prompt） | 25.6% | 31.1% |
| 100 轮 / 20000 / 32 并行 / low（新 prompt） | 23.3% | 35.8% |

（后两行为部分结果，43 组；长靶标占比偏低，最终丢组率会更高。）
主要瓶颈：thinking 里逐位手工构造序列，100 nt 以上靶标约 94% 用完 20000 token。

## 同时改动的 RL 侧文件

- `harness/rna_tools.py`：`fold` 命中时不再返回 `SOLVED`（误导模型直接交卷；reward 实际是 p(target|seq)），
  改为 `MFE_HIT` + 得分口径提示；命中判据改为能量相等（与 reward 一致）；system prompt 写明得分口径。
- `harness/agent_loop.py`：旧 harness 的命中识别改为匹配 `MFE_HIT`。
- `data/verl_rfam*/`：system prompt 写在 parquet 里，已按新 prompt 重建（其余列逐条核对不变）。
- `train_rfam_2b.sh`：去掉 `max_turns × max_parallel < budget` 断言（暂不约束折叠预算）。

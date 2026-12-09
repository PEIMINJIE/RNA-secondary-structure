"""把**带轮次标记**的轨迹文本交给 reward.py 的 reward manager。

## 为什么需要

verl 自带的 reward manager（naive / dapo / …）都是

    response_str = tokenizer.decode(valid_response_ids, skip_special_tokens=True)

而 `<|im_start|>` / `<|im_end|>` 在分词器里是 special token，解码时被去掉。
`reward.py:_assistant_turns` 靠 `<|im_start|>` 切轮 —— 标记没了就切不开，整条轨迹被当成
**一轮**，`_candidate` 于是返回整条轨迹里**第一条**合法候选（通常是第一次 fold 的那条），
而不是设计上的「逐轮扫、取最后一条」。模型后面改对了也按第一条判 → 0 分 → 整组被 DAPO 丢弃。

（离线流程 sft_gen/gen_agentic.py 是自己带标记重渲染后再调 compute_score，所以没有这个问题；
  两条路径的丢组率因此不可比。）

## 做法

不改 verl、不改 reward.py：只把交给父类的 tokenizer 包一层，让它的 decode 保留 special token。
其余逻辑（取 ground_truth、调 compute_score、组装返回值）全部沿用 verl 的 NaiveRewardManager。

## 用法（hydra 覆盖）

    reward.reward_manager.source=importlib
    reward.reward_manager.name=KeepMarkersRewardManager
    reward.reward_manager.module.path=<本文件的绝对路径>
"""

from __future__ import annotations

from verl.experimental.reward_loop.reward_manager.naive import NaiveRewardManager


class _KeepSpecialTokens:
    """tokenizer 代理：decode 一律保留 special token，其余属性原样转发。"""

    def __init__(self, tokenizer):
        self._tok = tokenizer

    def decode(self, token_ids, **kwargs):
        kwargs["skip_special_tokens"] = False
        return self._tok.decode(token_ids, **kwargs)

    def __getattr__(self, name):
        return getattr(self._tok, name)


class KeepMarkersRewardManager(NaiveRewardManager):
    """NaiveRewardManager，但 compute_score 拿到的 solution_str 保留轮次标记。"""

    def __init__(self, config, tokenizer, compute_score, *args, **kwargs):
        super().__init__(config, _KeepSpecialTokens(tokenizer), compute_score, *args, **kwargs)

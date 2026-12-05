"""模型/分词器加载的直通封装。

原版在我们这边做一件与本工作无关的事：权重目录里的 `architectures` / `model_type` /
`tokenizer_class` 在磁盘上被改成内部别名，加载时再在内存里还原。
交付版去掉了那一层 —— 你用真实权重目录，直接走 transformers 的 Auto* 即可。

接口与原版一致，所以 train_sft.py / infer_sft.py 不用改。
"""

from __future__ import annotations


def load_config(path: str, entry: str = ""):
    from transformers import AutoConfig
    return AutoConfig.from_pretrained(path)


def load_tokenizer(path: str, entry: str = ""):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path)


def load_model(path: str, entry: str = "", dtype=None, device_map=None,
               text_only: bool = True):
    """text_only=True 时冻住视觉塔（handoff §6.5 ③：我们不用视觉。
    实测不能只加载文本通路 —— 权重在同一个 checkpoint 里、名字带 vision 前缀 ——
    所以退而求其次冻住它：仍占显存，但不进 optimizer、不产生梯度）。"""
    import transformers
    conf = load_config(path)
    kwargs = {}
    if dtype is not None:
        kwargs["dtype"] = dtype
    if device_map is not None:
        kwargs["device_map"] = device_map
    cls = None
    for n in (getattr(conf, "architectures", None) or []):
        cls = getattr(transformers, n, None)
        if cls is not None:
            break
    if cls is None:
        from transformers import AutoModelForCausalLM as cls  # noqa: N813
    model = cls.from_pretrained(path, config=conf, **kwargs)
    if text_only:
        n_frozen = 0
        for name, prm in model.named_parameters():
            low = name.lower()
            if any(k in low for k in ("visual", "vision", "image", "video")):
                prm.requires_grad_(False)
                n_frozen += prm.numel()
        model._frozen_vision_params = n_frozen
    return model


def alias_saved_dir(path: str, entry: str = "") -> dict:
    """交付版无需别名化，保留空实现以兼容调用方。"""
    return {}

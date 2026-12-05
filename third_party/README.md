# third_party：随仓库带的第三方源码

## verl（`third_party/verl/`）

| | |
|---|---|
| 上游 | https://github.com/volcengine/verl |
| 版本 | 标签 **v0.9.1** = commit `1876b06d0a3e4e71e06230be10af14492ca8a75b`（2026-09-20，`[misc] chore: bump version to 0.9.1 (#7947)`） |
| 许可证 | Apache-2.0。`LICENSE` 和 `Notice.txt` 原样保留在 `third_party/verl/` 里 |
| 本地修改 | **无**。与上游 v0.9.1 逐字节一致 |
| 安装方式 | 可编辑安装进 verl 环境：`uv pip install --no-deps -e third_party/verl`（`env/install_verl.sh` 会做） |

**为什么整份放进来：** 后面要改 verl 的时候，改动能和仓库一起提交、一起审，不用再维护 fork。
可编辑安装后，改 `third_party/verl/verl/` 下的代码立即生效，不用重装。

### 怎么导出的

```bash
git clone --depth 1 --branch v0.9.1 https://github.com/volcengine/verl.git /tmp/verl
git -C /tmp/verl archive --format=tar HEAD | tar -x -C third_party/verl    # 不带 .git
```

有三处和上游仓库的文件列表不一样，都不影响使用：

- 上游的 `recipe/` 是 git 子模块（verl-recipe），`git archive` 不会带上，所以这里没有。`verl.trainer.main_ppo` 用不到它。
- 上游的 `.vscode/settings.json` 被上游自己的 `.gitignore`（第 113 行 `.vscode`）挡住，`git add` 时收不进来。它只是编辑器设置。
- 上游的 `CLAUDE.md`、`.claude/skills/*`、`.codex/skills/*` 是相对软链接，指向 `AGENTS.md` 和 `.agent/skills/*`，原样保留，链接都有效。

### 和 PyPI 上的 verl 0.9.1 有什么不同

PyPI 的 wheel（`verl-0.9.1-py3-none-any.whl`）不是从这个标签逐字打包的。`verl/` 包里有 2 个文件不同，都和 TransferQueue 有关：

| 文件 | 上游标签（这里用的） | PyPI wheel |
|---|---|---|
| `verl/trainer/ppo/v1/trainer_base.py` | 非 `sync` 模式下，先用 `_tq_supports_checkpoint()` 检查装的 TransferQueue 是否 ≥0.1.9 且有 `save_checkpoint`/`load_checkpoint`，有才在存/读断点时带上 TQ 的状态 | 不检查，非 `sync` 模式下直接带上 |
| `verl/utils/transferqueue_utils.py` | 报错提示写 `pip install TransferQueue==0.1.8` | 写 `TransferQueue==0.1.10` |

对这里没有实际差别：

- 默认 `trainer.trainer_mode: sync`，这个模式下两边走的是同一条路径。
- 即使换成非 sync 模式，verl 环境装的 TransferQueue 是 0.1.10，`_tq_supports_checkpoint()` 实测返回 `True`，行为也和 PyPI 版一样。

上游的 `release/v0.9.1` 分支在标签之后还有 7 个提交（到 2026-11-05 的 `b24a3cd`），包括：

- `#8457`：只在开了 critic 时才从 TransferQueue 取 values；
- `#8509`：按条件取 token 级奖励；
- 若干 NPU 相关修复。

这里用的是标签（也就是正式发布的那一版），没有跟这些后续提交。

### 以后要改或者升级

- **改 verl：** 直接改 `third_party/verl/` 下的文件，然后在上面「本地修改」一行写清楚改了什么、为什么。
- **升级：** 换一个标签重新导出，覆盖整个目录。然后：
  - 更新本文的版本和 commit；
  - 按 `env/README.md` 重新核对 `env/locks/verl.txt` 里 vllm、torch 等的版本是否还配套；
  - 跑一遍 `bash env/verify/run_all.sh`。

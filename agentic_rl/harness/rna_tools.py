"""Agentic 工具层（协议文本要求 ②：Agentic Tool 整合）—— handoff §1 的 T1–T5。

这一层只做三件事，刻意**不碰模型**：
  1. 把 5 个工具声明成 chat 模板 `tools=` 能吃的 JSON schema；
  2. 执行工具，按 §1 的价目表累加 **mfe-等效** 成本；
  3. 把返回渲染成 §2.3 的 `<fold>` 诊断面板文本（外层的 `<tool_response>`
     由模板自己包，这里不要手写）。

🚨 三个会静默算错的地方，都在这里处理掉了：

(a) **价目表必须用 mfe-等效，不能用墙钟**。§1 的常数是实测比值
    （T4=1.0、T5=0.854、T2/T3=0.007、T1=0）。墙钟会把 CPU 争用算进成本，
    而我们公布的主轴是「折叠调用量」—— 这正是 RNAinverse 那次
    `estimated()=elapsed/per_call` 把预算算成不可复现的根因
    （见 release/extra/README_topk_protocol.md §2.2）。这里**只数调用**。

(b) **fold 缓存会压低计数**。同一条序列重复出现时直接返回缓存，
    §6.5⑤③ 明确说这是合法优势，但必须在 spec 里写明。
    所以 `ToolSession.stats()` 同时给 `calls_charged`（去重后，计费）
    和 `calls_requested`（模型实际发起的次数），两个数都要进报告。

(c) **pf() 之后的搭车量不另计费**：`pr_structure` / `ensemble_defect`
    共用同一个 DP 矩阵。把它们单独计一次会凭空抬高成本，
    让我们的方法在「同等折叠预算」这条主轴上显得更贵。
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import RNA  # noqa: E402

ALPHABET = set("ACGU")
COMPLEMENT = {("A", "U"), ("U", "A"), ("G", "C"), ("C", "G"), ("G", "U"), ("U", "G")}

# ---------------------------------------------------------------- 价目表（§1）
COST = {
    "pair_table": 0.0,
    "energy_of": 0.007,
    "energy_breakdown": 0.007,
    "fold": 1.0,
    "ensemble": 0.854,
}

P_MIN = 1e-20          # §6.4：log p 的裁剪下界，不裁剪会被一轮灾难性失败主导
MAX_CANDIDATES = 64    # energy_of 一次最多排多少条（价格 0.007/条，预算挡不住）


def pairs_of(struct: str) -> list[tuple[int, int]]:
    st, out = [], []
    for i, c in enumerate(struct, 1):
        if c == "(":
            st.append(i)
        elif c == ")" and st:
            out.append((st.pop(), i))
    return sorted(out)


def spaced(s: str) -> str:
    return " ".join(s)


def despace(s: str) -> str:
    return "".join(s.split())


def check_struct(s: str, want_len: int | None = None) -> str | None:
    """校验一个**模型给的**点括号串。返回 None = 合法，否则返回给模型看的错误串。

    🚨 这道门不是为了友好提示，是为了不把进程搞崩。
    ViennaRNA 的 `eval_structure` / `pr_structure` / `ensemble_defect` 都是
    C 实现，拿到不平衡的括号或长度与序列不符的结构会**直接 segfault**
    （2026-12-04 作业 54157581 实测 rc=139，跑了 8 分钟后 core dump）。
    我当时只给 `pair_table` 加了校验 —— 那只修了「返回的结果没意义」这一面，
    另外三个把结构直接喂进 C 层的工具一个都没管。
    所以校验必须集中在这里，由每个接受 `structure` 参数的工具统一调用。
    """
    if not s:
        return "error: empty structure"
    bad = set(s) - set(".()")
    if bad:
        return (f"error: not a dot-bracket string (found {sorted(bad)[:5]}). "
                f"Use only '.', '(' and ')'.")
    depth = 0
    for c in s:
        depth += (c == "(") - (c == ")")
        if depth < 0:
            return "error: a ')' appears before its matching '('."
    if depth:
        return f"error: unbalanced brackets ({depth} unmatched '(')."
    if want_len is not None and len(s) != want_len:
        return (f"error: structure length {len(s)} does not match the target length "
                f"{want_len}. Omit the argument to use the target.")
    return None


def seed_sequence(target: str) -> str:
    """O(L)、**零折叠**地造一条「长度正好、配对全互补」的起始序列。

    为什么需要它（2026-12-04 实测逼出来的）：零样本下两个尺寸都写不出
    长度正好 L 的序列 —— 2B 给了 181/192 个答案但只有 1 个长度对，
    9B 一个答案都没给出来。于是 RL 的 step-0 里每条 rollout 都同样失败，
    组内 reward 全同、DAPO 的 Dynamic Sampling 把每个组都丢掉，训练没有信号。

    给一条合法的起始序列，任务就从「数到 L」变成「改进一条已有序列」——
    后者正是 handoff §3.1 corruption-reversal 的那个形状。
    代价是 0（不折叠），所以在「折叠预算」这条公布主轴上不改变任何口径。

    ⚠️ 它**不是** handoff §1 那 5 个工具之一，是环境侧的脚手架。
    报告里要单列为一条偏离，并且要有 scaffold=none 的对照。
    """
    pt = pairs_of(target)
    seq = ["A"] * len(target)
    for k, (i, j) in enumerate(pt):
        a, b = ("G", "C") if k % 2 == 0 else ("C", "G")
        seq[i - 1], seq[j - 1] = a, b
    return "".join(seq)


def legality(target: str, seq: str) -> dict:
    """§6.3：自由解码 + 事后过滤。检查互补是 O(L)，不折叠，所以在主轴上免费。"""
    seq = despace(seq).upper().replace("T", "U")
    out = {"sequence": seq, "len_ok": len(seq) == len(target),
           "alpha_ok": bool(seq) and set(seq) <= ALPHABET}
    if not (out["len_ok"] and out["alpha_ok"]):
        out["pairs_ok"] = False
        out["n_bad_pairs"] = None
        out["malformed"] = True
        return out
    bad = [(i, j) for i, j in pairs_of(target) if (seq[i - 1], seq[j - 1]) not in COMPLEMENT]
    out["pairs_ok"] = not bad
    out["n_bad_pairs"] = len(bad)
    out["bad_pairs"] = bad[:20]
    out["malformed"] = bool(bad)
    return out


# ------------------------------------------------------- 工具 schema（给 tools=）
def tool_schemas() -> list[dict]:
    """function-calling 的常见 schema 形状：`{type, function:{name, description,
    parameters}}` —— 骨干的模板直接认这一套。模板用 `tool | tojson` 把它**原样**
    塞进 `<tools>` 块，所以这里写的每个字描述都会进 prompt；价格也写进去，
    让模型知道哪个工具贵。"""
    L = "the RNA sequence, letters ACGU, no spaces, same length as the target"
    S = "a dot-bracket structure string, no spaces"
    return [
        {"type": "function", "function": {
            "name": "pair_table",
            "description": ("Pair table of a dot-bracket structure: which position pairs with "
                            "which. Call it on the TARGET to learn which positions must be "
                            "complementary, or on a folded structure to diff against the target. "
                            "Cost: 0 (free)."),
            "parameters": {"type": "object", "properties": {
                "structure": {"type": "string", "description": S}},
                "required": ["structure"]}}},
        {"type": "function", "function": {
            "name": "energy_of",
            "description": ("Free energy dG(sequence, structure) in kcal/mol: the cost of folding "
                            "THIS sequence into THIS structure. It does not search, so it is ~140x "
                            "cheaper than fold(). Use it to rank many candidate sequences against "
                            "the target and fold only the best one. Accepts several sequences, one "
                            "per line. Cost: 0.007 per sequence."),
            "parameters": {"type": "object", "properties": {
                "sequences": {"type": "string", "description": L + "; several allowed, one per line"},
                "structure": {"type": "string", "description": S}},
                "required": ["sequences", "structure"]}}},
        {"type": "function", "function": {
            "name": "energy_breakdown",
            "description": ("Per-loop energy breakdown of dG(sequence, structure): tells you WHICH "
                            "hairpin / stack / interior loop is costing you. Cost: 0.007."),
            "parameters": {"type": "object", "properties": {
                "sequence": {"type": "string", "description": L},
                "structure": {"type": "string", "description": S}},
                "required": ["sequence", "structure"]}}},
        {"type": "function", "function": {
            "name": "fold",
            "description": ("Minimum free energy fold of a sequence: returns the MFE structure, its "
                            "energy, the base-pair distance to the target, and which target pairs "
                            "failed to form. This is the expensive one. Cost: 1.0."),
            "parameters": {"type": "object", "properties": {
                "sequence": {"type": "string", "description": L}},
                "required": ["sequence"]}}},
        {"type": "function", "function": {
            "name": "ensemble",
            "description": ("Partition function of a sequence: returns the ensemble free energy, the "
                            "probability p(target|sequence) of the target in the Boltzmann ensemble, "
                            "and the normalized ensemble defect NED. p is the quantity to maximize; "
                            "NED still separates bad designs when p underflows. Cost: 0.854."),
            "parameters": {"type": "object", "properties": {
                "sequence": {"type": "string", "description": L},
                "structure": {"type": "string", "description": S + "; defaults to the target"}},
                "required": ["sequence"]}}},
    ]


# 🚨 这份提示是 2026-12-04 零样本实测改出来的，不是凭感觉写的。第一版（只说
#    「调用工具、最后给 <seq>」）的结果：2B 和 9B 都会发合法的 <tool_call>
#    （68.8% / 60.4%），但 **48/48 一条序列都没给出来** —— token 预算全花在
#    推理上，9B 更是 45 次调用里 44 次只是 pair_table。
#    所以这版把三件事写死：先给候选再诊断、推理最多一句、长度必须正好 L。
SYSTEM_TEXT = (
    "You design RNA sequences. Given a target secondary structure in dot-bracket "
    "notation, find a sequence over A, C, G, U whose minimum free energy (MFE) fold is "
    "exactly that structure.\n"
    "Scoring: if the MFE fold of your final sequence is not the target, the score is 0. "
    "If it is, the score is p(target | sequence), the probability of the target in the "
    "Boltzmann ensemble (0 to 1). So reaching the target MFE is necessary but not the end: "
    "a higher p is better (the ensemble tool measures p).\n"
    "Rules of thumb that work: a paired position must be complementary to its partner "
    "(G-C is strongest, then A-U, then G-U); fill unpaired positions with A.\n"
    "Procedure: FIRST write a full candidate sequence of exactly the right length, THEN "
    "measure it with a tool, THEN read the diagnostics and revise. Do not spend turns "
    "reasoning without proposing a candidate.\n"
    "Keep any explanation to ONE short sentence. Never restate or re-type the target "
    "structure in your reply.\n"
    "Each tool call costs folding budget (see each tool's description); spend it where it "
    "buys the most information.\n"
    "When you are done, reply with the final sequence alone, wrapped as "
    "<seq> ... </seq>, and call no tool in that message.\n"
    "Example of a tool call:\n"
    "<tool_call>\n<function=fold>\n<parameter=sequence>\nGGGAAACCC\n"
    "</parameter>\n</function>\n</tool_call>\n"
    "Example of a final answer:  <seq> GGGAAACCC </seq>"
)

# 无工具对照（单轮、零折叠）。要求 ① 不做 SFT，所以这条是「骨干本身能做到多少」
# 的下界；agentic 那条比它好多少，才是工具+反馈流的净贡献。
SYSTEM_TEXT_NOTOOLS = (
    "You design RNA sequences. Given a target secondary structure in dot-bracket "
    "notation, output a sequence over A, C, G, U of exactly the same length whose "
    "minimum free energy fold is that structure. Paired positions must be "
    "complementary (A-U, G-C, or G-U).\n"
    "Reply with the sequence alone, wrapped as <seq> ... </seq>, and nothing else."
)


# ------------------------------------------------------------------ 执行与计费
class ToolSession:
    """一个 episode 一个实例。成本、缓存、非法计数都挂在这上面。"""

    def __init__(self, target: str, budget: float | None = None, cache: bool = True):
        self.target = despace(target)
        self.budget = budget
        self.use_cache = cache
        self.charged = 0.0
        self.calls_charged: dict[str, int] = {}
        self.calls_requested: dict[str, int] = {}
        self._fold: dict[str, tuple[str, float]] = {}
        self._pf: dict[str, tuple[float, float, float]] = {}
        self.n_malformed = 0
        self.best = None            # 迄今最好的 (p, seq)
        self.turns: list[dict] = []

    # ---- 计费
    def _charge(self, name: str, units: float, cached: bool) -> None:
        self.calls_requested[name] = self.calls_requested.get(name, 0) + 1
        if cached:
            return
        self.calls_charged[name] = self.calls_charged.get(name, 0) + 1
        self.charged += COST[name] * units

    def over_budget(self) -> bool:
        return self.budget is not None and self.charged >= self.budget

    def stats(self) -> dict:
        return {"mfe_equiv_charged": round(self.charged, 4),
                "calls_charged": dict(self.calls_charged),
                "calls_requested": dict(self.calls_requested),
                "n_malformed": self.n_malformed,
                "cache_enabled": self.use_cache}

    # ---- 原语
    def _do_fold(self, seq: str) -> tuple[str, float]:
        if self.use_cache and seq in self._fold:
            self._charge("fold", 1, cached=True)
            return self._fold[seq]
        fc = RNA.fold_compound(seq)
        res = fc.mfe()
        self._fold[seq] = res
        self._charge("fold", 1, cached=False)
        return res

    def _do_pf(self, seq: str, struct: str) -> tuple[float, float, float]:
        """(e_ens, p(struct|seq), ned)。

        ⚠️ handoff 的 §6.5⑤① 和 §1 在这里**自相矛盾**，实测定案（作业 54160837）：
            §6.5⑤①  说 compute_bpp=0 有 1.9x 加速 —— 实测 1.39x(L=30)~1.86x(L=100)，对。
            §1       说 ensemble_defect 在 pf() 之后搭车、成本 0.001 —— **不对**，
                     NED 要配对概率矩阵，bpp=0 时它一律返回 -1.0。
        两者不能同时成立。本工具保持 bpp=0 以匹配 §1 的 0.854 价格
        （实测 pf/mfe = 0.906 @L=100，与 0.854 同量级），因此 **NED 在工具侧不可用**，
        返回 None 而不是把 -1.0 当成信号。要 NED 就得把价格重报成
        实测的 pf/mfe = 1.48~1.77 —— 那是协议口径的改动，留给用户/协议方定。
        reward 侧不受此限（那边的折叠不计入策略预算），已改成 bpp=1。
        """
        key = seq + "|" + struct
        if self.use_cache and key in self._pf:
            self._charge("ensemble", 1, cached=True)
            return self._pf[key]
        md = RNA.md()
        md.compute_bpp = 0
        fc = RNA.fold_compound(seq, md)
        e_ens = fc.pf()[1]
        p = fc.pr_structure(struct)        # 搭车，不另计费（见模块 docstring (c)）
        try:
            ned = fc.ensemble_defect(struct)
        except Exception:
            ned = None
        # 🚨 NED 定义在 [0,1]。compute_bpp=0 时 ensemble_defect 拿不到配对概率矩阵，
        #    实测返回 **-1.0** —— 不抛异常、不报错，就是一个越界的数。
        #    不拦住的话 `<fold>` 面板会把 ned=-1.000 当成真信号给模型看，
        #    而 §6.4 的早期阶段 reward 正是靠 NED（p 下溢时只有它有区分度），
        #    那条信号会死得无声无息。作业 54160837 在实测 bpp 与 NED/速度的关系。
        if ned is not None and not (0.0 <= ned <= 1.0):
            ned = None
        res = (e_ens, p, ned)
        self._pf[key] = res
        self._charge("ensemble", 1, cached=False)
        return res

    # ---- 对外：5 个工具
    def call(self, name: str, args: dict) -> str:
        fn = getattr(self, "t_" + name, None)
        if fn is None:
            return f"error: unknown tool {name!r}. Available: {', '.join(COST)}"
        try:
            return fn(args)
        except Exception as e:                      # 工具自己炸了不能把 episode 炸掉
            return f"error: {type(e).__name__}: {e}"

    def t_pair_table(self, args: dict) -> str:
        """校验走统一的 check_struct（见它的 docstring：这道门是防 segfault 的）。"""
        s = despace(args.get("structure") or self.target)
        self._charge("pair_table", 1, cached=False)
        err = check_struct(s, len(self.target))
        if err:
            return err + " Omit the argument to get the pair table of the target."
        pt = pairs_of(s)
        unpaired = [i for i, c in enumerate(s, 1) if c == "."]
        return (f"length={len(s)}  n_pairs={len(pt)}  n_unpaired={len(unpaired)}\n"
                "pairs  " + " ".join(f"({a},{b})" for a, b in pt)
                + "\nunpaired  " + " ".join(str(i) for i in unpaired[:60]))

    def t_energy_of(self, args: dict) -> str:
        struct = despace(args.get("structure") or self.target)
        err = check_struct(struct, len(self.target))      # 不校验会把 C 层搞崩
        if err:
            return err
        raw = args.get("sequences") or args.get("sequence") or ""
        if isinstance(raw, (list, tuple)):
            cands = [despace(x) for x in raw]
        else:
            cands = [despace(x) for x in str(raw).replace(",", "\n").splitlines() if x.strip()]
        cands = [c.upper().replace("T", "U") for c in cands if c]
        if not cands:
            return "error: no sequences given"
        # 上限：模型可以一次粘一千行，每条都要建一个 fold_compound。
        # 价格是 0.007/条所以预算挡不住它，只能在这里挡。
        if len(cands) > MAX_CANDIDATES:
            cands = cands[:MAX_CANDIDATES]
        self._charge("energy_of", len(cands), cached=False)
        lines = [f"dG(sequence, structure) for {len(cands)} candidate(s), kcal/mol:"]
        rows = []
        for c in cands:
            lg = legality(struct, c)
            if not (lg["len_ok"] and lg["alpha_ok"]):
                rows.append((None, c, f"invalid (len {len(c)}, need {len(struct)})"))
                continue
            fc = RNA.fold_compound(c)
            rows.append((fc.eval_structure(struct), c, ""))
        ok = [r for r in rows if r[0] is not None]
        ok.sort(key=lambda r: r[0])
        for dg, c, note in ok:
            lines.append(f"  {dg:+8.2f}   {spaced(c)}")
        for dg, c, note in rows:
            if dg is None:
                lines.append(f"  {'n/a':>8}   {note}")
        if ok:
            lines.append(f"lowest dG is the first row; fold() it first "
                         f"(measured: median 3.6x fewer folds than folding in generation order)")
        return "\n".join(lines)

    def t_energy_breakdown(self, args: dict) -> str:
        seq = despace(args.get("sequence", "")).upper().replace("T", "U")
        struct = despace(args.get("structure") or self.target)
        err = check_struct(struct, len(self.target))      # 不校验会把 C 层搞崩
        if err:
            return err
        lg = legality(struct, seq)
        if not (lg["len_ok"] and lg["alpha_ok"]):
            return f"error: sequence must be {len(struct)} letters over ACGU, got {len(seq)}"
        self._charge("energy_breakdown", 1, cached=False)
        fc = RNA.fold_compound(seq)
        total = fc.eval_structure(struct)
        # 🚨 `eval_structure_verbose(struct, path)` 把逐环明细写到 **stdout**，
        #    给了文件名也一样（SWIG 绑定里那个参数没接上 FILE*）。
        #    后果不是难看：RL 的 rollout 里模型每调一次这个工具就往作业日志里
        #    灌几十行，2026-12-04 实测把日志刷到看不见 `[rl] step` 这类进度行，
        #    监控等于失效。所以在调用期间把 fd 1 整个重定向到临时文件，
        #    再读回来 —— 不依赖绑定怎么处理那个参数。
        path = os.path.join(os.environ.get("TMPDIR", "/tmp"),
                            f"rna_eb_{os.getpid()}_{len(seq)}.txt")
        detail = ""
        try:
            sys.stdout.flush()
            saved = os.dup(1)
            try:
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                os.dup2(fd, 1)
                os.close(fd)
                fc.eval_structure_verbose(struct, path)
            finally:
                os.dup2(saved, 1)
                os.close(saved)
            with open(path) as fh:
                detail = fh.read().strip()
            os.unlink(path)
        except Exception:
            detail = "(per-loop detail unavailable)"
        if len(detail) > 4000:          # 长题的明细能有上百行，截断后再进 prompt
            detail = detail[:4000] + "\n…(truncated)"
        return f"total dG = {total:+.2f} kcal/mol\nper-loop detail (0.01 kcal/mol units):\n{detail}"

    def t_fold(self, args: dict) -> str:
        seq = despace(args.get("sequence", "")).upper().replace("T", "U")
        lg = legality(self.target, seq)
        if not (lg["len_ok"] and lg["alpha_ok"]):
            self.n_malformed += 1
            return (f"error: sequence must be exactly {len(self.target)} letters over ACGU; "
                    f"got {len(seq)}. Not folded, no budget spent.")
        if lg["malformed"]:
            self.n_malformed += 1
        s_mfe, e_mfe = self._do_fold(seq)
        e_t = RNA.fold_compound(seq).eval_structure(self.target)
        bpd = RNA.bp_distance(s_mfe, self.target)
        got_pairs = set(pairs_of(s_mfe))
        missing = [p for p in pairs_of(self.target) if p not in got_pairs]
        head = (f"<fold> bpd={bpd} dG_target={e_t:+.2f} dG_mfe={e_mfe:+.2f} "
                f"gap={e_t - e_mfe:+.2f}")
        # 命中判据与 verl_rna/reward.py 一致：能量相等（共最优时结构串可以不同），不是 bpd==0。
        # 🚨 2026-12-08：原来这里返回「SOLVED: the MFE fold is exactly the target」——
        #    但 reward 是 p(target|seq)，MFE 命中只是拿到非零分。实测（Qwen4-35B 649 条）
        #    161/161 条看到 SOLVED 就直接交卷、没有一条去优化 p，全部轨迹只调了 4 次 ensemble。
        #    所以命中时只陈述事实 + 提示得分口径，不再说「解决了」。标记串 MFE_HIT 供旧 harness 识别。
        if abs(e_t - e_mfe) < 1e-6:
            note = "" if bpd == 0 else (f" (a different structure ties at the same energy, "
                                         f"bpd={bpd})")
            return (head + " MFE_HIT: the target is a minimum free energy structure of this "
                    f"sequence{note}. Score = p(target|sequence), the probability of the target "
                    "in the Boltzmann ensemble; measure it with ensemble and try to raise it. </fold>")
        lines = [head, "       got   " + spaced(s_mfe),
                 "       target_pairs_not_formed  " +
                 (" ".join(f"({a},{b})" for a, b in missing[:40]) or "none")]
        if lg["bad_pairs"]:
            lines.append("       non_complementary_at  " +
                         " ".join(f"({a},{b})" for a, b in lg["bad_pairs"]))
        return "\n".join(lines) + " </fold>"

    def t_ensemble(self, args: dict) -> str:
        seq = despace(args.get("sequence", "")).upper().replace("T", "U")
        struct = despace(args.get("structure") or self.target)
        err = check_struct(struct, len(self.target))      # 不校验会把 C 层搞崩
        if err:
            return err
        lg = legality(struct, seq)
        if not (lg["len_ok"] and lg["alpha_ok"]):
            self.n_malformed += 1
            return (f"error: sequence must be exactly {len(struct)} letters over ACGU; "
                    f"got {len(seq)}. Not computed, no budget spent.")
        e_ens, p, ned = self._do_pf(seq, struct)
        if self.best is None or (p or 0) > self.best[0]:
            self.best = ((p or 0.0), seq)
        nd = f"{ned:.3f}" if ned is not None else "n/a"
        return (f"<fold> p={p:.3e} ned={nd} dG_ensemble={e_ens:+.2f} </fold>\n"
                "p is the probability of the structure in the Boltzmann ensemble; "
                "maximize it. ned is the normalized ensemble defect; minimize it.")


# ------------------------------------------------------------- 模型输出的解析
def parse_tool_calls(text: str) -> list[dict]:
    """解析模板自己规定的那套 XML 格式（**不是** JSON）：

        <tool_call>
        <function=fold>
        <parameter=sequence>
        GGGAAACCC
        </parameter>
        </function>
        </tool_call>

    🚨 不要改成 json.loads：模板的 <tools> 块里写明了这个格式，
    模型照它输出；按 JSON 解析会把每一次调用都判成失败，
    于是「模型不会用工具」这个结论是解析器造出来的假象。
    """
    out = []
    i = 0
    while True:
        a = text.find("<function=", i)
        if a < 0:
            break
        b = text.find(">", a)
        if b < 0:
            break
        name = text[a + len("<function="):b].strip()
        end = text.find("</function>", b)
        body = text[b + 1:end if end > 0 else len(text)]
        args = {}
        j = 0
        while True:
            pa = body.find("<parameter=", j)
            if pa < 0:
                break
            pb = body.find(">", pa)
            if pb < 0:
                break
            pname = body[pa + len("<parameter="):pb].strip()
            pe = body.find("</parameter>", pb)
            val = body[pb + 1:pe if pe > 0 else len(body)].strip()
            args[pname] = val
            j = (pe + len("</parameter>")) if pe > 0 else len(body)
        out.append({"name": name, "arguments": args})
        i = (end + len("</function>")) if end > 0 else len(text)
    return out


def parse_final_seq(text: str, length: int) -> str | None:
    """取最终答案。`<seq> ... </seq>` 优先；没有就找最长的一段 ACGU。

    🚨 兜底那条**必须**卡长度相等才认。原因是 T→U 的归一化之后，
    普通英文里到处都是 ACGU 串（"target" → "UARGEU" 里就有 "UA"），
    不卡长度会把说明文字里凑出来的四五个字母当成模型给的候选序列 ——
    2026-12-04 的工具层自测就是这么抓到的（`first_seq` 被填成 "UCUU"）。
    返回 None 表示「这一轮没给出可用的序列」，和「给了但折不对」是两件事，
    汇总时要分开数。
    """
    a = text.find("<seq>")
    if a >= 0:
        b = text.find("</seq>", a)
        cand = despace(text[a + 5:b if b > 0 else len(text)]).upper().replace("T", "U")
        if cand and set(cand) <= ALPHABET:
            return cand          # 带标签的原样返回（长度不对也要能数出来）
    best = ""
    cur = []
    for ch in despace(text).upper().replace("T", "U"):
        if ch in ALPHABET:
            cur.append(ch)
            if len(cur) > len(best):
                best = "".join(cur)
        else:
            cur = []
    return best if len(best) == length else None

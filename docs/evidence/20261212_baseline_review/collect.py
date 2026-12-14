"""Read existing account results from project root. Do not replay or select models."""
import csv, hashlib, json, re
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path("outputs")
HERE = Path(__file__).resolve().parent
hashes = {}


def check(p):
    p = Path(p)
    if p.as_posix() not in hashes:
        hashes[p.as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes[p.as_posix()]


def read(p):
    check(p)
    return json.loads(p.read_text(encoding="utf-8-sig"))


def csvrows(p):
    check(p)
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def weeks(p):
    check(p)
    return pd.read_parquet(p)


def dump(name, obj):
    (HERE / name).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )


def eq(a, b):
    np.testing.assert_allclose(a, b, atol=1e-8, rtol=0)


def stats(d):
    x = d.net.to_numpy(float)
    nav = np.r_[1.0, (1 + x).cumprod()]
    assert np.isfinite(x).all() and d.date.is_monotonic_increasing and d.date.is_unique
    v = dict(
        n=len(d),
        bp=x.mean() * 1e4,
        s=x.mean() / x.std(ddof=1) * np.sqrt(52) if x.std() > 0 else None,
        dd=float(max(1 - nav / np.maximum.accumulate(nav))),
        cum=nav[-1] - 1,
        turn=float(d.turnover.mean()),
        worst=float(x.min()),
    )
    if "entry_at" in d:
        assert (d.entry_at.values[1:] == d.exit_at.values[:-1]).all()
        days = (d.exit_at.iloc[-1] - d.entry_at.iloc[0]).total_seconds() / 86400
        v["a"] = np.expm1(np.log1p(x).sum() * 365.2425 / days)
    return v


keys = {
    "a": ["annual_calendar", "cagr"],
    "s": ["sharpe"],
    "dd": ["max_drawdown", "mdd"],
    "bp": ["mean_bps", "weekly_bps", "bps", "weekly_bp"],
    "turn": ["mean_turnover", "turn"],
    "cum": ["cumulative", "period_return"],
    "n": ["weeks", "n"],
}


def fields(row):
    return {
        k: float(row[c])
        for k, cols in keys.items()
        for c in cols
        if row.get(c) not in ("", None, "nan", "NaN")
    }


def verify(d, r):
    m = stats(d)
    for k, v in fields(r).items():
        if k in m and m[k] is not None:
            eq(m[k], v)
    return m


manifest = read(Path("docs/evidence/20261123_combination_baseline/manifest.json"))
assert len(manifest["files"]) == 72 and all(
    check(p) == h for p, h in manifest["files"].items()
)
ext = OUT / "b0_long_transfer_extension_v1/a001"
for task in [
    "b0_long_transfer_extension_a001_preflight",
    "b0_long_transfer_extension_a001_replay",
    "b0_weight_extension_a002_replay",
    "p6_reference_extension_a002_replay",
    "hybrid_weight_bridge_a001_history",
]:
    st = read(OUT / f"research_worker_v1/queue/state/{task}.json")
    assert (
        st["state"] == "done"
        and not any(st["exit_codes"])
        and not st["missing_outputs"]
    )
rec = read(ext / "complete.json")
for key, path in [
    ("b0", "b0_weight_extension_v1/a002"),
    ("p6", "p6_reference_extension_v1/a002"),
    ("bridge", "hybrid_weight_bridge_v1/a001"),
]:
    assert rec["input_receipts"][key] == check(OUT / path / "complete.json")
for path in [
    ext,
    OUT / "b0_weight_extension_v1/a002",
    OUT / "p6_reference_extension_v1/a002",
    OUT / "p6_transfer_v1/a001/book_results",
]:
    for fn, h in read(path / "complete.json")["files"].items():
        assert check(path / fn) == h, fn
H = "混合基准"
P = "P6 基准"
B = "B0 尾损调权"
data = {}
series = {}


def add(label, family, base, src, arm, fee, m, note="", d=None):
    n = int(m["n"])
    assert fee in (10, 30)
    obj = data.setdefault(
        label, dict(name=label, group=family, base=base, note=note, values={})
    )
    k = f"{n}_{fee}"
    assert k not in obj["values"], (label, k)
    m.update(src=src.as_posix(), arm=arm)
    obj["values"][k] = m
    if d is not None:
        series[label, n, fee] = d.set_index("date").net
        if "entry_at" in d and n == 295:
            t = d.loc[d.date.dt.year <= 2025]
            assert len(t) == 255
            add(label, family, base, src, arm, fee, stats(t), note, t)
        if n in [295, 153, 191]:
            m["years"] = {
                str(y): float(np.prod(1 + g.net) - 1)
                for y, g in d.groupby(d.date.dt.year)
            }


def account(label, family, base, src, arm, fee, d, r=None, note=""):
    m = verify(d, r or {})
    if r and r.get("mean_lo_bps") and label not in [H, P] and base:
        m["ci"] = [float(r[c]) for c in ("mean_lo_bps", "mean_hi_bps")]
    if len(d) == 6:
        m.pop("a", None)
    add(label, family, base, src, arm, fee, m, note, d)


bridge = read(Path("docs/evidence/20261204_b0_long_transfer/acceptance.json"))[
    "metrics"
]
for name, path, arm in [
    (H, ext, "BASE"),
    (B, ext, "LONG_WEIGHTS"),
    (P, OUT / "p6_reference_extension_v1/a002", "BASE"),
]:
    f = path / "weeks.parquet"
    df = weeks(f)
    for fee in (10, 30):
        w = df.loc[(df.arm == arm) & (df.fee == fee)]
        assert len(w) == 301
        eq(w.net, w.gross_ret - w.trading_cost - w.borrow_cost)
        for n, d in [(295, w.iloc[:295]), (6, w.iloc[295:]), (301, w)]:
            r = None
            if name != P:
                r = next(
                    x
                    for x in (bridge if n == 295 else rec["summary"])
                    if x["arm"] == arm
                    and x["fee"] == fee
                    and x["weeks"] == n
                    and x["period"] in ["all", "added6"]
                )
            account(
                name,
                "对照" if name != B else "混合改造",
                H if name == B else "",
                f,
                arm,
                fee,
                d,
                r,
                {
                    H: "B0 直接多头，P6 线性空头，旧 fixed_5 判向。",
                    P: "11 月登记。五种子 P6 双腿线性精排，旧 fixed_5 判向。",
                    B: "固定原方向和名单，仅改 B0 多头股权重。历史拆腿，新增六周有四周做多。",
                }[name],
            )
for path, arm, name in [
    ("b0_long_p6_short", "B0_direct_long_P6_linear_short", H),
    ("p6_linear_frozen_bce", "P6_MUON_SQRELU_linear", P),
]:
    df = weeks(OUT / (path + "_v1") / "weekly.parquet")
    if "mode" in df:
        df = df[df["mode"] == "frozen_bce"]
    for fee in (10, 30):
        w = df[(df.arm == arm) & (df.trade_bps == fee)].set_index("date").net
        eq(w.reindex(series[name, 295, fee].index), series[name, 295, fee])

tr = OUT / "p6_transfer_v1/a001/book_results"
paired = csvrows(tr / "paired.csv")
assert len(paired) == 48
for model in ["T2", "SERIAL_ID", "F432"]:
    for phase in ["validation", "history"]:
        f = tr / model / (phase + "-weeks.parquet")
        assert check(f) == read(f.parent / "complete.json")["files"][f.name]
        for (control, leg, fee), w in weeks(f).groupby(["control", "leg", "fee"]):
            ref = H if control == "HYBRID" else P
            if leg == "BASE":
                if (ref, len(w), fee) in series:
                    eq(series[ref, len(w), fee], w.net)
                else:
                    account(ref, "对照", "", f, control, fee, w)
                continue
            r = next(
                x
                for x in paired
                if (x["arm"], x["control"], x["leg"], x["phase"], int(x["fee"]))
                == (model, control, leg, phase, fee)
            )
            name = (
                ("混合" if ref == H else "P6")
                + " · "
                + model
                + (" 换多" if leg == "LONG" else " 换空")
            )
            account(
                name,
                "混合改造" if ref == H else "P6 改造",
                ref,
                f,
                control + "/" + leg,
                fee,
                w,
                r,
                "五种子单腿替换，固定旧方向。",
            )
focus = {
    "rank_votes": {"BAG": "秩投票 BAG"},
    "side_specialist_blends": {"AVG": "单种子与集成平均"},
    "specialist_risk_budget": {
        "S": "M6 集成纯空",
        "S_FULL": "M6 与 DyT44 满仓纯空",
        "S_SEED": "DyT44 单种子纯空",
    },
    "pure_short_signals": {"S_PRODUCT": "乘积信号纯空"},
    "pure_style_transformer": {"S_SIZE": "规模分组纯空"},
    "active_risk_projection": {"S_BETA": "保留 β 纯空", "S_RAW": "原始调权纯空"},
    "architecture_ballots": {"L": "PAIR 五种子纯多", "L_WEIGHT": "架构投票纯多"},
    "long_specialist_reserve": {"L_COST": "成本调权纯多", "RESERVED": "成本留现纯多"},
    "pure_short_verified_blend": {"SLOCAL": "两种空头融合"},
    "hybrid_weight_bridge": {
        "LONG_WEIGHTS": B,
        "BOTH_WEIGHTS": "混合 · 双腿调权",
        "SHORT_WEIGHTS": "混合 · 空腿调权",
    },
    "hybrid_specialist_ablation": {
        "SHORT_DYT": "混合 · DyT44 换空",
        "BOTH": "混合 · 两专家替换",
        "LONG_PAIR": "混合 · 换 PAIR 多腿",
        "SHORT_80": "混合 · 空头 80%",
        "SHORT_BLEND": "混合 · 空腿融合",
    },
    "p6_long_weights": {
        "TAIL": "原 P6 多头尾损",
        "BOTH": "原 P6 尾损＋缓冲",
        "BUFFER": "原 P6 仅缓冲",
    },
    "fixed_short_specialists": {"G05_FIXED": "G05 固定方向", "DYT_FIXED": "DyT+SELF 固定方向"},
    "frozen_sleeve_transfer": {
        "LONG": "换 43 号尾损多腿",
        "SHORT": "换 72% 卷积空腿",
        "BOTH": "43 号多＋卷积空",
    },
    "long_sleeve_steps": {
        "ROSTER": "43 号仅换名单",
        "TAIL": "43 号换名单＋尾损",
        "BOUNDS": "43 号再限仓",
        "BUFFER_ONLY": "43 号名单＋缓冲",
    },
    "cost_basis": {"MODEL": "持有成本树调权"},
    "residual_path": {"FUSION": "残差路径＋成本树"},
    "cost_reserve": {"RESERVED": "融合调权＋统一留现"},
    "side_reserve": {"RESERVED": "融合调权＋分侧留现"},
    "pair_diversity": {"PICK": "股票对去重"},
    "tail_budget": {"MATCH": "尾部风险配平"},
    "basket_likelihood": {"F10": "篮子似然 F10"},
    "affine_projection": {"SCALAR": "仿射投影"},
    "side_experts": {"EXPERT_PROB": "独立专家按概率择时"},
    "margin_flows": {"FINANCE": "融资资金流择向"},
    "window_drawdowns": {},
    "winner_portfolios": {"CONTEXT": "五个账户再融合"},
    "style_rotation": {"PICK": "风格轮动"},
    "cross_rank_expert": {"HALF": "跨模型排序 HALF"},
    "daily_conv": {"PICK": "日线卷积 PICK"},
    "stock_agreement": {"PICK": "名单认同 PICK"},
    "exposure_vintage": {"ADAPT": "暴露调整 ADAPT"},
    "pure_hybrid_rosters": {
        "L": "B0 纯多",
        "L_TAIL40": "B0 尾损纯多",
        "S": "P6 满仓纯空",
        "S_CONV100": "P6 卷积满仓纯空",
    },
    "pure_tail_long_execution": {"L": "43 号纯多", "L_NEAR40": "43 号尾损＋缓冲"},
    "pure_backbone_execution": {"S": "原 80% 纯空", "S_DIRECT90": "卷积 72% 纯空"},
    "pure_p6_regime_experts": {"S_REGIMES": "P6 普涨专家纯空"},
    "pure_p6_upside_budget": {"S_TAIL": "P6 上涨尾部约束"},
    "pure_short_underwater": {"S_STATIC90": "可加网络 72% 纯空"},
}
notes = {
    "融合调权＋分侧留现": "已过原批历史门。去 2026 年后主费年化仅多 0.065 个百分点。",
    "融合调权＋统一留现": "去 2026 年后主费年化反超失败。",
    "G05 固定方向": "压力回撤扩大约 5.27 个百分点。",
    "独立专家按概率择时": "全验证改善，分期失败，未开历史。",
    "原 P6 多头尾损": "删前五个增量做多周后主费周均转负。",
    "原 P6 尾损＋缓冲": "删前两个增量做多周后主费周均转负。",
    "混合 · DyT44 换空": "验证通过，历史双费收益下降。",
}
archive = []


def record(batch, arm, phase, fee, m, p, book="", ref=""):
    archive.append(
        [
            batch,
            arm,
            phase,
            fee,
            int(m["n"]),
            m.get("a"),
            m.get("bp"),
            m.get("s"),
            m.get("dd"),
            m.get("turn"),
            book,
            ref,
            p.as_posix(),
        ]
    )


files_by_phase = list(OUT.glob("*/a*/[tv]*_metrics.csv"))
for run in ["p6_head_refit_v1/attempts/a001", "p6_inputs_v1/attempts/a004"]:
    files_by_phase.extend((OUT / run / "report").glob("[tv]*_metrics.csv"))
for p in sorted(files_by_phase):
    if p.name not in ["test_metrics.csv", "validation_metrics.csv"]:
        continue
    batch = p.parts[1].removesuffix("_v1")
    if batch == "constituent_tail" and p.parts[2] == "a001":
        continue
    c = p.parent / "complete.json"
    files = read(c).get("files", {}) if c.exists() else {}
    phase = p.name.split("_")[0]
    f = next(p.parent.glob(phase + "_week*.parquet"), None)
    if p.name in files:
        assert check(p) == files[p.name], p
    if f and f.name in files:
        assert check(f) == files[f.name], f
    rows = [r for r in csvrows(p) if r.get("period", "all") == "all"]
    if batch in ("p6_head_refit", "p6_inputs"):
        rows = [r for r in rows if r["control"] == "BASE"]
    if not rows:
        continue
    groups = {} if not f else dict(iter(weeks(f).groupby(["arm", "fee"])))
    base = next(
        (float(r["cagr"]) for r in rows if r["arm"] == "BASE" and r["fee"] == "10"), 0.0
    )
    ref = next(
        (
            b
            for b in (H, P)
            if abs(
                data[b]["values"][("295" if phase == "test" else "153") + "_10"]["a"]
                - base
            )
            < 1e-9
        ),
        "",
    )
    for r in rows:
        a, fee = r["arm"], int(r["fee"])
        w = groups.get((a, fee))
        m = fields(r)
        if w is not None:
            try:
                m.update(verify(w, r))
            except Exception:
                print(p, a, fee)
                raise
        if batch == "allocflow_transfer_small":
            m["n"] = 153
        record(
            batch + "/" + (p.parts[3] if p.parts[2] == "attempts" else p.parts[2]),
            a,
            phase,
            fee,
            m,
            p,
            ref=ref,
        )
        label = focus.get(batch, {}).get(a)
        if batch == "fixed_short_specialists" and a != "BASE" and not label:
            label = a
        if batch == "p6_head_refit" and a != "BASE":
            label = "精排重训 · " + a
            notes[label] = "OO 为旧精排与旧方向，NO 为新精排与旧方向，NN 两头均重训。"
        if not label:
            continue
        side = batch.startswith("pure_") or batch in [
            "architecture_ballots",
            "specialist_risk_budget",
            "active_risk_projection",
            "long_specialist_reserve",
        ]
        if side:
            ref = ""
        if not side:
            assert ref, (batch, a)
            eq(groups["BASE", fee].net, series[ref, len(w), fee])
        category = "单边" if side else "混合改造" if ref == H else "P6 改造"
        account(label, category, ref, f, a, fee, w, r, notes.get(label, ""))
for (a, fee), w in weeks(OUT / "b0_weight_extension_v1/a002/weeks.parquet").groupby(
    ["arm", "fee"]
):
    p = OUT / "b0_weight_extension_v1/a002"
    label = "B0 纯多" if a == "B0" else "B0 尾损纯多"
    eq(series[label, 295, fee], w.net.iloc[:295])
    for r in read(p / "complete.json")["results"]:
        if (r["arm"], r["fee"]) == (a, fee):
            account(
                label,
                "单边",
                "",
                p / "weeks.parquet",
                a,
                fee,
                w if r["period"] == "all" else w.iloc[-6:],
                r,
            )
for batch, names in [
    (
        "gross_real_path",
        {
            "FULL": H,
            "HALF": "固定半仓",
            "WEEK_CURRENT": "单周当前",
            "PATH_CURRENT": "多周当前",
            "WEEK_MEMORY": "单周记忆",
            "PATH_MEMORY": "多周记忆",
        },
    ),
    ("gross_train_lock", {"F": "训练锁双固定", "H": "仅多动态 · 训练锁空腿"}),
]:
    p = OUT / (batch + "_v1") / ("a002" if batch == "gross_train_lock" else "a001")
    df = weeks(p / "weeks.parquet")
    for r in csvrows(p / "metrics.csv"):
        if r.get("sample", "full") != "full":
            continue
        col = "arm" if "arm" in r else "book"
        a, fee, split = r[col], int(r["fee"]), r["split"]
        w = df[(df[col] == a) & (df.fee == fee) & (df.split == split)]
        m = fields(r)
        m.update(verify(w, r))
        record(batch, a, split, fee, m, p / "metrics.csv")
        if a not in names:
            continue
        name = names[a]
        if len(w) == 295 and name == H:
            eq(series[H, 295, fee], w.net)
            continue
        add(
            name,
            "仓位控制",
            H if name != H else "",
            p / "metrics.csv",
            a,
            fee,
            m,
            "保留混合方向和名单。191 周训练期与 295 周不同。",
            w,
        )
for batch in [
    "p6_linear_bce48_transfer",
    "p6_linear_short_ranknet",
    "b0_long_p6_short",
    "ensemble_frozen_bce",
]:
    f = OUT / (batch + "_v1") / "weekly.parquet"
    d = weeks(f).rename(columns={"trade_bps": "fee"})
    if "mode" in d:
        d = d[d["mode"] == "frozen_bce"]
    if "seed" in d:
        d = d[d.seed == -1]
    if "rule" in d:
        d = d[d.rule == "full"]
    for (a, fee), w in d.groupby(["arm", "fee"]):
        if a in [
            "ORIGINAL",
            "P6_linear_baseline",
            "registered32_fixed5",
            "B0_direct_long_P6_linear_short",
        ]:
            continue
        label = {
            "width48_fixed5": "BCE 48 维 · 5%",
            "width48_plain": "BCE 48 维 · 无增强",
            "FIRST_SHORT": "RankNet 首个空周",
            "ALWAYS_NEW": "RankNet 全程换空",
            "B0_linear_long_P6_linear_short": "B0 线性多＋P6 线性空",
        }.get(a, a)
        ref = H if batch == "b0_long_p6_short" else P
        account(
            label,
            "前序组合"
            if batch == "ensemble_frozen_bce"
            else "混合改造"
            if ref == H
            else "P6 改造",
            ref,
            f,
            a,
            fee,
            w,
            note="去 2026 后优势消失。" if a == "FIRST_SHORT" else "只有历史同窗比较。",
        )


for r in csvrows(OUT / "p6_linear_bce48_transfer_v1/paired.csv"):
    if (
        r["rule"] == "full"
        and r["arm"] == "width48_fixed5"
        and r["control"] == "registered32_fixed5"
    ):
        data["BCE 48 维 · 5%"]["values"]["295_" + r["fee"]]["ci"] = [
            float(r[c]) for c in ("mean_lo_bps", "mean_hi_bps")
        ]
# Preserve the report-only results as such. The weekly mean cannot be inferred from CAGR.
t2 = Path("docs/research_20261212_p6_t2_self_bce_results.md")
check(t2)
for fee, section in zip((10, 30), t2.read_text(encoding="utf8").split("### ")[1:3]):
    for line in section.splitlines():
        if not line.startswith("| T2 ") or line.count("|") != 7 or line.count("%") != 3:
            continue
        x = [c.strip() for c in line.strip("|").split("|")]
        cum, a, s, dd = [float(c.rstrip("%")) for c in x[2:]]
        add(
            x[0] + " · " + x[1],
            "P6 改造",
            P,
            t2,
            x[1],
            fee,
            dict(n=295, cum=cum / 100, a=a / 100, s=s, dd=dd / 100),
            "事后探索。仅有报告舍入值，无周账，周均留空。",
        )
assert len([n for n in data if n.startswith("T2 ")]) == 5
# Earlier fixed 50/50 accounts, using the same entry and exit dates only after exact date matching.
p = OUT / "baseline_v4_research_835/weekly.parquet"
old = weeks(p)
for fee, br in [(10, "0.0835"), (30, "0.12")]:
    w = old[old.comparison == f"history/B0+CS_WIN3/LS50/vs-v3/{fee}/{br}"]
    for col, name in [("candidate", "v4 · B0＋CS"), ("control", "v3 对照")]:
        w = w.copy()
        assert w.date.tolist() == list(series[H, 295, fee].index)
        w["net"] = w[col]
        w["turnover"] = 0.0
        m = stats(w)
        m.pop("turn")
        m["a"] = (1 + m["cum"]) ** (365.2425 / 2107) - 1
        add(name, "各半组合", "", p, col, fee, m, "旧批各半组合，日历年化按同日 2107 天折算。", w)

# Independent sleeve extensions remain separate from complete portfolios.
for path, names in [
    ("pure_tail_long_extension_v1/a002", {"L": "43 号纯多", "L_NEAR40": "43 号尾损＋缓冲"}),
    ("pure_backbone_extension_v1/a001", {"S": "原 80% 纯空", "S_DIRECT90": "卷积 72% 纯空"}),
]:
    f = OUT / path / "weeks.parquet"
    assert check(f) == read(f.parent / "complete.json")["files"][f.name]
    for (a, fee), w in weeks(f).groupby(["arm", "fee"]):
        eq(w.net.iloc[:295], series[names[a], 295, fee])
        account(names[a], "单边", "", f, a, fee, w)
        if len(w) == 301:
            account(names[a], "单边", "", f, a, fee, w.iloc[-6:])
for batch in [
    "allocflow_mechanism_probe",
    "allocflow_reward_factor",
    "gross_long_dynamic",
    "gross_side_attribution",
    "p6_self_norm",
]:
    p = OUT / (batch + "_v1/a001/metrics.csv")
    for r in csvrows(p):
        if r.get("sample", "full") != "full":
            continue
        m = fields(r)
        m.setdefault(
            "n", 153 if "split" not in r else 295 if r["split"] == "early" else 191
        )
        record(
            batch,
            r.get("arm", r.get("policy", r.get("book"))),
            r.get("split", "validation"),
            int(r["fee"]),
            m,
            p,
            " · ".join(
                r[k] for k in ("mode", "book", "side", "policy", "member") if r.get(k)
            ),
        )
paths = set()
for pattern in [
    "*/metrics.csv",
    "*/report/metrics.csv",
    "*/attempts/a*/report/metrics.csv",
    "*/a*/report/metrics.csv",
    "*/attempts/*/report/evaluation/metrics.csv",
]:
    paths.update(OUT.glob(pattern))
for p in sorted(paths):
    batch = p.parts[1].removesuffix("_v1")
    for r in csvrows(p):
        fee = r.get("trade_bps", r.get("fee"))
        if (
            fee not in ("10", "30", "10.0", "30.0")
            or not r.get("weeks")
            or not r.get("sharpe")
        ):
            continue
        fee = int(float(fee))
        m = fields(r)
        if "dd" not in m or "a" not in m:
            continue
        if "turn" not in m and r.get("turnover"):
            m["turn"] = float(r["turnover"])
        if "bp" not in m and r.get("long_bp") and r.get("short_bp"):
            m["bp"] = float(r["long_bp"]) + float(r["short_bp"])
        if not all(np.isfinite(v) for v in m.values()):
            continue
        if (
            r.get("coverage_scope", "full_calendar") != "full_calendar"
            or float(r.get("missing_penalty", 0) or 0) != 0
        ):
            continue
        if r.get("scope", "full").startswith("own_top"):
            continue
        book = " · ".join(
            r[k]
            for k in (
                "source",
                "model",
                "mode",
                "book",
                "rule",
                "seed",
                "long_slots",
                "scope",
                "period",
                "borrow_annual",
                "borrow",
                "borrow_ann",
            )
            if r.get(k)
        )
        record(
            batch,
            r.get("arm", r.get("portfolio", "—")),
            r.get("phase", r.get("split", "原表")),
            fee,
            m,
            p,
            book,
        )
        if batch == "p6_dec_history":
            label = (
                r["source"] + " · " + r["arm"] + " · " + r["seed"] + " / " + r["book"]
            )
            add(label, "骨干 " + r["book"], "", p, r["arm"], fee, m, "仅在同设备、种子、用途和区间内比较。")
for task in sum(
    [
        read(OUT / path / "jobs.json")
        for path in [
            "b0_weight_extension_v1/a002",
            "pure_p6_factor_risk_v1/a001",
            "pure_p6_regime_experts_v1/a001",
        ]
    ],
    [],
):
    st = read(OUT / ("research_worker_v1/queue/state/" + task["id"] + ".json"))
    assert st["state"] == "done" and not any(st["exit_codes"])
for (name, n, fee), v in series.items():
    obj = data[name]
    if obj["group"] in ["单边", "各半组合"]:
        continue
    m = obj["values"][f"{n}_{fee}"]
    for key, ref in [("H", H), ("P", P)]:
        if (ref, n, fee) not in series:
            continue
        t = series[ref, n, fee]
        assert t.index.equals(v.index), (name, n, fee)
        diff = (v - t) * 1e4
        m[key] = [diff.mean()] + [
            diff.sort_values(ascending=False).iloc[k:].mean()
            for k in (1, 3, 5, 10)
            if n > k
        ]
        if n == 295:
            m[key + "yr"] = [float(g.mean()) for _, g in diff.groupby(diff.index.year)]
    if m.get("ci") and obj["base"] and n >= 153:
        assert obj["base"] in [P, H]
# Display order only. The original acceptance rules stay with each batch.
top = [
    H,
    B,
    "混合 · T2 换空",
    "混合 · SERIAL_ID 换多",
    "单周当前",
    "仅多动态 · 训练锁空腿",
    "多周当前",
    P,
    "P6 · SERIAL_ID 换多",
    "原 P6 多头尾损",
    "原 P6 尾损＋缓冲",
    "融合调权＋分侧留现",
    "融合调权＋统一留现",
    "BCE 48 维 · 5%",
    "RankNet 首个空周",
    "G05 固定方向",
    "T2 42 · 旧三头",
]
result = [data[k] for k in dict.fromkeys(top + list(data))]
for obj in result:
    obj["top"] = obj["name"] in top
    for k in obj["values"]:
        assert (
            k.split("_")[0] + "_30" in obj["values"]
            and k.split("_")[0] + "_10" in obj["values"]
        )


def writecsv(name, rows):
    with (HERE / name).open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows(rows)


columns = [
    "a",
    "bp",
    "s",
    "dd",
    "cum",
    "turn",
    "worst",
    "ci",
    "H",
    "P",
    "Hyr",
    "Pyr",
    "arm",
    "src",
]
writecsv(
    "comparison.csv",
    [
        [
            "方案",
            "分组",
            "参照",
            "周数",
            "单边bp",
            "净日历年化",
            "净bp每周",
            "Sharpe",
            "最大回撤",
            "累计净收益",
            "周均换手",
            "最差周",
            "原配对区间bp",
            "对混合原值及删1/3/5/10周bp",
            "对P6原值及删1/3/5/10周bp",
            "对混合2021至2026逐年增量bp",
            "对P6逐年增量bp",
            "原臂",
            "来源",
        ]
    ]
    + [
        [
            obj["name"],
            obj["group"],
            obj["base"],
            *k.split("_"),
            *[m.get(c) for c in columns],
        ]
        for obj in result
        for k, m in obj["values"].items()
    ],
)
writecsv(
    "inventory.csv",
    [
        [
            "批次",
            "实验臂",
            "原阶段",
            "单边bp",
            "周数",
            "净年化",
            "净bp每周",
            "Sharpe",
            "最大回撤",
            "周均换手",
            "原表分组",
            "同批BASE识别",
            "来源",
        ]
    ]
    + archive,
)
dump("manifest.json", hashes)
dump("accounts.json", result)
print(len(result), len(archive), len(set(r[0] for r in archive)), len(hashes))

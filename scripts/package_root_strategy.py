"""Package the verified ROOT-only account runner, or export a sealed pre-trade case."""
from __future__ import annotations

import argparse
from datetime import date
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/evidence/20261214_root_kit"
DEST = EVIDENCE.with_name("20261214_root_portable")
BUNDLE = "ROOT_strategy.zip"
SOURCES = ("root_strategy", "brier_decision", "hybrid_decision", "risk_decision", "independent_portfolio")
CASES = ("first_validation", "first_test", "extra_vote")
SEEDS = (42, 43, 44)
PHASES = {"validation": 153, "test": 295}

GUIDE = """# ROOT 离线研究决策

本包对应 root-kit-v1。输入已经包含股票表示、可用名单、情景预测、风险冲击和上期状态。只做单周推理和仓位解释。没有联网、委托或实盘功能。它不从行情生成这些上游数据。没有旧 BCE 方向头的权重或分数。

## 运行

解压到空目录，在其中使用 Python 3.10 或更新版本、NumPy（验证环境 1.26.4）。无需原项目或 PyTorch。

    python -B root_strategy.py --case first_validation.json --arm ROOT --top 5
    python -B root_strategy.py --case first_test.json --arm XJOINT --top 5
    python -B root_strategy.py --case extra_vote.json --arm XVOTE --top 5
    python -B root_strategy.py --case extra_vote.json --top 50

不指定 --arm 就同时列出六种研究目标，--top 只限制输出中展示的输入贡献条数。解压目录保持 weights 子目录原样。SHA256SUMS 按未压缩文件字节列出除自身以外的全部 SHA-256 值。外部的 archive.json 另签存压缩包摘要。三个样例按日期取验证首个可交易周、历史首个可交易周、历史首个 XVOTE 额外保护周，没有按收益挑样。

## 如何读一周决策

- decision.score 取 42、43、44 三个独立 ROOT 方向头的原始分差均值。大于零时主多，其余主空。不是校准概率。训练的有界胜负差为 z / √(4+z²)。三份方向参数均独立重训，沿用原始编码器和 40/10 代理标签。依赖原初值，无法据此推断未来收益。
- decision.reference 加上全部 50 项 tokens 的 contribution 还原分差。贡献以训练均值为参照，描述本周决策。它不能解释交易损益的因果来源。标记腿别与同一证券在不同侧的记录应保留。
- targets 中每项含 symbol、side（+1 多，−1 空）、weight（正的资金比例）。实际成交还需可借、开盘和费用检查。没有交易资格时全部为空。ROOT 在 B0 前 20 与 P6 线性后 10 之间择一等权。XTAIL 仅重配 B0。XBUDGET 再限制 P6/T2 的空侧分歧转移。XJOINT 用快慢两种信号、换手和不确定性决定日常反侧仓位。XTREND 在逆趋势且下行风险偏高时以 1 个百分点为步长找足够的保护仓位，最高四分之一。XVOTE 按三头分歧缩减额外保护。XVOTE 是对照。
- facts.floor、full_guard、protect 分别为常规反向份额、完整风险保护后的反向份额和各账户应用值。facts.rms、limit 为最近 20 日下行风险与对应历史上限。next_state 是下一次计算要传入的 XJOINT 影子目标，始终使用该字段，即使只显示了另一个账户。
- 离线引擎使用双精度浮点数，个别连续比例与原单精度分数生成的权重可有舍入差异。原结果以封存账户为准。不得依此直接替换研究基准或实盘策略。

## 输入契约

version 固定为 root/1。需要 UTF-8 JSON，五个顶层字段须与示例一致。每个日期表示决策日，输入必须在当时已知。接口检查结构和日期，无法鉴别错误标记为历史的未来数据。

- market.date 格式 YYYY-MM-DD，active 为布尔值。有交易资格时必须同时给出 b0 的 20 只股票尾损权重映射、p6 和 t2 各 10 个标识的有序列表、probability_up、trend 以及 forecasts 对各股票的下行与上行情景二元组。收益与费率用小数。资格和情景由上游决定。
- features.symbols 是方向输入的 50 个标识。x42、x43、x44 各为 50×129 原值矩阵，前 40 行多侧，后 10 行空侧，末列分别是 +1 和 −1。三份原 128 维表示按相同名单和顺序对齐。训练期中心和尺度放在参数文件中。方向输入名单与交易名单口径不同，不能互换。
- shock.date 与 market.date 相同。sessions 为截至 through 的 272 个有序交易日，through 不晚于决策日。long、short 是按本周的 XBUDGET 名单及权重回算的每日损失序列，正数表示亏损。长侧取负收益，空侧取正收益。未提供券源时不能凭此代替可借检查。
- previous 首周为 null，之后输入上一次的 next_state。只有当 market 是含 date 和 active=false 的现金周时，features、shock 才同时为 null。独立的新阶段重新从 null 开始。示例中的上一状态已经给好，不要跨例相接。
"""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def dump(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2)+"\n").encode()


def load(path):
    return json.loads(path.read_bytes())


def compare(got, expected):
    if isinstance(expected, dict):
        assert isinstance(got,dict) and set(got)==set(expected)
        for name,value in expected.items():
            compare(got[name],value)
    elif isinstance(expected,list):
        assert isinstance(got,list)
        for a,b in zip(got,expected,strict=True):
            compare(a,b)
    elif type(expected) is float:
        assert type(got) in (float,int) and math.isclose(got,expected,rel_tol=0.,abs_tol=1.e-11)
    else:
        assert type(got) is type(expected) and got==expected


class Replay:
    def __init__(self):
        archive = load(EVIDENCE/"archive.json")
        for key in ("summary.json","manifest.json","receipts.json","ready.json",*[s+".json" for s in CASES]):
            assert digest((EVIDENCE/key).read_bytes())==archive[key]
        self.manifest = load(EVIDENCE/"manifest.json")
        self.base = ROOT/"outputs/root_kit_v1"/self.manifest["attempt"]
        summary = load(EVIDENCE/"summary.json")
        self.hashes = {k.replace(chr(92),"/"):h for k,h in summary["files"].items()}
        assert digest((self.base/"summary.json").read_bytes())==archive["summary.json"]
        assert set(summary["reports"])==set(PHASES)
        assert len(load(EVIDENCE/"receipts.json"))==8
        self.samples = {}
        self.results = {}
        for phase,n in PHASES.items():
            rows = [json.loads(r) for r in self.checked(phase+"_replay.jsonl").splitlines()]
            dates = [r["date"] for r in rows]
            assert dates==sorted(set(dates)) and len(rows)==n
            assert summary["reports"][phase]["total"]==n*6
            assert sum(r["active"] for r in rows)==(140 if phase=="validation" else 295)
            for i,row in enumerate(rows):
                assert row["date"] not in self.samples and row["date"]<="2026-10-09"
                self.samples[row["date"]] = (phase,i,rows[i-1]["next_state"] if i else None)
                self.results[row["date"]] = row

    def checked(self, name):
        data = (self.base/name).read_bytes()
        assert digest(data)==self.hashes[name],name
        return data

    def case(self, day):
        if day not in self.samples:
            raise ValueError("unavailable decision date; only the frozen 448 weekly dates can be exported")
        phase,i,state = self.samples[day]
        with np.load(io.BytesIO(self.checked(phase+".npz")),allow_pickle=False) as a:
            observations = json.loads(a["observations"].tobytes())
            item = observations[i]
            assert item["market"]["date"]==day
            if item["market"]["active"]:
                j = sum(u["market"]["active"] for u in observations[:i])
                item["features"].update({f"x{s}":a[f"x{s}"][j].tolist() for s in SEEDS})
        return dict(version="root/1",**item,previous=state)

    def contents(self):
        files = {}
        for k in SOURCES:
            name = k+".py"
            src = self.base/"source"/name
            data = src.read_bytes()
            assert digest(data)==self.manifest["files"][str(src)]
            files[name] = data
        for k in ("index",*[f"s{s}" for s in SEEDS]):
            name = f"weights/{k}.json"
            files[name] = self.checked(name)
        assert json.loads(files["weights/index.json"])==load(EVIDENCE/"ready.json")["weights"]
        for k in CASES:
            name = k+".json"
            raw = self.checked(name)
            assert raw==(EVIDENCE/name).read_bytes()
            case = json.loads(raw)
            compare(case,self.case(case["market"]["date"]))
            files[name] = raw
        files["README.md"] = GUIDE.encode()
        files["SHA256SUMS"] = "".join(f"{digest(raw)}  {k}\n" for k,raw in sorted(files.items())).encode()
        return files


def pack(files):
    output = io.BytesIO()
    with ZipFile(output,"w") as zf:
        for name,data in sorted(files.items()):
            info = ZipInfo(name,(2026,12,14,0,0,0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            zf.writestr(info,data,compress_type=ZIP_DEFLATED,compresslevel=9)
    return output.getvalue()


def exercise(payload, replay, day=None):
    with tempfile.TemporaryDirectory(prefix="root_verify_") as td:
        directory = Path(td)
        with ZipFile(io.BytesIO(payload)) as zf:
            assert zf.testzip() is None
            assert sorted(zf.namelist())==sorted(replay.contents())
            for name in zf.namelist():
                assert (directory/name).resolve().is_relative_to(directory.resolve())
            zf.extractall(td)
        names = [s+".json" for s in CASES]
        if day:
            names = ["case.json"]
            (directory/names[0]).write_bytes(dump(replay.case(day)))
        checked = {}
        for name in names:
            item = load(directory/name)
            when = item["market"]["date"]
            command = [sys.executable,"-E","-s","-B","-X","utf8","root_strategy.py","--case",name,"--top","50"]
            ret = subprocess.run(command,cwd=td,capture_output=True,timeout=90)
            if ret.returncode:
                raise ValueError(ret.stderr.decode("utf8",errors="replace"))
            ans = json.loads(ret.stdout)
            compare(ans,replay.results[when])
            checked[name] = dict(date=when,active=ans["active"],targets=len(ans["targets"]),
                                 positions=sum(map(len,ans["targets"].values())))
        if not day:
            args = [sys.executable,"-E","-s","-B","-X","utf8","root_strategy.py","--case","extra_vote.json",
                    "--arm","XVOTE","--top","5"]
            answer = json.loads(subprocess.check_output(args,cwd=td,timeout=90))
            assert list(answer["targets"])==["XVOTE"] and len(answer["decision"]["tokens"])==5
            # Tampering with even whitespace in a model file must fail before use.
            with (directory/"weights/s43.json").open("ab") as f:
                f.write(b" ")
            failure = subprocess.run(args,cwd=td,capture_output=True,timeout=90)
            assert failure.returncode!=0 and b"weight hash mismatch" in failure.stderr
        return checked


def publish(path, content, check):
    if check or path.exists():
        assert path.read_bytes()==content,path
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as f:
            f.write(content)


def main():
    if not __debug__:
        raise RuntimeError("checks require standard interpreter, without -O")
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--check",action="store_true",help="verify only")
    arg.add_argument("--date",help="one of the sealed historical dates")
    arg.add_argument("--out",type=Path,help="new JSON path, never overwritten")
    args = arg.parse_args()
    if bool(args.date)!=bool(args.out) or (args.date and args.check):
        arg.error("--date and --out go together, separately from --check")
    replay = Replay()
    files = replay.contents()
    payload = pack(files)
    assert pack(files)==payload
    if args.date:
        if date.fromisoformat(args.date).isoformat()!=args.date or args.date not in replay.samples:
            arg.error("only one of the 448 historical weeks may be exported")
        if args.out.exists() or args.out.suffix.lower()!=".json":
            arg.error("provide a fresh .json file")
        assert (DEST/BUNDLE).read_bytes()==payload
        checks = exercise(payload,replay,args.date)
        publish(args.out,dump(replay.case(args.date)),False)
        print(json.dumps(checks))
        return
    checks = exercise(payload,replay)
    report = dict(cases=checks, members={k:digest(v) for k,v in files.items()},
                  package=BUNDLE, sha256=digest(payload), deterministic=True,
                  weights_tamper_rejected=True, reference_dates=len(replay.samples))
    archive = {BUNDLE:report["sha256"],"checks.json":digest(dump(report))}
    publish(DEST/BUNDLE,payload,args.check)
    publish(DEST/"checks.json",dump(report),args.check)
    publish(DEST/"archive.json",dump(archive),args.check)
    print(json.dumps(dict(examples=checks,bytes=len(payload),sha256=report["sha256"])))


if __name__=="__main__":
    main()

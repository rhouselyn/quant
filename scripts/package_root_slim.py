"""Create an offline, stateless ROOT package and verify every sample in a clean directory."""
from pathlib import Path
from zipfile import ZipFile
import argparse
import io
import json
import subprocess
import sys
import tempfile

import package_root_strategy as common
from package_root_strategy import ROOT, digest, dump, compare, load, pack, publish

EVIDENCE = ROOT/'docs/evidence/20261214_plain_kit'
DEST = EVIDENCE.with_name('20261214_plain_portable')
BUNDLE = 'ROOT_slim.zip'
CASES = ('first_validation','first_test','both_risks','one_risk')
GUIDE = """# ROOT 简化策略

## 用已有案例复算

解压至空目录。在目录中使用 Python 3.10 或以上及 NumPy（核验版本 1.26.4）。只运行 root_slim.py 即可。无需 PyTorch、网络或旧 BCE 文件。权重的 SHA-256 嵌在脚本中，压缩包内 SHA256SUMS 列出除自身外的每个文件。

    python -B root_slim.py --case both_risks.json --arm SPLIT --top 5
    python -B root_slim.py --case one_risk.json --arm UNION --top 10
    python -B root_slim.py --case first_test.json --top 50
    python -B root_slim.py --case first_validation.json

四个输入分别为 2021-06-04 两项保护均出现、2021-06-18 只有一项保护、2021-01-08 历史首个有效周、2018-04-06 验证首个有效周，按日期选例。--top 控制删股敏感性展示数，非持仓上限。省略 --arm 时并列输出四套目标。每个样例可单独运行，不带入其他样例的持仓。

## 看懂输出

1. decision.heads 对每个新训练的 ROOT 成员给出 long、short、bias 和总分。两个侧别分别先平均同一套表示再投影。侧分已经带模型符号，三项相加取三成员平均得到 decision.score。正分主多，负分或零主空。原损失替换为 (√(4+z²)−tz)/2，训练目标 t 取原 40/10 胜负的正负一。不是对盈亏幅度或胜率的直接承诺。
2. decision.omit 为固定其余输入、删一只、重新平均该侧后得到的新总分。difference 为原总分减去删后总分。flip 表示主方向是否改变。flips 是 50 次试验中会翻转的次数。它们解释敏感性，不能相加分解收益，也不能视作胜率。真正交易名单未因删股诊断而改变。
3. 只有 facts.opposed 为真时才加保护。slow_signed 是加入压力券费后的趋势在主方向上的符号。五日与二十日下行均方根同时超出各自历史九成分位时，PULSE 取两个窗口建议保护的较小值。DEPTH 检查最近二十日从最高点到当前的跌幅 loss 是否超过预算 budget。超出时，从零到四分之一每次试加一个百分点保护，取第一个能使跌幅达标的比例，无法达标时选跌幅最小处的最小比例。at_depth 为该历史场景计算值，不代表未来损失上限。
4. facts.protect 的 UNION 取两种保护较大值，SPLIT 各取一半。四项都使用同一主方向。targets 按账户给出真实目标的股票标识 symbol、侧别 side（1 多，−1 空）和正权重 weight。主仓和保护仓合计一倍。现金周全部为空。委托能否成交、融券额度、交易费用及自然漂移需要另行判断。
5. 本包只含研究决策引擎。原股票编码器、上游排序、资格名单、价格、实际可借性和交易接口均不包含在内。没有读取旧方向权重或分数，仍沿用原训练监督、表示及初值。历史上的重叠结果不是新样本证明。不得自动替换基准或实盘账户。

## 提供其他已授权的完整输入

输入为 UTF-8 JSON，顶层严格限于 version、market、features、shock。version 为 plain/1。不得添加 previous、情景估值、旧方向、实际盈亏或未来数据。字段核验不能检测错误标注时间的外部数据。

- market.date 为 YYYY-MM-DD 决策日期。active 为布尔值。现金周只给出这两项，features 与 shock 均为 null。有资格时还须 b0（多侧 20 个正的尾损权重及证券标识、总和为一）、p6 与 t2（各 10 个有序标识），趋势 trend 取原市场序列 20 日收益 / 20 加 60 日收益 / 60。利率和收益为小数，脚本另加 12%×7/365 再按主方向取符号。空侧的 T2 混合比例为新增标的数 k 大于零时 min(0.5,1/k)，否则为零。
- features.symbols 有序列出 50 个方向输入。x42、x43、x44 均为 50×129 原值矩阵，前 128 列是对应编码器的股票表示，末列前 40 行为 +1、后 10 行为 −1。三份名单和顺序完全对齐。它与实际 20/10 交易篮子口径不同。
- shock.date 与决策日相同。through 不晚于决策日。sessions 为截至 through 的 272 个交易日。long 和 short 为按本周实际多空篮子的内部权重回算的每日损失，小数且正值代表亏损。长侧损失等于负收益，短侧损失等于收益。前 252 日用于历史阈值，最后 20 日只作当前检查。不能直接套用另一只篮子的损失序列。
"""


class Package:
    def __init__(self):
        archive = load(EVIDENCE/'archive.json')
        for name,digest_value in archive.items():
            assert digest((EVIDENCE/name).read_bytes())==digest_value
        manifest = load(EVIDENCE/'manifest.json')
        self.base = ROOT/'outputs/plain_kit_v1'/manifest['attempt']
        assert digest((self.base/'summary.json').read_bytes())==archive['summary.json']
        self.summary = load(EVIDENCE/'summary.json')
        self.spec = manifest
        self.records = {}
        for phase in ('validation','test'):
            for line in self.data(phase+'_sealed.jsonl').splitlines():
                record = json.loads(line)
                day = record['date']
                assert day<='2026-10-09' and day not in self.records
                self.records[day] = record
        assert len(self.records)==448 and sum(v['active'] for v in self.records.values())==435
        self.source = common.Replay()
        assert self.records.keys()==self.source.results.keys()

    def data(self,name):
        raw = (self.base/name).read_bytes()
        assert digest(raw)==self.summary['files'][name]
        return raw

    def case(self,day):
        obj = self.source.case(day)
        market = obj['market']
        keep = ('date','active','trend','b0','p6','t2') if market['active'] else ('date','active')
        return dict(version='plain/1',market={k:market[k] for k in keep},features=obj['features'],shock=obj['shock'])

    def package(self):
        path = self.base/'source/root_slim.py'
        entries = {'root_slim.py':path.read_bytes(),'README.md':GUIDE.encode('utf8')}
        assert digest(entries['root_slim.py'])==self.spec['files'][str(path)]
        for s in (42,43,44):
            name = f'weights/s{s}.json'
            entries[name] = self.source.checked(name)
            assert digest(entries[name])==self.spec['files'][str(self.source.base/name)]
        for k in CASES:
            name = k+'.json'
            raw = self.data(name)
            day = self.summary['samples'][k]
            compare(json.loads(raw),self.case(day))
            assert raw==(EVIDENCE/name).read_bytes()
            entries[name] = raw
        entries['SHA256SUMS'] = ''.join(f"{digest(data)}  {k}\n" for k,data in sorted(entries.items())).encode()
        return entries

    def smoke(self,raw,day=None):
        with tempfile.TemporaryDirectory(prefix='root_slim_') as td:
            folder = Path(td)
            with ZipFile(io.BytesIO(raw)) as zb:
                assert zb.testzip() is None
                assert sorted(zb.namelist())==sorted(self.package())
                for name in zb.namelist():
                    assert (folder/name).resolve().is_relative_to(folder.resolve())
                zb.extractall(td)
            if day:
                (folder/'export.json').write_bytes(dump(self.case(day)))
            base = [sys.executable,'-E','-s','-B','-X','utf8','root_slim.py','--case']
            checks = {}
            for k in (('export',) if day else CASES):
                file = k+'.json'
                ans = subprocess.run([*base,file,'--top','50'],capture_output=True,cwd=td,timeout=60)
                if ans.returncode:
                    raise ValueError(ans.stderr.decode('utf8',errors='replace'))
                response = json.loads(ans.stdout)
                stamp = load(folder/file)['market']['date']
                compare(response,self.records[stamp])
                checks[k] = dict(date=stamp,active=response['active'],targets=len(response['targets']),
                                 orders=sum(map(len,response['targets'].values())))
            if not day:
                args = [*base,'both_risks.json','--arm','SPLIT','--top','5']
                result = json.loads(subprocess.check_output(args,cwd=td,timeout=60))
                assert list(result['targets'])==['SPLIT'] and len(result['decision']['omit'])==5
                obj = load(folder/'one_risk.json')
                obj['previous'] = None
                (folder/'unauthorized.json').write_bytes(dump(obj))
                out = subprocess.run([*base,'unauthorized.json'],capture_output=True,cwd=td,timeout=60)
                assert out.returncode!=0 and b'unexpected field set' in out.stderr
                with (folder/'weights/s42.json').open('ab') as f:
                    f.write(b' ')
                out = subprocess.run(args,capture_output=True,cwd=td,timeout=60)
                assert out.returncode!=0 and b'incorrect hash' in out.stderr
            return checks


def main():
    if not __debug__:
        raise RuntimeError('do not disable assertions')
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--check',action='store_true')
    cli.add_argument('--date')
    cli.add_argument('--out',type=Path)
    args = cli.parse_args()
    if bool(args.date)!=bool(args.out) or (args.date and args.check):
        cli.error('use --date and --out together without --check')
    package = Package()
    entries = package.package()
    payload = pack(entries)
    assert pack(entries)==payload
    if args.date:
        if args.date not in package.records or args.out.exists() or args.out.suffix.lower()!='.json':
            cli.error('expected a sealed date and a new JSON filename')
        assert (DEST/BUNDLE).read_bytes()==payload
        check = package.smoke(payload,args.date)
        publish(args.out,dump(package.case(args.date)),False)
        print(json.dumps(check))
        return
    samples = package.smoke(payload)
    report = dict(cases=samples,weights_tamper_rejected=True,extra_inputs_rejected=True,
                  package=BUNDLE,sha256=digest(payload),deterministic=True,
                  members={k:digest(v) for k,v in entries.items()},reference_dates=len(package.records))
    archive = {BUNDLE:digest(payload),'checks.json':digest(dump(report))}
    publish(DEST/BUNDLE,payload,args.check)
    publish(DEST/'checks.json',dump(report),args.check)
    publish(DEST/'archive.json',dump(archive),args.check)
    print(json.dumps(dict(examples=samples,bytes=len(payload),sha256=digest(payload))))


if __name__=='__main__':
    main()

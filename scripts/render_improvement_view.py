"""Build current strategy comparison from signed summary files and the first complete snapshot."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from policy_view_data import examples
import research_view_data as diagnostics

DOC = Path(__file__).resolve().parents[1]/'docs'
EVIDENCE = DOC/'evidence'
DEST = EVIDENCE/'20261213_strategy_view'
BASE,TAIL,T2 = '混合基准','B0 尾损调权','混合 · T2 换空'
FOCUS = [BASE,TAIL,'原样本 · 有界分差','ROOT · 双窗异常','简化保护 · 仅未收复跌幅','简化保护 · 取较大值','简化保护 · 两者各半',
         '简化保护 · 单股敏感周','简化保护 · 只用 P6 空侧','ROOT 三百票 · 等权','ROOT 三百票 · 近五周','ROOT · 双窗解除','五日解除 · 双窗','未收复跌幅 · 二十日','保守对冲 · 逐股定仓','可加调权 · 收益与下行','可加调权 · 尾损蒸馏',
         'B0 调权 + 空头分歧限额','分歧限额 + 重估对冲','分歧限额 + 原比例对冲',
         '原样本 · 平方分差','原样本 · 概率平方差','新头 · 原名单尾损调权','新头 · 空头分歧限额',
         '下行异常 · 慢趋势确认','概率平方差 · 标准化线性','概率平方差 · 残差层','新头 · 分歧限额与重估',
         '新头 · 慢趋势确认','新头 · 分歧调节保护','逐步投票 · 已知全段','胜负分差 · 逐股线性','胜负分差 · 完整残差层','两步配置 · 续持估值','方向择边 · 择优 · 上个自然月','seed 调权 · 近一周','epoch 轮换 · 近五周','净敞口 · 取消常规保护','净敞口 · 保留常规保护','分年估值 · 年均','分年估值 · 全期删年','短期保护 · 只看年际敏感度','分年估值 · 最坏删年','分年估值 · 双重确认',
         '机会损失 · 原空篮','平均估值 · 限额空篮','权益保护 · 反向配仓','权益保护 · 同净留现','B0 调权 + 空头名单各半','条件收益差 · 四分之一混合','B0 调权 + T2 换空','快慢冲突限额 + B0 调权','限额 + B0 调权 + T2',
         T2,'P6 基准','单周当前','固定半仓','独立情景硬切','独立成本配比 + B0 调权']
FACTOR = dict(BASE=BASE,TAIL=TAIL,T2=T2,TAIL_T2='B0 调权 + T2 换空',
              Q='快慢冲突限额',QUORUM='快慢冲突限额 + B0 调权',Q_T2='限额 + T2',
              Q_TAIL_T2='限额 + B0 调权 + T2')
SCENARIO = dict(HARD='独立情景硬切',SOFT='独立连续配比',COST='独立成本配比',
                COST_TAIL='独立成本配比 + B0 调权',MATCH='事后同平均目标')
MANDATE = dict(CORE='旧头 75% + 快慢 25%',CORE_EQUAL='旧头 75% + 快慢 25% · 等权',
               STATIC='旧头 75% + 各半 25%',DUAL='独立快慢含成本',RAW='独立快慢',
               FAST='独立快信号',SLOW='独立慢信号')
FIRST = dict(full='独立可加择向',no_market='可加 · 去市场',no_baskets='可加 · 去名单',
             no_switch='可加 · 去换仓约束',half='独立固定各半',frequency='固定训练占比',long_only='有空单才做多')


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def stable(x):
    return json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('</','<\\/')


def info(row):
    return {k:row.get(k) for k in ('cagr','bp','sharpe','dd','turn','compound','long','short','ci','trim','missing20_bp')}


def locked(folder,filename,expected):
    p = folder/filename
    assert hashlib.sha256(p.read_bytes()).hexdigest()==expected, p
    return p


def ledger(g,n,expected,dates):
    if len(g)!=n or not g.date.is_monotonic_increasing or not g.date.is_unique:
        raise ValueError(f'invalid calendar for {n}')
    if n in dates:
        assert dates[n]==g.date.tolist()
    dates[n] = g.date.tolist()
    np.testing.assert_allclose(g.net,g.gross_ret-g.trading_cost-g.borrow_cost,atol=1e-12,rtol=0)
    assert (g.net>-1).all() and g.net.notna().all()
    nav = np.r_[1.,(1+g.net.to_numpy()).cumprod()]
    stats = dict(compound=float(nav[-1]-1),bp=float(g.net.mean()*1e4),turn=float(g.turnover.mean()),
                 dd=float(1-(nav/np.maximum.accumulate(nav)).min()),
                 gross_bp=float(g.gross_ret.mean()*1e4),trade_bp=float(g.trading_cost.mean()*1e4),
                 borrow_bp=float(g.borrow_cost.mean()*1e4),long=float(g.long_w.mean()),short=float(g.short_w.mean()))
    if n>8:
        days = (pd.Timestamp(g.exit_at.iloc[-1])-pd.Timestamp(g.entry_at.iloc[0])).total_seconds()/86400.
        stats['cagr'] = float(nav[-1]**(365.2425/days)-1)
        stats['sharpe'] = float(np.sqrt(52)*g.net.mean()/g.net.std()) if g.net.std()>1e-12 else 0.
    for k,v in stats.items():
        if expected.get(k) is not None:
            np.testing.assert_allclose(v,expected[k],atol=1e-10,rtol=0,err_msg=k)
    stats['net'] = [round(float(x),12) for x in g.net]
    return {**expected,**stats}


def dominance(record,base,risk='dd'):
    if base is None or record==base or record['n']<=8:
        return None
    metrics = ('cagr','bp','sharpe',risk)
    diff = {}
    for f in ('10','30'):
        g,b = record['v'][f],base['v'][f]
        for k in metrics:
            if g.get(k) is None or b.get(k) is None:
                return None
            diff[f,k] = g[k]-b[k]
    return all(d<-1e-12 if k==risk else d>1e-12 for (_,k),d in diff.items())


def old_dependency(r):
    name,group = r['name'],r['group']
    if group in ('单边','骨干 LONG','骨干 L20','骨干 S10'):
        return '单边'
    if group in ('各半组合','骨干 LS50'):
        return '固定各半'
    if group in ('仓位控制','对照','混合改造') or '旧三头' in name or '固定旧方向' in r['note']:
        return '旧头'
    if name.startswith('精排重训 · ') and name.endswith(('_NO','_OO')):
        return '旧头'
    if name.startswith('精排重训 · ') and name.endswith(('_NN','NATIVE')):
        return '另训方向'
    if 'T2 自训单头' in name or name.startswith('BCE 48 维'):
        return '另训方向'
    if name in ('原 P6 多头尾损','原 P6 尾损＋缓冲','原 P6 仅缓冲','融合调权＋分侧留现','融合调权＋统一留现'):
        return '旧头'
    return '见原批次'


SHORT_NAMES = dict(BUDGET='B0 调权 + 空头分歧限额',HALVES='B0 调权 + 空头名单各半')
JOINT_NAMES = dict(JOINT='分歧限额 + 重估对冲',LINK='分歧限额 + 原比例对冲')
STRESS_NAMES = dict(COVER='持有期压力 · 尾损调权',REAL_COVER='持有期压力 · 可加调权',
                    BOUND_COVER='持有期压力 · 保守对冲',CASH='持有期压力 · 只留现金')
STRESS_NAMES.update({'MATCH_'+k:'事后同仓 · '+v for k,v in STRESS_NAMES.copy().items()})


EQUITY_NAMES = dict(GUARD='权益保护 · 反向配仓',RESERVE='权益保护 · 同净留现')
EQUITY_NAMES.update({'MATCH_'+k:'事后同仓 · '+v for k,v in EQUITY_NAMES.copy().items()})


REGRET_NAMES = dict(REGRET='机会损失 · 原空篮',REGRET_B='机会损失 · 限额空篮',
                    FREE='机会损失 · 独立方向',MEAN_B='平均估值 · 限额空篮')
REGRET_NAMES.update({'MATCH_'+k:'事后同仓 · '+v for k,v in REGRET_NAMES.copy().items()})


DOWNSIDE_NAMES = dict(DOWNSIDE='下行异常 · 直接保护',TREND='下行异常 · 慢趋势确认',CASH='下行异常 · 同净留现')
DOWNSIDE_NAMES.update({'MATCH_'+k:'事后同仓 · '+v for k,v in DOWNSIDE_NAMES.copy().items()})
PANEL_NAMES = dict(PANEL='分年估值 · 最坏删年',CONSENSUS='分年估值 · 双重确认',AVERAGE='分年估值 · 年均',
                   POOL='分年估值 · 全期删年',ONLY_YEAR='短期保护 · 只看年际敏感度')
PANEL_NAMES.update({'MATCH_'+k:'事后同仓 · '+v for k,v in PANEL_NAMES.copy().items()})


NET_NAMES = dict(NET='净敞口 · 取消常规保护',CLEAN='下行异常 · 取消常规保护',SCALED='净敞口 · 保留常规保护')
NET_NAMES.update({'MATCH_'+k:'事后同仓 · '+v for k,v in NET_NAMES.copy().items()})
RISK_NAMES = {k:v for k,v in {**NET_NAMES,**DOWNSIDE_NAMES}.items() if k in ('TREND','SCALED','NET','CLEAN')}


ROTATION_NAMES = {f'{k}_{r}_{w}':f'{a} {b} · {c}' for k,a in [('E','epoch'),('S','seed'),('H','两层')]
                  for r,b in [('WIN','轮换'),('RANK','调权')]
                  for w,c in [('W1','近一周'),('W4','近四周'),('W5','近五周'),('M1','上个自然月')]}


HEAD_ROTATION = {f'{k}_{r}_{w}':f'方向{a} · {b} · {c}' for k,a in [('LOG','择边'),('MIX','分仓')]
                 for r,b in [('WIN','择优'),('RANK','调权')]
                 for w,c in [('W1','近一周'),('W4','近四周'),('W5','近五周'),('M1','上个自然月')]}
HEAD_ROTATION['UNIFORM'] = '方向分仓 · 等票'
ANGULAR_NAMES = dict(EDGE='分腿角度 · 收益差',HIT='分腿角度 · 胜负',DUAL='分腿角度 · 分歧对半')
ANGULAR_NAMES.update({'MATCH_'+k:'事后同仓 · '+v for k,v in ANGULAR_NAMES.copy().items()})
BRIER_NAMES = dict(RATIO='概率平方差 · 标准化线性',RESID='概率平方差 · 残差层')
RELEASE_NAMES = dict(WEEK='五日解除 · 短窗',BOTH='五日解除 · 双窗',RELATIVE='五日解除 · 相对亏损')
REPEATED_NAMES = dict(REPEAT='持续下行 · 去单日',LAYERED='持续下行 · 保留常规保护')
ONLINE_NAMES = {k:'逐步投票 · '+v for k,v in dict(AVG='全体等权',PREFIX='已知全段',
                W1='近一周',W4='近四周',W5='近五周',M1='上个自然月').items()}
PORTFOLIO_NAMES = dict(XJOINT='新头 · 分歧限额与重估',XTREND='新头 · 慢趋势确认',XVOTE='新头 · 分歧调节保护')
MARGIN_NAMES = dict(LINE='胜负分差 · 逐股线性',CURVE='胜负分差 · 完整残差层')
MATCHED_NAMES = dict(SQUARE='原样本 · 平方分差',ROOT='原样本 · 有界分差',PROB='原样本 · 概率平方差')
STABILITY_NAMES = dict(SHARE='删股分仓 · 支持比例',MOVE='删股分仓 · 减少换向',LIMIT='删股分仓 · 限额',MAJ='删股分仓 · 多数方向')
COLOSS_NAMES = dict(LONG='下行贡献 · 仅多侧',SHORT='下行贡献 · 仅空侧',BOTH='下行贡献 · 双侧',TAIL_SHORT='下行贡献 · 尾损多与调权空')
SEED_NAMES = dict(MEAN='39 组 · 平均分差',MAJ='39 组 · 多数票',SHARE='39 组 · 按票分仓')
CROSS_NAMES = dict(CROSS_BCE='九组交叉 · BCE',CROSS_ALT='九组交叉 · 原样本新头')
VOTE_GUARD_NAMES = dict(EQUAL='投票保护 · 全体等权',W5='投票保护 · 近五周',M1='投票保护 · 上个自然月',W4='投票保护 · 近四周',W1='投票保护 · 近一周')
PATH_GUARD_NAMES = dict(WEEK='未收复跌幅 · 五日',MONTH='未收复跌幅 · 二十日',BOTH='未收复跌幅 · 共同触发')
SYNC_NAMES = dict(XBOTH='ROOT · 双窗异常',XSYNC='ROOT · 双窗解除')
PLAIN_NAMES = dict(PULSE='简化保护 · 双窗复刻',DEPTH='简化保护 · 仅未收复跌幅',UNION='简化保护 · 取较大值',SPLIT='简化保护 · 两者各半')
JACK_NAMES = dict(JACK='简化保护 · 单股敏感周')
ROOT_STEP_NAMES = {k:'ROOT 三百票 · '+v for k,v in dict(FLAT='等权',W1='近一周',W4='近四周',W5='近五周',M1='上个自然月').items()}
MANY_NAMES = dict(MEAN100='ROOT 集成 · 末步 39 组',MEANSEL='ROOT 集成 · 选步 39 组',FINAL3='ROOT 集成 · 原始三头末步')
ROOT_CROSS_NAMES = dict(CROSS_ROOT='ROOT · 九项等权')
RANGE_NAMES = dict(RANGE='保护区间 · 票数等权',R1='保护区间 · 近一周',R4='保护区间 · 近四周',
                   R5='保护区间 · 近五周',RM='保护区间 · 上个自然月')
CONVEX_NAMES = dict(CVROOT='凸方向头 · ROOT',CVLINE='凸方向头 · 平方')
AVG_NAMES = dict(AVGD='参数均值 · 等权两腿',AVGS='参数均值 · SPLIT')
PROXY_NAMES = dict(LEGPAIR='方向输入 · 交易两侧',LEGL='方向输入 · 只换多侧',LEGS='方向输入 · 只换空侧',
                   UNITPAIR='方向输入 · 两侧单位权重',BROADPAIR='方向输入 · 全市场均值')
SHORT_EPOCH_NAMES = {f'PE{layer}_{w}':f'空侧{label} · {span}' for layer,label in [('H','两层票'),('E','逐轮票')]
                    for w,span in [('W1','近一周'),('W4','近四周'),('W5','近五周'),('M1','上个自然月')]}
CLEAR_NAMES = dict(CLEAR='日线可加 · 单空侧',CLEAR2='日线可加 · 双空侧')
BUFFER_NAMES = dict(ONBOOK='多头记忆 · 上周计划',FRESH='多头记忆 · 无记忆')
DELAY_NAMES = dict(DELAY='三步 · 推迟换边',HALFSTEP='三步 · 只换一半',FDELAY='全票 · 推迟换边',FHALFSTEP='全票 · 只换一半')
ANNUAL_NAMES = dict(PROXYROLL='逐年重训 · 旧代理',LEGROLL='逐年重训 · 等权交易腿')
LINK_NAMES = dict(LINK='共同训练周 · 胜负均值',ALIGN='共同训练周 · 换用交易胜负')
FLOW_NAMES = dict(FLOWSP='单空侧 · 成交额与各半',FLOWPU='单空侧 · 成交额与双窗',PULSE6='单空侧 · 等权与双窗')
LITE_NAMES = dict(PLAIN6='简化保护 · 只用 P6 空侧')
POOL_NAMES = {k:'39 组分仓 · '+v for k,v in dict(POOL39='等权',P1='近一周',P4='近四周',P5='近五周',PM='上个自然月').items()}
CASH_NAMES = dict(SINGLE='同净方向 · 单侧留现',PAIRSAFE='同净方向 · 条件配对')
WALK_NAMES = dict(WALKB='逐周选步 · BCE',WALKR='逐周选步 · ROOT',WALKS='逐周选步 · SPLIT')
PAIR_NAMES = dict(SIGN20='交易名单 · 方向胜负',SIZE20='交易名单 · 机会大小')
ROOT_STUDIES = dict(clear_legs=CLEAR_NAMES,input_proxy=PROXY_NAMES,epoch_short=SHORT_EPOCH_NAMES,buffer_long=BUFFER_NAMES,sign_delay=DELAY_NAMES,annual_root=ANNUAL_NAMES,path_average=AVG_NAMES,label_link=LINK_NAMES,liquid_six=FLOW_NAMES,direct_legs=PAIR_NAMES,cash_cover=CASH_NAMES,walk_head=WALK_NAMES,lite_guard=LITE_NAMES,fresh_pool=POOL_NAMES,range_vote=RANGE_NAMES,convex_head=CONVEX_NAMES,root_steps=ROOT_STEP_NAMES,many_root=MANY_NAMES,root_cross=ROOT_CROSS_NAMES,fragile_root=JACK_NAMES)
for names in (*ROOT_STUDIES.values(),SYNC_NAMES,PLAIN_NAMES,PATH_GUARD_NAMES,VOTE_GUARD_NAMES,CROSS_NAMES,SEED_NAMES,BRIER_NAMES,RELEASE_NAMES,REPEATED_NAMES,ONLINE_NAMES,PORTFOLIO_NAMES,MARGIN_NAMES,MATCHED_NAMES,STABILITY_NAMES):
    names.update({'MATCH_'+k:'事后同仓 · '+v for k,v in names.copy().items()})
PORTFOLIO_NAMES.update(XTAIL='新头 · 原名单尾损调权',XBUDGET='新头 · 空头分歧限额')
TILT_NAMES = {f'{k}_{w}':f'名单内{a} · {b}' for k,a in [('FOLLOW','追随'),('REVERSE','逆向')]
              for w,b in [('W1','近一周'),('W4','近四周'),('W5','近五周'),('M1','上个自然月')]}
NEXT_NAMES = dict(PLAN='两步配置 · 续持估值',SWITCH='两步配置 · 全额切换',RETURN='两步配置 · 下期全多',NOW='分年估值 · 年均')
NEXT_NAMES.update({'MATCH_'+k:'事后同仓 · 两步配置 '+k for k in NEXT_NAMES.copy()})
BASKET_LABELS = dict(BASE='原混合',TAIL='尾损调权',T2='只换空侧',TAIL_T2='调权换空',P6_CHECK='P6 双腿')
BCE_NAMES = {f'{k}__{r}':f'择时复核 · {a} · {b}' for k,a in BASKET_LABELS.items()
             for r,b in dict(LAG1='迟一周',LAG5='迟五周',LONG='始终多',SHORT='始终空',HALF='各半',
                             RATE='历史频率',YEAR='年内同额').items()}
BCE_NAMES['P6_CHECK'] = '择时复核 · P6 双腿 · 原方向'
BCE_NAMES.update({'BASE__'+k:'择时复核 · 原混合 · '+v for k,v in dict(S42='单头 42',S43='单头 43',S44='单头 44',
                  NO42='去掉 42',NO43='去掉 43',NO44='去掉 44',FLIP='反向',VOTE='多数票').items()})


def bce_group(k):
    name = k.split('__')[-1]
    return dict(YEAR='事后参照',LONG='单边',SHORT='单边',HALF='固定各半').get(name,'旧头'),'择时对照'


def stamp(tag):
    return ('20261214_' if tag in ('risk_rebuild','member_rotation','bce_timing','next_value','head_rotation','angular_head','brier_switch','member_tilt','risk_release','repeated_loss','online_steps','brier_portfolio','linear_margin','matched_loss','roster_stability','matched_portfolio','candidate_extension','close_ledger','downside_contribution','paired_heads','seed_cross','vote_guard','path_guard','sync_guard','plain_guard','dual_extension','dual_close','plain_extension','plain_close','jack_extension','jack_close','root_steps','many_root','root_cross','fragile_root','range_vote','range_extension','range_close','convex_head','lite_guard','fresh_pool','cash_cover','walk_head','direct_legs','clear_legs','epoch_short','input_proxy','buffer_long','sign_delay','annual_root','path_average','label_link','liquid_six','lite_extension','lite_close','flow_extension','flow_close') else '20261213_')+tag


REBUILT_NAMES = dict(**{k:FACTOR[k] for k in ('BASE','TAIL','T2','TAIL_T2','QUORUM')},
                     **SHORT_NAMES,**JOINT_NAMES,BOUND='保守对冲 · 逐股定仓')


CONTINUOUS = dict(policy_rebuild=302,risk_rebuild=302,candidate_extension=302,close_ledger=303,
                  dual_extension=302,dual_close=303,plain_extension=302,plain_close=303,jack_extension=302,jack_close=303,
                  range_extension=302,range_close=303,lite_extension=302,lite_close=303,flow_extension=302,flow_close=303)
SUPPLEMENT = dict(dual_extension=SYNC_NAMES,dual_close=SYNC_NAMES,plain_extension=PLAIN_NAMES,plain_close=PLAIN_NAMES,
                  jack_extension=JACK_NAMES,jack_close=JACK_NAMES,range_extension=RANGE_NAMES,range_close=RANGE_NAMES,
                  lite_extension=LITE_NAMES,lite_close=LITE_NAMES,flow_extension=FLOW_NAMES,flow_close=FLOW_NAMES)
EXTEND_NAMES = {**REBUILT_NAMES,**RISK_NAMES,**MATCHED_NAMES,**PORTFOLIO_NAMES}


def extended_group(arm):
    if arm in MATCHED_NAMES or arm in PORTFOLIO_NAMES:
        return '无旧头','新头组合' if arm in PORTFOLIO_NAMES else '独立择向'
    if arm=='BASE':
        return '旧头','对照'
    return ('旧头限额' if arm in ('QUORUM','JOINT','TREND','SCALED') else '旧头'),'混合改造'


def overlay(records):
    """Attach additional risk fields only to the same account, dates and weekly endpoints."""
    daily_dates = {}
    tape_clock = {}
    extra = dict(BOUND='保守对冲 · 逐股定仓',REAL='可加调权 · 收益与下行',TRACE='可加调权 · 尾损蒸馏',
                 BLEND='条件收益差 · 四分之一混合',ENCODED='市场状态 · 旧股票表示')
    studies = [('daily_marks',FACTOR),('paired_risk',FACTOR),('candidate_paths',extra),
               ('stress_budget',STRESS_NAMES),('joint_budget',{**SHORT_NAMES,**JOINT_NAMES}),
               ('equity_guard',EQUITY_NAMES),('policy_rebuild',REBUILT_NAMES),
               ('regret_hedge',REGRET_NAMES),('downside_guard',DOWNSIDE_NAMES),('year_panel',PANEL_NAMES),
               ('net_exposure',NET_NAMES),('risk_rebuild',RISK_NAMES),('member_rotation',ROTATION_NAMES),
               ('bce_timing',BCE_NAMES),('next_value',NEXT_NAMES),('head_rotation',HEAD_ROTATION),
               ('angular_head',ANGULAR_NAMES),('brier_switch',BRIER_NAMES),('risk_release',RELEASE_NAMES),
               ('member_tilt',TILT_NAMES),('repeated_loss',REPEATED_NAMES),('online_steps',ONLINE_NAMES),
               ('brier_portfolio',PORTFOLIO_NAMES),('linear_margin',MARGIN_NAMES),
               ('matched_loss',MATCHED_NAMES),('roster_stability',STABILITY_NAMES),
               ('matched_portfolio',PORTFOLIO_NAMES),('candidate_extension',EXTEND_NAMES),('close_ledger',EXTEND_NAMES),
               ('downside_contribution',COLOSS_NAMES),('paired_heads',SEED_NAMES),('seed_cross',CROSS_NAMES),
               ('vote_guard',VOTE_GUARD_NAMES),('path_guard',PATH_GUARD_NAMES),('sync_guard',SYNC_NAMES),('plain_guard',PLAIN_NAMES),
               *ROOT_STUDIES.items(),*SUPPLEMENT.items()]
    for tag,mapping in studies:
        folder = EVIDENCE/stamp(tag)
        url = f'research_{stamp(tag)}_results.md'
        if not (folder/'archive.json').is_file() or not (DOC/url).is_file():
            continue
        hashes = read(folder/'archive.json')
        summary = read(locked(folder,'summary.json',hashes['summary.json']))
        for row in summary.get('paths',[]):
            arm = row['arm']
            if arm not in mapping:
                continue
            n = row['weeks']
            if tag in CONTINUOUS and n!=CONTINUOUS[tag]:
                continue
            item = records[mapping[arm],n]
            v = item['v'][str(row['fee'])]
            if row['stress']:
                v['adverse_mark'] = row['dd']
                continue
            assert (row['phase'],row['period'],n) in [('validation','all',153),('test','all',295),('test','early',255),('continuous','all',302),('continuous','all',303)]
            np.testing.assert_allclose(v['dd'],row['week_dd'],atol=1e-10,rtol=0)
            assert row['dd']+1e-10>=row['week_dd']
            f = f"{row['phase']}_{arm}_{row['fee']}.csv"
            d = pd.read_csv(locked(folder,f,hashes[f]),usecols=['time','date','nav','node'])
            if n==255:
                d = d[d.date<'2026-01-01']
            identity = (d.date.tolist(),d.time.tolist(),d.node.tolist())
            if n not in tape_clock:
                stamp_series = pd.to_datetime(d.time)
                assert stamp_series.is_monotonic_increasing and stamp_series.is_unique and d.node.iloc[0]=='start'
                daily_dates[str(n)] = stamp_series.dt.strftime('%Y-%m-%d %H:%M').tolist()[1:]
                tape_clock[n] = identity
            assert tape_clock[n]==identity
            path = d.nav.to_numpy(float)
            assert d.nav.iloc[0]==1. and (path>0).all()
            np.testing.assert_allclose(d[d.node.eq('week')].nav,np.cumprod(1+np.array(v['net'])),atol=1e-8,rtol=0)
            np.testing.assert_allclose(1-np.min(path/np.maximum.accumulate(path)),row['dd'],atol=1e-10,rtol=0)
            v.update(mark=row['dd'],close_dd=row['close_dd'],peak=row['peak'],trough=row['trough'],
                     recovery=row['recovery'],mark_url=url,mark_net=np.round(path[1:]/path[:-1]-1.,12).tolist())
        for row in summary.get('intervals',[]):
            if row['length']!=8 or row['base']!='BASE' or row['arm'] not in mapping:
                continue
            n = CONTINUOUS[tag] if row['phase']=='continuous' else (153 if row['phase']=='validation' else 295)
            name,fee = mapping[row['arm']],str(row['fee'])
            v = records[name,n]['v'][fee]
            ref = records[BASE,n]['v'][fee]
            band = {}
            for k,field,scale in [('cagr','annual_pp',100),('bp','bp',1),('sharpe','sharpe',1),('dd','dd_saved_pp',-100),
                                   ('mark','mark_saved_pp',-100)]:
                if field not in row:
                    continue
                np.testing.assert_allclose((v[k]-ref[k])*scale,row[field],atol=1e-9,rtol=0)
                band[k] = [row[field+'_lower'],row[field+'_upper']]
            np.testing.assert_allclose(band['bp'],v['ci'],atol=1e-9,rtol=0)
            v.update(band=band,joint=row['joint'],joint_daily=row.get('joint_daily'),band_url=url)
    return daily_dates


def assemble():
    records,dates = {},{}
    def add(name,n,fee,values,group,dependency,source,arm,url,override=False):
        key = (name,int(n))
        if key in records and str(fee) in records[key]['v']:
            old = records[key]['v'][str(fee)]
            if not override:
                raise ValueError(key)
            for k in ('cagr','bp','sharpe','dd','turn','compound'):
                if values.get(k) is not None and old.get(k) is not None:
                    np.testing.assert_allclose(values[k],old[k],rtol=0,atol=1e-8,err_msg=str(key)+k)
            values = {**old,**{k:v for k,v in values.items() if v is not None}}
        record = records.setdefault(key,dict(name=name,n=int(n),v={}))
        record.update(group=group,dependency=dependency,source=source,arm=arm,url=url)
        record['v'][str(fee)] = values

    old = EVIDENCE/'20261212_baseline_review'
    p = locked(old,'comparison.csv','2ab9531e831156ab0939cc2c6b63c5a16449d171cdcebec73c421778e6210b0d')
    old_accounts = {r['name']:r for r in read(locked(old,'accounts.json',
             '511f014a92f09376e49811b9513a5b28f2ff7e80696acb91cd680c2c42d330cf'))}
    with p.open(encoding='utf-8-sig') as f:
        for r in list(csv.reader(f))[1:]:
            data = dict(zip(('cagr','bp','sharpe','dd','compound','turn'),
                            [float(x) if x else None for x in r[5:11]]))
            if r[13]:
                data['trim'] = dict(zip(('1','3','5','10'),json.loads(r[13])[1:]))
            name,group = r[:2]
            dependency = old_dependency(old_accounts[name])
            add(name,r[3],int(r[4]),data,group,dependency,r[18],r[17],'baseline_review_20261212.html')

    first = EVIDENCE/'20261213_hybrid_oof'
    original = pd.read_csv(locked(first,'weekly.csv',
        '416be6300743f37253aae5d6208ddb1f0c2a316719532ae6187cb54b91904c6c'),parse_dates=['date'])
    for r in read(locked(first,'summary.json',
            'da3813fbd69ceda10c01bdde572663f90a9ef4e35dca13eb26139aaed9eb3385'))['results']:
        k = r['arm']
        if r['year'] or k not in FIRST:
            continue
        v = dict(cagr=r['cagr'],bp=r['weekly_bps'],dd=r['max_drawdown'],sharpe=r['sharpe'],
                 turn=r['mean_turnover'],ci=r['ci'],trim={'10':r['trim_best10']},compound=r['cumulative'])
        v = ledger(original[(original.arm==k)&(original.fee==r['fee'])],153,v,dates)
        dep = {'half':'固定各半','long_only':'单边','frequency':'固定配比'}.get(k,'无旧头')
        add(FIRST[k],153,r['fee'],v,'独立择向',dep,'hybrid-oof-v1',k,'hybrid_independent_20261213.html')

    def study(tag,mapping,prefix='',description=None):
        folder = EVIDENCE/stamp(tag)
        manifest = read(folder/'archive.json')
        for f in ('summary.json',prefix+'weekly.csv'):
            assert hashlib.sha256((folder/f).read_bytes()).hexdigest()==manifest[f]
        summary = read(folder/'summary.json')
        df = pd.read_csv(folder/(prefix+'weekly.csv'),parse_dates=['date'])
        for r in summary[prefix+'metrics']:
            arm = r['arm']
            if arm not in mapping or not (r['period']=='all' or (r['period']=='early' and r['weeks']==255)):
                continue
            name = mapping[arm]
            n,fee = r['weeks'],r['fee']
            if tag in CONTINUOUS and n!=CONTINUOUS[tag]:
                continue
            g = df[(df.arm==arm)&(df.fee==fee)].iloc[:n]
            v = ledger(g,n,info(r),dates)
            if description is None:
                dep = '旧头限额' if arm.startswith('Q') else '旧头'
                group = '对照' if arm=='BASE' else '混合改造'
            else:
                dep,group = description(arm)
            url = 'research_20261214_matched_portfolio_corrected_results.md' if tag=='matched_portfolio' else f'research_{stamp(tag)}_results.md'
            add(name,n,fee,v,group,dep,tag.replace('_','-')+'-v1',arm,url,override=True)
            if n==303:
                assert CONTINUOUS[tag]==303 and g.date.iloc[-1]==pd.Timestamp('2026-12-04')
                for length in (1,8):
                    row, = [a for a in summary['added'+str(length)] if a['fee']==fee and a['arm']==arm]
                    short = ledger(g.iloc[-length:],length,info(row),dates if length==8 else {})
                    if length==1:
                        latest = short['compound']
                    else:
                        short['last_dec04'] = latest
                        late = tag in ('lite_close','flow_close')
                        short['dec04_lock'] = '退出开盘后封存' if late else '入场后、退出开盘前封存'
                        records[name,303]['v'][str(fee)]['dec04_lock'] = short['dec04_lock']
                        add(name,8,fee,short,group,dep,tag.replace('_','-')+'-v1',arm,url)
                        records[name,303]['v'][str(fee)].update(last_dec04=latest,extra_8=short['compound'])
            if n==301:
                add(name,6,fee,ledger(g.iloc[-6:],6,{},dates),group,dep,tag.replace('_','-')+'-v1',arm,url,override=True)
            if n==302:
                if arm=='QUORUM' or CONTINUOUS.get(tag)==302:
                    add(name,301,fee,ledger(g.iloc[:301],301,{},dates),group,dep,tag.replace('_','-')+'-v1',arm,url,override=True)
                for length in (1,6,7):
                    sample = g.iloc[295:301] if length==6 else g.iloc[-length:]
                    row, = [a for a in summary['added'+str(length)] if a['fee']==fee and a['arm']==arm]
                    short = ledger(sample,length,info(row),dates)
                    add(name,length,fee,short,group,dep,tag.replace('_','-')+'-v1',arm,url,override=True)

    study('scenario_budget',SCENARIO,description=lambda k:('事后参照' if k=='MATCH' else '无旧头','独立择向'))
    study('horizon_mandate',MANDATE,description=lambda k:('旧头限额','混合改造') if k in ('STATIC','CORE','CORE_EQUAL') else ('无旧头','独立择向'))
    for prefix in ('validation_','test_'):
        study('sleeve_factorial',FACTOR,prefix)
    if (EVIDENCE/'20261213_tail_t2_extension/archive.json').exists():
        study('tail_t2_extension',FACTOR)
    cash = dict(CONFLICT_VOL='冲突时按波动留现',CONFLICT_HALF='冲突时留现一半',ALWAYS_VOL='全程波动约束')
    cash.update({'MATCH_'+k:'事后同仓 · '+v for k,v in cash.copy().items()})
    study('conflict_cash',cash,'validation_',lambda k:('事后参照' if k.startswith('MATCH_') else '旧头限额','混合改造'))
    daily = dict(HOLD='日线估值 · 延续',LONG='日线估值 · 默认多',DIRECT='日线估值 · 无误差带',
                 MARKET='日线估值 · 只用指数',NO_FEE='日线估值 · 去费用项',FIXED='调权名单固定各半')
    study('daily_edge',daily,'validation_',lambda k:('无旧头' if k!='FIXED' else '固定各半','独立择向'))
    if (EVIDENCE/'20261213_december_book/archive.json').is_file() and (DOC/'research_20261213_december_book_results.md').exists():
        study('december_book',FACTOR)
    def optional(tag,mapping,explain):
        folder = EVIDENCE/stamp(tag)
        if not (folder/'archive.json').is_file() or not (DOC/f'research_{stamp(tag)}_results.md').is_file():
            return
        summary = read(folder/'summary.json')
        for pref in ('validation_','test_'):
            if pref+'metrics' not in summary:
                continue
            arms = {v['arm'] for v in summary[pref+'metrics']}-{'BASE','TAIL'}
            assert arms<=set(mapping), (tag,arms-set(mapping))
            study(tag,{k:v for k,v in mapping.items() if v},pref,explain)
    optional('market_state',dict(VISIBLE='市场状态 · 价量',BLEND='市场状态 · 价量与表示',
        ENCODED='市场状态 · 旧股票表示',NOCOST='市场状态 · 去切换费',
        NOSTOCK='市场状态 · 去名单',FIXED='市场状态 · 固定各半'),
        lambda k:('无旧头' if k!='FIXED' else '固定各半','独立择向'))
    optional('additive_weights',dict(REAL='可加调权 · 收益与下行',TRACE='可加调权 · 尾损蒸馏',
        RESET='尾损调权 · 多头再入',REAL_FREE='可加调权 · 无换手惩罚'),lambda k:('旧头','混合改造'))
    optional('mean_policy',dict(UTILITY='条件收益差 · 跨年风险',STEP='条件收益差 · 净成本二选一',
        RAW='条件收益差 · 直接择向',HALF='条件收益差 · 各半',BLEND='条件收益差 · 四分之一混合'),
        lambda k:('旧头限额','混合改造') if k=='BLEND' else ('固定各半' if k=='HALF' else '无旧头','独立择向'))
    optional('net_hedge',dict(BOUND='保守对冲 · 逐股定仓',LIMIT='保守对冲 · 二档',
        COSTLESS='保守对冲 · 去费用',RISKLESS='保守对冲 · 去风险',EQUAL_EST='保守对冲 · 等权估价',
        MATCH='保守对冲 · 事后同敞口',OLD_CAP=None),
        lambda k:('事后参照' if k=='MATCH' else '旧头限额','混合改造'))
    optional('direct_policy',dict(CDAR='直接配置 · 回撤损失',SIGN='直接配置 · 全额切换',
        EQUAL='直接配置 · 等权名单',NO_DD='直接配置 · 不惩罚回撤',NO_TRADE='直接配置 · 不计交易费',
        STATIC='直接配置 · 固定训练均值',HALF='直接配置 · 各半'),
        lambda k:('固定各半' if k=='HALF' else '无旧头','独立择向'))
    optional('short_disagreement',dict(**SHORT_NAMES,TAIL_T2=None),lambda k:('旧头','混合改造'))
    optional('stress_budget',dict(**STRESS_NAMES,REAL=None,BOUND=None),
             lambda k:('事后参照' if k.startswith('MATCH_') else '旧头限额','混合改造'))
    optional('joint_budget',dict(**JOINT_NAMES,BOUND=None,BUDGET=None,HALVES=None),
             lambda k:('旧头限额','混合改造'))
    optional('equity_guard',dict(**EQUITY_NAMES,BOUND=None),
             lambda k:('事后参照' if k.startswith('MATCH_') else '旧头限额','混合改造'))
    optional('analogue_policy',dict(VISIBLE='相似周 · 可见价量',MIX='相似周 · 双通道',
             VECTOR='相似周 · 冻结个股表示',SWITCH='相似周 · 双通道切换',PRIOR='相似周 · 训练等权',
             NO_FEE='相似周 · 去预估交易费',EQUAL='相似周 · 多侧等权'),lambda k:('无旧头','独立择向'))
    optional('return_guard',dict(ROUND='短期保护 · 往返预算',CASH='短期保护 · 留现',
             ONLY_COST='短期保护 · 只计往返',ONLY_YEAR='短期保护 · 只看年际敏感度',
             LONG='短期保护 · 全多参照',MATCH_ROUND='事后同仓 · 往返预算',MATCH_CASH='事后同仓 · 短期留现',
             VISIBLE=None),lambda k:('事后参照' if k.startswith('MATCH_') else '单边' if k=='LONG' else '无旧头','独立择向'))
    if (EVIDENCE/'20261213_policy_rebuild/archive.json').is_file() and (DOC/'research_20261213_policy_rebuild_results.md').is_file():
        study('policy_rebuild',{k:v for k,v in REBUILT_NAMES.items() if k not in FACTOR},'continuous_',
              lambda k:('旧头限额' if k in ('BOUND','JOINT','LINK') else '旧头','混合改造'))
    optional('matched_value',dict(OO='同窗估值 · 旧名单旧监督',ON='同窗估值 · 旧名单新监督',
             NO='同窗估值 · 新名单旧监督',NN='同窗估值 · 新名单新监督',
             FULL='同窗估值 · 全部滚动周',BINARY='同窗估值 · 全额切换'),lambda k:('无旧头','独立择向'))
    optional('regret_hedge',dict(**REGRET_NAMES,BOUND=None,BUDGET=None,JOINT=None),
             lambda k:('事后参照' if k.startswith('MATCH_') else '无旧头' if k=='FREE' else '旧头限额',
                       '独立择向' if k.endswith('FREE') else '混合改造'))
    optional('downside_guard',dict(**DOWNSIDE_NAMES,BOUND=None,BUDGET=None,JOINT=None),
             lambda k:('事后参照' if k.startswith('MATCH_') else '旧头限额','混合改造'))
    optional('year_panel',{**PANEL_NAMES,'BOUND':None,'ONLY_YEAR':None},
             lambda k:('事后参照' if k.startswith('MATCH_') else '无旧头','独立择向'))
    optional('net_exposure',dict(**NET_NAMES,BOUND=None,BUDGET=None,JOINT=None,TREND=None),
             lambda k:('事后参照' if k.startswith('MATCH_') else '旧头限额','混合改造'))
    if (EVIDENCE/stamp('risk_rebuild')/'archive.json').exists() and (DOC/'research_20261214_risk_rebuild_results.md').exists():
        study('risk_rebuild',RISK_NAMES,'continuous_',lambda k:('旧头限额','混合改造'))
    optional('head_rotation',HEAD_ROTATION,lambda k:('旧头','模型轮换'))
    optional('angular_head',{**ANGULAR_NAMES,'BOUND':None},
             lambda k:('事后参照' if k.startswith('MATCH_') else '无旧头','独立择向'))
    optional('brier_switch',BRIER_NAMES,
             lambda k:('事后参照' if k.startswith('MATCH_') else '无旧头','独立择向'))
    optional('brier_portfolio',dict(**PORTFOLIO_NAMES,BUDGET=None,JOINT=None,TREND=None,RATIO=None,RESID=None),
             lambda k:('事后参照' if k.startswith('MATCH_') else '无旧头','新头组合'))
    optional('linear_margin',MARGIN_NAMES,
             lambda k:('事后参照' if k.startswith('MATCH_') else '无旧头','独立择向'))
    for name,labels in [('matched_loss',MATCHED_NAMES),('roster_stability',STABILITY_NAMES)]:
        optional(name,labels,lambda k:('事后参照' if k.startswith('MATCH_') else '无旧头','独立择向'))
    optional('online_steps',ONLINE_NAMES,
             lambda k:('事后参照' if k.startswith('MATCH_') else '无旧头','逐步调权'))
    optional('repeated_loss',dict(**REPEATED_NAMES,BUDGET=None,JOINT=None,TREND=None,NET=None,SCALED=None),
             lambda k:('事后参照' if k.startswith('MATCH_') else '旧头限额','混合改造'))
    optional('risk_release',dict(**RELEASE_NAMES,BUDGET=None,JOINT=None,TREND=None,NET=None,SCALED=None),
             lambda k:('事后参照' if k.startswith('MATCH_') else '旧头限额','混合改造'))
    optional('downside_contribution',COLOSS_NAMES,lambda k:('旧头','下行贡献'))
    optional('paired_heads',SEED_NAMES,lambda k:('事后参照' if k.startswith('MATCH_') else '无旧头','独立择向'))
    optional('seed_cross',CROSS_NAMES,lambda k:('事后参照' if k.startswith('MATCH_') else ('旧头' if k=='CROSS_BCE' else '无旧头'),'独立择向' if k.endswith('ALT') else '模型配对'))
    for tag,labels in [('vote_guard',VOTE_GUARD_NAMES),('path_guard',PATH_GUARD_NAMES),('sync_guard',SYNC_NAMES),('plain_guard',PLAIN_NAMES)]:
        optional(tag,dict(**labels,ROOT=None,XJOINT=None,XTREND=None,XVOTE=None,XBUDGET=None,MONTH=None) if tag=='plain_guard' else dict(**labels,ROOT=None,XJOINT=None,XTREND=None,XVOTE=None),
                 lambda k:('事后参照' if k.startswith('MATCH_') else '无旧头','独立保护'))
    for tag,labels in ROOT_STUDIES.items():
        category = dict(clear_legs='日线可加',input_proxy='方向输入',epoch_short='逐轮空头',buffer_long='多头记忆',sign_delay='独立择向',annual_root='独立择向',path_average='逐步调权',label_link='独立择向',liquid_six='单空侧调权',direct_legs='独立择向',cash_cover='独立保护',walk_head='逐周选步',lite_guard='独立保护',fresh_pool='逐步调权',range_vote='逐步调权',convex_head='独立择向',root_steps='逐步调权',root_cross='模型配对',many_root='模型配对',fragile_root='独立保护')[tag]
        extra = dict(PULSE=None,PLAIN6=None) if tag=='liquid_six' else dict(FLOWSP=None) if tag=='clear_legs' else dict(PLAIN6=None) if tag=='epoch_short' else dict(FLAT=None) if tag in ('path_average','label_link','sign_delay','annual_root') else {}
        optional(tag,dict(**labels,ROOT=None,XBUDGET=None,SPLIT=None,**extra),
                 lambda k,cat=category:('事后参照' if k.startswith('MATCH_') else ('旧头' if k=='WALKB' else '无旧头'),cat))
    optional('member_tilt',TILT_NAMES,lambda k:('旧头','名单内调权'))
    optional('member_rotation',ROTATION_NAMES,lambda k:('旧头','模型轮换'))
    optional('bce_timing',dict(**BCE_NAMES,T2=None,TAIL_T2=None),bce_group)
    optional('next_value',{**NEXT_NAMES,'NOW':None,'BOUND':None},
             lambda k:('事后参照' if k.startswith('MATCH_') else '无旧头','独立择向'))
    optional('matched_portfolio',dict(**PORTFOLIO_NAMES,BUDGET=None,JOINT=None,TREND=None,SQUARE=None,ROOT=None,PROB=None),
             lambda k:('事后参照' if k.startswith('MATCH_') else '无旧头','新头组合'))
    for tag in ('candidate_extension','close_ledger'):
        location = EVIDENCE/stamp(tag)
        if (location/'archive.json').is_file() and (DOC/f'research_{stamp(tag)}_results.md').is_file():
            assert set(read(location/'summary.json')['spec']['arms'])<=set(EXTEND_NAMES)
            study(tag,EXTEND_NAMES,'continuous_',extended_group)
    for tag,mapping in SUPPLEMENT.items():
        location = EVIDENCE/stamp(tag)
        if (location/'archive.json').is_file() and (DOC/f'research_{stamp(tag)}_results.md').is_file():
            assert set(read(location/'summary.json')['spec']['supplement'])<=set(mapping)
            study(tag,mapping,'continuous_',lambda k:('无旧头','独立保护'))
    daily_dates = overlay(records)
    diagnostics.family(records)
    diagnostics.borrowing(records,EXTEND_NAMES)
    for case in ('plain_supply','dual_supply','jack_supply','range_supply'):
        diagnostics.borrowing(records,{**EXTEND_NAMES,**PLAIN_NAMES,**SYNC_NAMES,**JACK_NAMES,**RANGE_NAMES},case)
    diagnostics.locate_stress(records,{**EXTEND_NAMES,**PLAIN_NAMES,**SYNC_NAMES,**JACK_NAMES,**LITE_NAMES,**FLOW_NAMES})
    # Additional studies enter here once their receipts and decision logs are signed.
    for item in records.values():
        assert set(item['v'])=={'10','30'}
        item['note'] = old_accounts.get(item['name'],{}).get('note','')
        item['wins'] = dominance(item,records.get((BASE,item['n'])))
        item['wins_daily'] = dominance(item,records.get((BASE,item['n'])),'mark')
        if item['n']<=8:
            for v in item['v'].values():
                v.update(cagr=None,sharpe=None)
    for item in records.values():
        item['five'] = None if item['wins_daily'] is None or item['wins'] is None else bool(
            item['wins'] and item['wins_daily'])
        item['joint_floor'] = None
        if item['five'] is not None:
            base = records[BASE,item['n']]
            item['joint_floor'] = min((base['v'][f]['mark']-item['v'][f]['mark'])*100 for f in ('10','30'))
    # A matched allocation can be compared, but cannot be called an executable improvement.
    for item in records.values():
        inputs = [records.get((item['name'],n),{}).get('five') for n in (153,295,255)]
        item['confirmed'] = None if None in inputs or item['dependency']=='事后参照' else all(inputs)
    calendars = {str(k):[d.date().isoformat() for d in days] for k,days in dates.items()}
    return list(records.values()),calendars,daily_dates


def inventory():
    """Retain every fee row. Pair only unambiguous, matching snapshot keys."""
    folder = EVIDENCE/'20261212_baseline_review'
    p = locked(folder,'inventory.csv','060eff43511db717bad63447125ac5c25f0dcdbbe67183d349b3e1e66b4a04d5')
    with p.open(encoding='utf-8-sig') as handle:
        data = list(csv.reader(handle))[1:]
    groups = {}
    for i,r in enumerate(data,2):
        assert len(r)==13 and r[3] in ('10','30')
        suffix = '0.0835' if r[3]=='10' else '0.12'
        group = r[10].removesuffix(' · '+suffix)
        if group==suffix:
            group = ''
        key = (r[0],r[1],r[2],int(r[4]),group,r[12])
        groups.setdefault(key,{}).setdefault(r[3],[]).append((i,r))
    rows = []
    def emit(key,entries):
        v = {}
        for i,r in entries:
            v[r[3]] = dict(zip(('cagr','bp','sharpe','dd','turn'),[float(y) if y else None for y in r[5:10]]),
                            line=i,group=r[10],reference=r[11])
        refs = {r[11] for _,r in entries}
        ref = next(iter(refs)) if len(refs)==1 else '分档识别不同'
        rows.append([*key[:-1],ref,key[-1],v])
    for key,g in groups.items():
        if set(g)=={'10','30'} and len(g['10'])==len(g['30'])==1:
            emit(key,[g['10'][0],g['30'][0]])
        else:
            for chunk in g.values():
                for entry in chunk:
                    emit(key,[entry])
    lines = sorted(f['line'] for r in rows for f in r[-1].values())
    assert lines==list(range(2,len(data)+2))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    records,dates,daily_dates = assemble()
    template = (DEST/'view.html').read_text(encoding='utf-8-sig')
    assert template.count('/*PAYLOAD*/')==1
    original = inventory()
    doc = template.replace('/*PAYLOAD*/',stable(dict(accounts=records,focus=FOCUS,dates=dates,dailyDates=daily_dates,inventory=original,
                                               decisions=examples(),policyNames={**REBUILT_NAMES,**RISK_NAMES},
                                               timing=diagnostics.timing(),training=diagnostics.training(),paired=diagnostics.paired(),
                                               transfer=diagnostics.transfers(),replacement=diagnostics.replacement(BRIER_NAMES,MATCHED_NAMES),
                                               rootVotes=diagnostics.member_history(ROOT_STEP_NAMES),
                                               decisionsRoot=diagnostics.decision_book({**PLAIN_NAMES,**JACK_NAMES,**LITE_NAMES,**FLOW_NAMES}),
                                               robustness=diagnostics.robustness(),stepVotes=diagnostics.steps(ONLINE_NAMES),
                                               rotations=diagnostics.rotations({**HEAD_ROTATION,**ROTATION_NAMES,**TILT_NAMES}))))
    rows=[]
    for r in records:
        for fee,v in r['v'].items():
            rows.append(dict(方案=r['name'],分组=r['group'],旧头依赖=r['dependency'],周数=r['n'],费率bp=fee,
                             年化=v.get('cagr'),周均bp=v.get('bp'),Sharpe=v.get('sharpe'),最大回撤=v.get('dd'),
                             累计=v.get('compound'),平均换手=v.get('turn'),净差区间=v.get('ci'),
                             删十周净差=(v.get('trim') or {}).get('10'),来源=r['source'],账户=r['arm'],
                             双费四项均改善=r['wins'],平均多仓=v.get('long'),平均空仓=v.get('short'),
                             毛周均bp=v.get('gross_bp'),交易费bp=v.get('trade_bp'),券费bp=v.get('borrow_bp'),
                             证据=r['url'],周结和日收盘联合回撤=v.get('mark'),日收盘含最后周结回撤=v.get('close_dd'),
                             缺估值压力联合回撤=v.get('adverse_mark'),联合回撤峰=v.get('peak'),
                             联合回撤谷=v.get('trough'),恢复日=v.get('recovery'),
                             年化差区间百分点=(v.get('band') or {}).get('cagr'),
                             夏普差区间=(v.get('band') or {}).get('sharpe'),
                             回撤节省区间百分点=(v.get('band') or {}).get('dd'),
                             双费四项同改善路径占比=v.get('joint'),联合口径双费四项改善=r['wins_daily'],
                             联合回撤节省区间百分点=(v.get('band') or {}).get('mark'),
                             周结与联合同时改善路径占比=v.get('joint_daily'),联合回撤来源=v.get('mark_url'),
                             双费五项均改善=r['five'],双费较小联合回撤节省百分点=r['joint_floor'],
                             验证及历史和前段双费五项均改善不含事后参照=r['confirmed'],
                             十二月四日决策周净收益=v.get('last_dec04'),接续八周累计=v.get('extra_8'),十二月四日目标锁定时点=v.get('dec04_lock'),
                             同窗多账户两档周均差带=v.get('family_bp'),同窗全部指标差带=v.get('family_all'),
                             可借比例情景=json.dumps(v['availability'],ensure_ascii=False,separators=(',',':')) if v.get('availability') else ''))
    csv_bytes = pd.DataFrame(rows).to_csv(index=False,lineterminator='\n').encode('utf-8-sig')
    for path,data in ((DOC/'strategy_comparison.html',doc.encode()),(DEST/'comparison.csv',csv_bytes)):
        if args.check:
            assert path.read_bytes()==data,path
        else:
            temp = path.with_suffix(path.suffix+'.part')
            temp.write_bytes(data)
            temp.replace(path)
    print(len(rows),'fee rows;',len(records),'pairs of accounts and windows;',len(dates),'calendars;',len(original),'inventory groups')


if __name__=='__main__':
    main()

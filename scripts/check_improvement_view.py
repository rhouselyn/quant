"""Browser-level regression tests of the offline comparison. No market access."""
import csv
from collections import Counter
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT/'docs'
ART = ROOT/'outputs/strategy_view_qa'


def main():
    ART.mkdir(exist_ok=True)
    with (DOC/'evidence/20261213_strategy_view/comparison.csv').open(encoding='utf-8-sig',newline='') as f:
        data = list(csv.DictReader(f))
    counts = Counter(v['周数'] for v in data)
    assert all(v%2==0 for v in counts.values())
    with sync_playwright() as driver:
        browser = driver.chromium.launch(channel='chrome',headless=True)
        page = browser.new_page(viewport={'width':1440,'height':920})
        page.set_default_timeout(4500)
        errors,network = [],[]
        page.on('pageerror',lambda err: errors.append(str(err)))
        page.on('request',lambda request: network.append(request.url) if request.url.startswith('http') else None)
        page.goto((DOC/'strategy_comparison.html').as_uri())
        find = page.locator
        text = lambda x: find('#'+x).inner_text()
        pick = lambda x,y: find('#'+x).select_option(y)
        click = lambda x: find('#'+x).click()
        assert text('focus')=='简化保护 · 两者各半' and not errors,errors
        click('pinHeads')
        assert find('#window').input_value()=='153' and '原样本 · 平方分差' in text('pinBody')
        if (DOC/'research_20261214_direct_legs_results.md').is_file():
            assert '交易名单 · 方向胜负' in text('pinBody')
        for button,tag,target in [('pinClear','clear_legs','日线可加 · 单空侧'),('pinLong','buffer_long','多头记忆 · 无记忆'),('pinShort','epoch_short','空侧两层票 · 近五周'),('pinInput','input_proxy','方向输入 · 交易两侧'),('pinDelay','sign_delay','全票 · 只换一半'),('pinTraining','label_link','共同训练周 · 胜负均值'),('pinTraining','annual_root','逐年重训 · 等权交易腿'),('pinClock','walk_head','逐周选步 · ROOT'),('pinCash','cash_cover','同净方向 · 单侧留现'),('pinLabel','vote_guard','投票保护 · 近五周')]:
            if (DOC/f'research_20261214_{tag}_results.md').is_file():
                click(button)
                assert find('#window').input_value()=='153' and target in text('pinBody')
        click('pinSeeds')
        assert 'ROOT 集成 · 末步 39 组' in text('pinBody')
        if (DOC/'research_20261214_fresh_pool_results.md').is_file():
            assert '39 组分仓 · 等权' in text('pinBody')
        click('pinVote')
        assert '保护区间 · 票数等权' in text('pinBody') and 'ROOT 三百票 · 近一周' in text('pinBody')
        pick('window','295')
        assert 'ROOT 三百票 · 近一周' not in text('pinBody') and '保护区间 · 近一周' in text('pinBody')
        click('pinRisk')
        assert 'ROOT · 双窗解除' in text('pinBody') and '简化保护 · 单股敏感周' in text('pinBody')
        click('pinLatest')
        assert find('#window').input_value() in ('302','303') and '简化保护 · 两者各半' in text('focus')
        click('pinLatest')
        assert find('#window').input_value()=='295' and '简化保护 · 两者各半' in text('pinBody')
        click('reset')
        assert '原样本 · 有界分差' in text('pinBody') and '新头 · 分歧限额与重估' in text('pinBody')
        assert 'SPLIT' in text('pinBody') and 'XBOTH' in text('pinBody')
        assert '63.00%' in text('pinBody') and '42.71%' in text('pinBody')
        n_pin = find('#pinBody tr').count()
        click('pinDelta')
        assert '联合省' in text('pinTop') and '+2.83' in text('pinBody')
        click('pinAccount')
        assert find('#pinBody tr').count()==n_pin-1
        click('pinReset')
        find('#pinBody button').filter(has_text='原样本 · 有界分差').first.click()
        assert text('focus')=='原样本 · 有界分差'
        click('reset')
        options = find('#window option').evaluate_all('(options)=>options.map(o=>o.value)')
        assert set(options)==set(counts)
        has_prices = {r['周数'] for r in data if r['周结和日收盘联合回撤']}
        for n in options:
            pick('window',n)
            pick('group','all')
            assert find('#table tr').count()*2==counts[n],(n,find('#table tr').count(),counts[n])
            assert find('#risk').is_enabled()==(n in has_prices)
            if n in ('303','8'):
                assert '12-04 决策周净收益' in text('more') and '封存' in text('more')
                if n=='303':
                    assert '接续 8 周累计' in text('more')
            assert ('年化' in text('cols'))==(int(n)>8)
            for fee in ['stress','mainfee']:
                click(fee)
                assert find('#plot svg,#plot circle,#plot canvas').count()>0 or find('svg#plot').count()>0
            find('#cols button').first.click()
            find('#table tr button').first.click()
            assert text('focus')
            assert not errors,errors
        click('reset')
        assert find('#window').input_value()=='295'
        assert '66.23%' in text('keys') and '2.114' in text('keys'),text('keys')
        for mode in ('five','triple','strong'):
            pick('screen',mode)
            target = [r for r in data if r['周数']=='295' and r['费率bp']=='10'
                      and r['双费五项均改善']=='True' and r['旧头依赖']!='事后参照']
            if mode=='triple':
                target = [r for r in target if r['验证及历史和前段双费五项均改善不含事后参照']=='True']
            if mode=='strong':
                target = [r for r in target if float(r['双费较小联合回撤节省百分点'])>=1.]
            assert find('#table tr').count()==len(target)+1
            assert '事后同仓' not in text('table') and '排除事后配平' in text('period')
        click('reset')
        click('near')
        assert '±3' in text('legend') and find('#plot circle').count()>1
        assert find('#near').get_attribute('aria-pressed')=='true'
        click('near')
        click('expansion summary')
        assert find('#history tbody tr').count()>=4
        assert find('#curve path,#curve polyline').count()>=2
        pick('risk','mark')
        assert '25.63%' in text('keys') and '33.12%' in text('table')
        find('#pinBody button').filter(has_text='B0 尾损调权').first.click()
        assert '33.28%' in text('keys') and '33.12%' in text('table')
        assert '2024-02-07' in text('curveinfo'),text('curveinfo')
        assert '33.28%' in text('table')
        pick('screen','wins')
        assert '保守对冲 · 逐股定仓' in text('table') and 'B0 尾损调权' not in text('table')
        find('#table tr button').filter(has_text='保守对冲 · 逐股定仓').first.click()
        assert '0.007' in text('more'),text('more')
        click('stress')
        assert '33.91%' in text('keys')
        click('reset')
        if '302' in has_prices:
            find('#pinBody button').filter(has_text='B0 尾损调权').first.click()
            assert find('#inspection').is_visible()
            click('rule > summary')
            pick('dWhen','2024-02-02')
            assert '旧方向' in text('dWhy') and '实际结账' in text('dCost')
            assert find('#dWeights tr').count() in (10,20)
            find('#table tr button').filter(has_text='保守对冲 · 逐股定仓').first.click()
            click('dHedge')
            assert '保护' in text('dWhy') and find('#dWeights tr').count()==30
            assert '额外单边' in text('costGrid')
            pick('window','302')
            assert find('#dWhen option').count()==302
            pick('dWhen','2026-11-27')
            assert find('#dNext').is_disabled()
            pick('risk','mark')
            assert '联合' in text('keys') and not errors,errors
            find('#table tr button').filter(has_text='下行异常 · 慢趋势确认').first.click()
            pick('dWhen','2024-01-26')
            assert all(s in text('dWhy') for s in ('1.858%','1.026%','未达限值','1.168%'))
            assert '年化' in text('costSummary') and '0.000' in text('costSummary')
            assert find('#dWeights tr').count()>=30
            assert 'undefined' not in text('inspection') and 'NaN' not in text('inspection')
            find('#table tr button').filter(has_text='净敞口 · 保留常规保护').first.click()
            assert '按风险比' in text('dWhy')
            click('reset')
        pick('head','无旧头')
        assert 'B0 尾损调权' not in text('table')
        find('#search').fill('不存在的方案')
        # The same-window control stays pinned even when the search matches nothing.
        assert find('#table tr').count()==1 and text('focus')=='混合基准'
        click('reset')
        if (DOC/'research_20261214_borrow_stress_results.md').is_file():
            assert find('#borrowStress').is_visible() and '一半' in text('borrowNote')
            click('borrowDetail > summary')
            assert find('#borrowGrid tbody tr').count()==5 and '25%' in text('borrowGrid')
            first = text('borrowGrid')
            click('stress')
            assert '压力费' in text('borrowNote') and first!=text('borrowGrid')
            assert 'NaN' not in text('borrowGrid') and 'undefined' not in text('borrowGrid')
            click('mainfee')
        if (DOC/'research_20261214_family_review_results.md').is_file():
            find('#pinBody button').filter(has_text='B0 尾损调权').first.click()
            assert find('#multiplicity').is_visible() and '61 个' in text('familyNote')
            click('familyDetail > summary')
            assert find('#familyGrid tbody tr').count()==5
            first = text('familyGrid')
            click('stress')
            assert text('familyGrid')!=first and '压力费' in text('familyWhy')
            click('mainfee')
        if (DOC/'research_20261214_pair_kit_results.md').is_file():
            click('bookLink')
            assert find('#rootDetail').evaluate('(el)=>el.open')
            assert find('#bookDay option').count()==455 and find('#bookHeads tbody tr').count()==3
            pick('bookFilter','flip')
            assert find('#bookDay option').count()==52
            click('bookMore summary')
            assert find('#bookDrops tbody tr').count()==5 and '翻向' in text('bookFlag')
            for r in ['SPLIT','UNION','DEPTH','PULSE','JACK','PLAIN6']:
                pick('bookArm',r)
                pick('bookFilter','hedge')
                assert find('#bookLegs tbody tr').count()>=30 and r in text('bookTitle')
                assert find('#bookNet tbody tr').count()==4
                assert 'NaN' not in text('rootPanel') and 'undefined' not in text('rootPanel')
            pick('bookDay','2019-03-15')
            assert 'P6' in text('bookLogic') and find('#bookLegs tbody tr').count()==30
            pick('bookLocate','0')
            assert '留现 100.00%' in text('bookAfter') and '空 0.00%' in text('bookAfter')
            pick('bookLocate','LIQUID')
            assert '留现 50.00%' in text('bookAfter') and 'NaN' not in text('bookAfter')
            pick('bookLocate','1')
            pick('bookFilter','all')
            pick('bookDay','2026-11-27')
            click('bookJump')
            assert find('#window').input_value()=='302' and 'P6' in text('focus')
            assert find('#locateStress').is_visible()
            click('locateDetail > summary')
            assert find('#locateGrid tbody tr').count()==4 and find('#liteSupply tbody tr').count()==5
            assert '54.29%' in text('locateGrid') and '52.03%' in text('liteSupply')
            click('stress')
            assert '压力费' in text('locateNote') and 'NaN' not in text('locateGrid')
            click('mainfee')
            pick('bookArm','FLOWSP')
            pick('bookDay','2019-03-15')
            pick('bookLocate','LIQUID')
            assert '留现 40.00%' in text('bookAfter') and '成交额中位数' in text('bookLegs')
            pick('bookLocate','THIN')
            assert '留现 60.00%' in text('bookAfter') and '12.00%' in text('bookLegs')
            pick('bookDay','2026-11-27')
            click('bookJump')
            assert '对 PLAIN6' in text('locateGrid') and '58.15%' in text('locateGrid')
            assert '71.25%' in text('liteSupply') and 'NaN' not in text('locateGrid')
            pick('bookArm','PULSE')
            click('bookJump')
            assert '双窗异常' in text('focus') and find('#locateGrid tbody tr').count()==4
            assert '对同总量均摊' in text('locateGrid')
            pick('bookFilter','cash')
            assert find('#bookDay option').count()==13 and not find('#bookActive').is_visible()
            pick('bookFilter','all')
            pick('bookDay','2024-02-02')
            pick('bookArm','SPLIT')
            click('bookJump')
            assert find('#window').input_value()=='295' and '两者各半' in text('focus')
            assert find('#borrowMode').is_visible()
            pick('window','302')
            find('#pinBody button').filter(has_text='简化保护 · 两者各半').first.click()
            assert '53.50%' in text('borrowGrid') and '目标翻向' in text('borrowGrid')
            pick('borrowHow','reserve')
            assert '52.68%' in text('borrowGrid') and '对只缩空头' in text('borrowGrid')
            pick('borrowHow','basic')
            click('reset')
        if (DOC/'research_20261214_root_steps_results.md').is_file():
            click('voteLink')
            assert find('#voteShape svg').count()==3 and find('#voteBySeed tbody tr').count()==3
            assert '较等权改向' in text('voteOverall') and '7 次改变' in text('voteWhat')
            click('voteChange')
            find('#voteEpoch').press('End')
            assert '100 步' in text('voteEpochTag')
            pick('voteRule','W1')
            assert find('#voteDay option').count()==140
            pick('voteDay','2018-04-06')
            assert '等权' in text('voteWhen') and '验证' in text('voteWhat')
            pick('voteRule','M1')
            assert find('#voteDay option').count()==435
            pick('voteDay','2021-01-08')
            assert '2020-12' in text('voteWhen')
            assert 'NaN' not in text('votePanel') and 'undefined' not in text('votePanel')
            click('voteJump')
            assert '上个自然月' in text('focus') and find('#window').input_value()=='295'
            click('reset')
        click('evidenceLink')
        assert find('#evidenceDetail').evaluate('(el)=>el.open')
        assert all(s in text('eBody') for s in ('73.97','6.97%','104.19','0.40%'))
        pick('eFee','30')
        assert '77.98' in text('eBody')
        pick('eRoster','P6_CHECK')
        assert '64.92' in text('eBody') and not find('#fitExperiment').is_visible()
        pick('eRoster','BASE')
        if (DOC/'research_20261214_bce_retrain_null_results.md').is_file():
            assert find('#fitTable tbody tr').count()==3
            if (DOC/'research_20261214_paired_heads_results.md').is_file():
                assert find('#pairedGrid tbody tr').count()==3 and '39' in text('pairedGrid')
            if (DOC/'research_20261214_root_pairs_results.md').is_file():
                assert '31 / 39' in text('rootPairHint') and find('#rootPairGrid tbody tr').count()==3
                if (DOC/'research_20261214_paired_dates_results.md').is_file():
                    assert '6 项' in text('pairedInterval') and find('#pairedDayGrid tbody tr').count()==15
                    v = text('pairedDayGrid')
                    assert '24.54' in v and '25.17' in v
                    pick('pairedLength','13')
                    assert v!=text('pairedDayGrid') and 'NaN' not in text('pairedDayGrid')
                    pick('pairedLength','8')
                assert '0 / 5' in text('crossDiag') and 'BCE' in text('crossDiag')
                pick('fitStep','last')
                assert '36 / 39' in text('rootPairHint')
                if (DOC/'research_20261214_paired_dates_results.md').is_file():
                    assert '16 项' in text('pairedInterval') and '61.98' in text('pairedDayGrid')
                assert find('#restartGrid tbody tr').count()==9
                assert find('#sideData tbody tr').count()==6 and '39 / 39' in text('sideData')
                assert '末步固定' in text('sideSplit')
                old = text('sideData')
                pick('sideWindow','153')
                assert old!=text('sideData') and '16 / 39' in text('sideData')
                pick('sideWindow','295')
            pick('fitStep','initial')
            assert not find('#robustInfo').is_visible()
            assert '0 / 39' in text('fitTable')
            pick('fitStep','selected')
        if (DOC/'research_20261214_bce_transfer_results.md').is_file():
            assert find('#bridgeTerms tbody tr').count()==3
            assert find('#bridgeQuality tbody tr').count()==9
            before = text('bridgeQuality')
            pick('bridgeSeed','z42')
            assert text('bridgeQuality')!=before and '20/10' in text('bridgeQuality')
            pick('bridgeSeed','average')
        if (DOC/'research_20261214_brier_switch_results.md').is_file():
            click('newLink')
            assert find('#replacementDetail').evaluate('(el)=>el.open')
            assert find('#newTerms tbody tr').count()==6 and '每只目标' in text('newTarget')
            assert 'NaN' not in text('replacementDetail')
            if (DOC/'research_20261214_matched_loss_results.md').is_file():
                for key in ('SQUARE','ROOT','PROB'):
                    pick('newHead',key)
                    assert '634 条' in text('newGate') and 'NaN' not in text('replacementDetail')
                    assert 'matched_loss' in find('#newSource').get_attribute('href')
            pick('newHead','RESID')
            assert '708 条' in text('newGate') and 'brier_switch' in find('#newSource').get_attribute('href')
            pick('tokenCount','50')
            assert find('#newTerms tbody tr').count()==50 and '全部输入' in text('newSum')
            pick('newDate','2018-04-06')
            click('newJump')
            assert '残差层' in text('focus') and find('#window').input_value()=='153'
            click('reset')
        click('rotationLink')
        tilt = (DOC/'research_20261214_member_tilt_results.md').is_file()
        assert find('#rotArm option').count()==(49 if tilt else 41) and find('#rotDate option').count()==140
        assert '8 个' in text('rotTiming') and find('#rotTable tbody tr').count()==3
        assert find('#rotDate').input_value()=='2018-06-01'
        click('rotChange')
        assert find('#rotDate').input_value()=='2018-09-14'
        pick('rotArm','E_WIN_W5')
        assert find('#rotTable tbody tr').count()==5 and 'E5' in text('rotTable')
        pick('rotDate','2018-04-06')
        assert '样本不足' in text('rotTiming')
        click('rotJump')
        assert find('#window').input_value()=='153' and 'epoch 轮换 · 近五周' in text('focus')
        assert find('#table tr').count()==42 and not errors,errors
        click('reset')
        if tilt:
            pick('rotArm','REVERSE_M1')
            assert find('#voteTable tbody tr').count()==5
            assert find('#rotTable tbody tr').count() in (20,10) and '入选票差' in text('rotTable')
            pick('rotDate','2018-04-06')
            assert '样本不足' in text('rotTiming')
            click('rotJump')
            assert find('#table tr').count()==9 and '逆向' in text('focus')
            click('reset')
        if (DOC/'research_20261214_online_steps_results.md').is_file():
            assert find('#stepFig svg').count()==3 and find('#stepStats tbody tr').count()==3
            pick('stepGroup','M1')
            pick('stepDate','2018-04-06')
            assert '等权' in text('stepTime') and '300.0' in text('stepTime')
            find('#stepPick').press('End')
            assert '100 / 100'==text('stepNumber')
            click('stepJump')
            expected = 1+sum(r['周数']=='153' and r['费率bp']=='10' and r['分组']=='逐步调权' for r in data)
            assert '逐步投票' in text('focus') and find('#table tr').count()==expected
            click('reset')
        click('rawLink')
        assert find('#archivePanel').evaluate('(el)=>el.open')
        assert find('#rawTable tr').count()==40
        click('rawNext')
        assert '第 2 /' in text('rawCount')
        pick('rawN','295')
        pick('rawPair','yes')
        assert '1,320' in text('rawCount')
        find('#rawSearch').fill('gross_long_dynamic')
        assert find('#rawTable tr').count()==3,text('rawCount')
        find('#rawTable tr').first.click()
        assert 'gross_long_dynamic' in text('rawSource')
        click('rawReset')
        click('reset')
        for width in (1440,768,390):
            page.set_viewport_size({'width':width,'height':950})
            page.evaluate('window.scrollTo(0,0)')
            page.wait_for_timeout(120)
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth'),width
            page.screenshot(path=str(ART/f'compare_{width}.png'))
            for part in ('rootPanel','votePanel'):
                if find('#'+part).is_visible():
                    find('#'+part).screenshot(path=str(ART/f'{part}_{width}.png'))
        assert not errors and not network,(errors,network)
        print('offline browser verified',len(data)//2,'pairs',options,'desktop/tablet/mobile')
        browser.close()


if __name__=='__main__':
    main()

"""Rebuild the formal coverage and asset ledger from final records. Does not modify raw evidence."""
from register import ROOT,REPO,REG,E01,sha
from pathlib import Path
import json,csv
import pandas as pd
F=(REPO/E01).parent
D=ROOT/'reviews'
S=Path(__file__).resolve().parent
def emit(rows,path):
    with path.open('w',encoding='utf-8-sig')as f:
        w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
def assets():
    data={e['id']:e for e in json.loads(REG.read_text())['assets']}
    verified=pd.read_csv(D/'registry_integrity.csv').set_index('asset')
    assert len(verified)==30 and verified.bad.sum()==0
    out=[]
    for p in sorted((ROOT/'registry').glob('*.json')):
        obj=json.loads(p.read_text())
        k=obj['id']
        a=data[k]
        i=a['identity']
        assert sha(p)==i['sha256']==verified.loc[k].digest
        assert i['members']==verified.loc[k].members and i['protocol']==E01 and i['manifest']==str(p)
        tag=k.split('_a12_')[1].split('_20261215')[0]
        use='DONE_EXPLORATORY'
        if tag in {'syn','ntp','attention_qwen'}:use='DONE_VALID'
        if tag in {'cpu_syn','cpu_ntp','modcpu','smokenew','largecpu','largecpu2'}:use='INVALID'
        if tag in {'syntaxfail','interrupted'}:use='FAILED'
        out.append(dict(asset_id=k,role=a['category'],title=a['title_cn'],input_ids=' '.join(i['inputs']),
            produced_by=' '.join(i['source']),contract=i['protocol'],origin=' '.join(i['jobs']) or 'CPU',
            sha256=sha(p),index=str(p),count=i['members'],check='strict + complete SHA256',access='execution drive',
            eligibility=use,interface=i['interface'],bytes=int(verified.loc[k].bytes)))
    emit(out,F/'artifacts.csv')
def coverage():
    led=[]
    def row(stage,purpose,n,prod,path,edge,status='DONE_EXPLORATORY',gap='无'):
        f=ROOT/path
        assert f.exists() and f.stat().st_size>0,path
        for name in prod.split():
            assert (S/name).exists() or (ROOT/name).exists(),name
        led.append(dict(stage=stage,purpose=purpose,status=status,count=n,producer=prod,evidence=path,sha256=sha(f),
                        eligibility=edge,dependency_or_recovery=gap))
    V='DONE_VALID';B='BLOCKED';X='INVALID';E='FAILED'
    row('0','输入、环境和结果登记','10 个输入和父项，30 个新资产','check_registry.py','reviews/registry_integrity.csv','登记对象全量摘要核对，资格见 artifacts.csv',V)
    row('P1','冻结 PC2 归因','1,310,720 位置','pc.py read_pc.py','analysis_pc-r1/activation.csv','历史汇总已见，阈值跨硬件有差异')
    row('P2','同词控制和配对抹除','2,796 强响应空白','pc2.py read_follow.py','real_results/pc_verify.csv','同词均值与评分分开。64 组与 P1 干预重合')
    row('P2-复核','排除两轮干预重合的组','192 组，2063 个词位','check_pc_packs.py','reviews/pc2_packs.csv','只重算历史数组')
    row('R1','四种公共候选及随机，异分片实步','4 块 × 5 选法 × 6 有向对','real.py read_real.py','real_results/library.csv','读数含同一来源分片的多次复用',V)
    row('R1-QA','写入与常规续训，交换材料顺序','32 个反序事实，120 个主组合','real.py bridge.py','reviews/matrix.csv','每个投影各自一组计算。见主表的问答部分',V)
    row('R2','只取 X 的一阶信号与波动','80 个接收题，96 个来源组','transport.py read_follow.py','real_results/noise.csv','160 次方向复核共享题目')
    row('R3','阈值、中心化和归一化','4 块','read_follow.py','real_results/scale_checks.csv','不重选最终测试基底')
    row('R4','跳过低热度写入','4 块，4 组，每组 8 题','read_follow.py','real_results/sham.csv','分派附加面板只复核 F 的 a0、a1、equal')
    row('R5','独立选择步长与净收益','4 块，13 档，80 个开发及 80 个评价事实','steps.py read_steps.py','real_results/steps_paired.csv','只测 F 的 X，O 达上界')
    row('R6','门种子与多词位抵消','额外 8 个门初始化','router_repeat.py read_repeat.py cancel.py','reviews/repeat_summary.csv','冻结 CPU 反传')
    row('S1','O 等范数分派，Q 竞争，K/V 定位','96 开发及 420 正式分支','synthetic.py read_syn.py','synthetic_results/paired.csv','按四个配对世界裁决。其他分支不替换主判断',V)
    row('S2','前文路由与共用低秩读取','272 开发，400 确认，216 敏感性','s2.py read_s2.py','method_results/newtest_paired.csv','16 个确认世界，扩展条件另表')
    row('S2-alt','额度、冲突和语序','216 分支','s2.py read_s2.py','method_results/newcheck_paired.csv','不同条件分开报告')
    row('S3','前文乘法与调幅控制','408 开发及 304 确认','modulate.py read_mod.py','mod_results/paired.csv','16 个新世界，272 条预选主分支')
    row('S4','换同词位的选路','两批各 16 世界','positions.py','reviews/positions_s3_mean.csv','同词不同镇，后续层重算')
    row('S5-c1','移动城镇与逗号，首次资格失败','427/450 常规正确','syntax.py','inputs/syntax.log','无正式终点',E,'保存预热。c2 保留原样本另报资格')
    row('S5','移动城镇、逗号和相邻词','12 世界，108 分支，11 个成对合格','syntax.py read_syntax.py','reviews/syntax_sites.csv','合格与全体并报')
    row('S6','共享拟合与按位置启用修正','两批独立终点及移位组','fold_syn.py read_fold_syn.py','reviews/bypass_s3_means.csv','冻结 CPU。硬阈值数值敏感')
    row('S7','选择与幅度对照','首批 16 世界及复核','harden.py calibrate.py read_calibration.py','reviews/calibration_s2_mean.csv','有等幅及反向配长对照')
    row('S8','一参数调节 V','第二批 16 世界','harden.py calibrate.py read_calibration.py','reviews/calibration_s3_paired.csv','没有新训练，倍率仅用历史混训下词选择')
    row('S9','重放与未在校准里出现的旧组合','96 条 CPU 续训，两个世界集','rehearse.py read_rehearse.py','reviews/memory_s3_summary.csv','第二批 509 个组合，按世界等权')
    row('S10','调共享、调专家与 Dense','两批各 16 世界','single_gain.py read_calibration.py','reviews/where_s3_mean.csv','校准后端对照')
    row('S11','固定门、常数与开发同档','4 开发及 16 确认世界','transfer_gain.py','reviews/external_means.csv','确认按各自选优')
    row('S11-same','同一步长交叉比较可学门与固定 V 门','0/16 个正式世界完整交叉','transfer_gain.py','reviews/external_pick.csv','没有同档交叉确认结果',B,'只有开发 4 个世界具备全套端点。不得用它们补入确认组')
    row('N1','O 的真实全词表短训','96 开发，204 确认，30 个主组合','ntp.py read_ntp.py','ntp_results/test_mean.csv','四流。N 只作为外部方向核验',V)
    row('N2','平均门、全并与缓存','4 流','collapse.py read_steps.py','real_results/collapse.csv','复用 N1')
    row('N3-first','主节点中断','75 个完整，1 个不合格，8 个缺失','native.py check_zero.py','inputs/zero_diag2.log','首轮失败的单臂从汇总中排除',E,'保留原状态与 5 个零概率，r8 重放缺失九项')
    row('N3','低秩和完整版调优比较','420 开发，84 确认，其中 9 条补齐','native.py repair.py read_native.py','native_results/test_mean.csv','21 族。prefixCal 为首选，wordCal 为事后发现')
    row('N4','秩敏感性','180 分支','ranks.py read_ranks.py','ntp_results/ranks_mean.csv','起始基底与 N1 相同，配对复用')
    row('N5','合并、选择和校准','65,536 个下词','serve.py read_serve.py','serve_results/means.csv','两个原生投影分报')
    row('N6','相同位置 the 的门互换','307 对网页','same_word.py read_serve.py','serve_results/swap_summary.csv','固定词元和绝对位置')
    row('N7','单专家预合并','每块 65,536 个下词','deploy.py read_deploy.py','reviews/packed_error.csv','相同单专家的数值与耗时')
    row('N8','调幅与选路各自替换','65,536 个下词。缓存另 512 位置','word_eval.py read_word.py','reviews/word_panels.csv','N5 新网页，重用 N3 权重')
    row('N9','分开、统一与只按网页选倍率','131,072 个下词，160 个事实','guard.py read_guard.py','reviews/guard_paired.csv','事后开发保护。纯文本和有标签保护分开')
    row('engineering','资格检查和工程失败','按资产列出','audit.py','reviews/verified_groups.csv','工程样本不作效应量',X,'技术证据见 artifacts.csv 与运行日志')
    row('deploy','挂载与退出','首流已有 64 个位置','attach_word.py verify_attach.py','inputs/attach.log','包装验证，无新科学读数',V)
    emit(led,F/'coverage.csv')
    print('coverage',len(led))
def inventory():
    # Canonical reductions and Code. The immutable execution snapshots have their own digests.
    u=[]
    for group in ['analysis_pc-r1','real_results','synthetic_results','method_results','mod_results','native_results','ntp_results','serve_results','reviews']:
        for x in sorted((ROOT/group).glob('*.csv')):
            u.append((sha(x),str(x.relative_to(ROOT))))
    (D/'reductions.sha256').write_text(''.join(f'{a}  {b}\n'for a,b in u))
    files=sorted(p for p in S.iterdir()if p.suffix in {'.py','.sh','.cjs'})
    (D/'analysis_code.sha256').write_text(''.join(f'{sha(p)}  {p.relative_to(REPO)}\n'for p in files))
    print('tables',len(u),'sources',len(files))
if __name__=='__main__':
    assets()
    coverage()
    inventory()

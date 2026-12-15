"""One immutable machine-level receipt per submitted job, including partial and failed runs."""
from pathlib import Path
from natural_stream import WORK,sha,fcsv
import os,sys,json,re,datetime
BASE=WORK/'acp_receipts';SYS=Path(os.environ['SYS'])
C=Path(__file__).resolve().parent
E=SYS/'research/small-model-moe/main/experiments/08_common_tail_attention_overlap'
S='E05_v5_bridge/';R='E06_public_replay/';T='E07_natural_bridge/';N='E09_native_cards/'
records={
'v5-ramp':(T+'ramp.md','rampFit1','固定字段，前 100 步使用较小长尾 QK 步长。','固定字段读法，8 条抽样流，不能推及端到端模型。',(256,'1000 × 256 完整问题，四个条件。','100、500、1000 存档。SGD 无动量。第 101 步切换并校验重载。','smoke/verify.json')),
'v5-recover':(R+'same-rate.md','matchFit2','0.6B L19 同步长，承接 14301。','首条流在 matchFit1。其余七条在本任务。全分的长尾分支作为共享反事实。',(16,'每臂 160 × 16 有效首词元，七条流。','每 20 步和终点。保存训练序列与参数位移。SGD 无动量。','reload/*.json')),
'v5-match':(R+'same-rate.md','matchFit1','0.6B L19 同步长七种更新。','首条流训练后存档，复核时缺内存键退出。仅保留 14301。读取原始存档核验。',(16,'每臂 160 × 16 预测词元，仅一条流。','每 20 步和终点。SGD 无动量，参数位移和样本序。','reload/*.json')),
'v5-dose':(T+'same-rate.md','wordMatch1','固定字段，同剂量与三档公共预算。','八条独立继续训练流，不更换文档。',(256,'2000 × 256 个完整问题，九个条件。','100、1000 和终点。SGD 无动量。','checked.json')),
'v5-sta-b':(S+'protocol.md','static1','只读历史检查点。远端缺少归档盘映射，模型前向未开始。','远端没有科学读数。静态工作转到本机 static2。',None),
'v5-source-a':(R+'protocol.md','cuts1 stream_grad1','来源梯度与同状态删源，冻结参数。','stream_grad1 索引变量覆盖层号，在首批之前失败。cuts1 由独立进程完成，须联查 complete.json。',None),
'v5-source-b':(R+'protocol.md','stream_grad2 extra2','冻结参数。64×8192 个有效词元分解与同点反事实。','修正变量名并核对反向传播。独立单次反事实不作长期训练。',None),
'v5-replay-a':(R+'protocol.md','replay1','同起点写入与跳过。四种证据关系。','111 个条件。不同模型与剂量只作复核，主看 0.6B L19。',(8,'64 × 8 = 512 个后续目标，40 条拟合干预单列。','0、1、4、16、64 步。每个条件保存 final.pt，含位移、批索引与优化器。','*/L*/smoke*/pass.json')),
'v5-mixed-a':(R+'mixed-protocol.md','mixed1','0.6B L19 任务分流，固定每批 12 条复制与 4 条问答。','按 45 个开发候选锁定步长。多个上边界方案触发另行扩展。',(16,'每臂 160 × 16 = 2560 首词元，其中 640 问答。','每 20 步评估及存储权重，终点另存。SGD 无动量，步长常数。','reload/*.json')),
'v5-mixed-b':(R+'mixed-extension.md','mixed2','相同顺序与分割。5×5 步长网格，复用原 45 个开发条件。','另取 8 条独立流。不能把同一测试题当作新样本。',(16,'每臂 160 × 16 = 2560 首词元，其中 640 问答。','每 20 步评估及存储权重，终点另存。SGD 无动量，步长常数。','reload/*.json')),
'v5-word-a':(T+'protocol.md','wordsWarm1','三个冻结表征的独立检索头，AdamW 公共题预热。','句末未通过。另两种只取得开发资格。',(256,'32、16、2500 步。每步 256 个完整核验码问题。','每 16 步和终点，先达资格即停。最晚 2500。','*/end.json')),
'v5-fit-a':(T+'continuation.md','wordsFit1','句中字段。九种更新。','测试公共起点未通过，保留诊断。不能证明加速。',(256,'开发 2400 步，八条流各 8000 × 256 = 2048000 个问题。','每步条件风险。100、1000、4000 及终点保存，SGD 无动量。','smoke/verify.json')),
'v5-word-b':(T+'fixed-sensitivity.md','wordsFixed1','固定字段外部读法。九种更新。','文字规范化后单列，不能代替主条件。',(256,'开发 2400 步，八条流各 8000 × 256 = 2048000 个问题。','每步条件风险。100、1000、4000 及终点保存，SGD 无动量。','smoke/verify.json')),
'v5-card-a':(N+'continuation.md','cardsFit1','0.6B L27 第 7 组，原生中文二选一。','完整核对输入与有限梯度，独立流 8 条，精确期望 1 条。',(8192,'每臂 600 × 8192 = 4915200 标签。精确期望臂按步计。','每步验证。100、300、600 存档。SGD 无动量。','smoke/*.json')),
'v5-card-b':(N+'longer.md','longFit1','0.6B L27 第 7 组，同剂量和时间对照。','保持原判据。独立流 8 条，精确期望 1 条。',(8192,'每臂 6000 × 8192 = 49152000 标签。精确期望臂按步计。','每步验证。600、3000、6000 存档。SGD 无动量。','smoke/*.json'))}
def js(p):return json.load(open(p))
def sec(x):return datetime.datetime.fromisoformat(x.replace('Z','+00:00')).timestamp()
def write(path,s):
    if path.exists():
        assert path.read_text()==s,path
    else:
        with path.open('x') as fp:fp.write(s)
def cert(f):
    j=js(f)
    name=j['display_name']
    sub=next(BASE.glob('submit-'+name+'*json'));r=js(sub);q=r['resolved_tuple']
    id=f.name.split('-final')[0]
    assert id in r['raw_output'] and j['state'] in ['SUCCEEDED','FAILED']
    log=next((BASE/'pod').glob(name+'*.log'));s=log.read_bytes().replace(b'\0',b'').decode(errors='replace')
    n=re.search(r'NVIDIA H100 [^\n]*GPU-[0-9a-f-]+',s)
    gpu=n.group(0) if n else '无设备输出，资产检查前停止'
    roles=j['roles'][0]
    assert q['RESOURCE_PROFILE']=='h100-1-reserved' and roles['total_replicas']==1 and int(roles['resource_spec'][0]['limits']['nvidia.com/gpu'])==1
    assert j['state']=='FAILED' or n
    protocol,paths,scope,diag,train=records[name]
    roots=[WORK/k for k in paths.split()]
    if train:
        B,budget,schedule,reload=train
        root=roots[0]
        marks=list(root.glob(reload))
        if name=='v5-replay-a':marks=list(root.rglob('pass.json'))
        assert marks,(name,reload)
        events=sorted(root.rglob('events.out*'))
        weights=sorted(root.rglob('*.pt'));assert events and weights
        if B==256:metric='targets/train_code_half_mse，按 32 位及完整问题平均'
        else:metric='tokens/train_lm_loss，按有效答案取等权均值，'+('二选一条件分布。' if B==8192 else '原生全词表。')
        registry='额外项仅在 weighted 条件，tail_extra_raw 乘 4，另有 tail_extra_weighted。其余按参数组设置更新。' if B==8192 else '无额外标量。来源重加权通过更新规则实现，报告原始任务损失。'
        details=f'''| 项目 | 取值 |
| --- | --- |
| 全局批量与有效分母 | {B}。单进程单卡。条件向量化不增加每条流的分母。 |
| 并行与累积 | 数据并行 1，梯度累积 1。按任务拆开前向后仍共用全批分母。 |
| 累计预算 | {budget} |
| 主横轴 | 有效预测位置或完整码问题，另记更新步。 |
| 损失 | {metric} |
| 附项 | {registry} |
| 观察与存档 | {schedule} |
| 恢复依据 | {', '.join(str(v.relative_to(root)) for v in sorted(marks))} |
| 实际落盘 | {len(weights)} 个权重文件，{len(events)} 个事件文件。首个事件路径 {events[0].relative_to(root)}。 |
'''
    else:details='NOT_APPLICABLE。只读测量、瞬时可还原反事实或启动失败。'
    t0=j['start_time'];t1=j['complete_time']
    terminal=j['state']
    doc=f'''# 执行凭据　{name}　{id}

[方案]({E/protocol}) · [工作区原始回执]({f}) · [提交]({sub}) · [容器日志]({log})

## 实际执行

| 参数 | 取值 |
| --- | --- |
| 状态 | {terminal} |
| resource_profile | {q["RESOURCE_PROFILE"]} |
| execution_surface | {q["EXECUTION_SURFACE"]} |
| workspace / aec2 | {q["WORKSPACE"]} / {q["AEC2"]} |
| worker_spec / nodes / processes | {q["WORKER_SPEC"]} / {q["WORKER_NODES"]} / {q["WORKER_PROCESSES"]} |
| quota_type / priority | {q["QUOTA_TYPE"]} / {q["PRIORITY"]} |
| image_id | {q["IMAGE_ID"]} |
| image_url | {q["IMAGE_URL"]} |
| activation / dependencies | {C}/env.sh，承接同级 1214_evidence_gradient 和共享包。 |
| storage_mount | {q["STORAGE_MOUNT"]} |
| gpu_used | {bool(n)}，{gpu} |
| job id / retry | {id} / {j["lme"]["current_retries"]} |
| 创建 / 启动 / 结束 UTC | {j["create_time"]} / {t0} / {t1} |
| 运行秒 | {sec(t1)-sec(t0):.0f} |

## 命令和权限

用户授权在已有资源上自主完成本轮。使用 {q['SUBMISSION_ENTRY_POINT']}。提交时 DRY_RUN=0、ALLOW_SUBMIT=1、PROTOCOL_APPROVED=1。此组为限定研究作业。提交模板没有触发名称含 -full 的变量门，正式更新前的实现检查另见下表。

~~~bash
{roles['startup_script']}
~~~

## 范围与原始位置

{scope}

代码根目录 {C}。执行根目录 {WORK}。原始结果目录 {'、'.join(str(p) for p in roots)}。训练标量位于子目录 tensorboard。无训练时不适用。

{details}

## 监控、诊断及适用范围

当前科研对话由 Codex 通过 share 工作区的 jobs list 与 describe、容器日志、文件回读和数据一致性检查跟进。已核实提交、启动和结束。{diag}

最终回执 SHA256 为 {sha(f)}。日志 SHA256 为 {sha(log)}。
'''
    write(BASE/(id+'.md'),doc)
    return dict(job=name,id=id,submitted=j['create_time'],started=t0,ended=t1,status=terminal,seconds=sec(t1)-sec(t0),gpu=gpu,owner=protocol,outputs=paths)
def main():
    q=next(BASE.glob('submit-v5-sta-a*json'))
    assert js(q)['exit_code']!=0
    write(BASE/'v5-sta-a.md',f'# 提交前失败\n\n[原提交凭据]({q})。兼容层解析 service_time_expression 失败，工作区未创建作业，无任务 ID 或模型读数。重试为 pt-75zldrbk。\n')
    rows=[cert(q) for q in sorted(BASE.glob('pt-*-final.json'))]
    print(len(rows),'certificates')
    if len(rows)==len(records):
        rows.sort(key=lambda z:z['started'])
        assert len(set(v['job'] for v in rows))==len(records)
        times=[(sec(r[k]),v) for r in rows for k,v in [('started',1),('ended',-1)]]
        count=peak=0
        for _,val in sorted(times):
            count+=val;peak=max(peak,count)
        assert peak<=2 and count==0
        if not (BASE/'jobs.csv').exists():fcsv(BASE/'jobs.csv',rows)
        print('peak',peak,'sum seconds',sum(x['seconds'] for x in rows))
if __name__=='__main__':main()

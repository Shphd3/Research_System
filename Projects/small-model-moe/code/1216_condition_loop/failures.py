"""Explicit ledger for local engineering and partial ACP checkpoints. No promotion."""
from register import *
def partial(exp,stage,at):
    root=ROOT/exp/stage/at
    ver=root.parent/'release'/at
    status=jload(ver/'status.json')
    assert status['state'] in ['FAILED','STOPPED','CANCELED']
    base=dict(inputs=(ver/'inputs.txt').read_text().split(),jobs=[status['name']],source=str(ver/'code.sha256'),code_sha256=sha(ver/'code.sha256'),protocol=str(ver/'protocol.md'),protocol_sha256=sha(ver/'protocol.md'))
    files=[p for p in root.rglob('*.pt') if p.is_file()]
    key=f'ckpt_cl_{exp}_{stage}_partial_20261216_{at}'
    if len(files):
        put(key,'checkpoint',f'{exp} {stage} {at} 失败与工程，禁止计入结果','FAILED. Partial states for debugging only. No resume qualification or scientific results.',files,root,base)
        subprocess.run([sys.executable,'tools/check_assets.py','--strict','--asset',key,'--output',f'assets/checks/2026-12-16_cl_{exp}_{stage}_{at}_partial.json'],cwd=REPO,check=True)
    receipt=jload(next((root.parent/'acp_receipts').glob(f'submit-cl16-{exp}-{stage}-{at}-*.json')))
    cert=dict(**base,stage=stage,attempt=at,platform=status,submitted=receipt,monitor_owner='01a2700c-00d2-7ca0-be2c-3f34f6354f14',eligibility='engineering and technical audit only',gpu=(root/'devices.csv').read_text().splitlines(),logs=[str(p) for p in root.glob('*.log')],root=str(root),entry=str(ver/'plan.txt'),command=f'timeout 180m bash {ver}/job.sh {exp} {stage} {at}',checkpoints=len(files),id=key if files else None,first_diagnosis=sys.argv[4])
    immutable(ver/'certificate.json',cert)
if __name__=='__main__':partial(*sys.argv[1:4])

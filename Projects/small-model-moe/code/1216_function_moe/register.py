"""Register one immutable dataset or stage without reformatting other assets."""
import fcntl
import json
from pathlib import Path
import sys

from task import ROOT, REPO, sha, write_json


def register(stage):
    folder = ROOT / stage
    data = stage in ('inputs', 'stress_inputs', 'admit_inputs', 'rotate_inputs')
    key = 'data_fnmoe1216_v1' if stage == 'inputs' else ('data' if data else 'checkpoint') + '_fnmoe1216_' + stage
    manifest = folder / 'manifest.json'
    if data:
        contents = json.loads(manifest.read_text())
        probes = sorted(contents['files'])
    else:
        assert not manifest.exists()
        meta = json.loads((folder / 'run.json').read_text())
        assert meta['completed']
        files = {str(p.relative_to(folder)): sha(p) for p in sorted(folder.rglob('*')) if p.is_file()}
        probes = sorted(p for p in files if p.endswith(('.pt', '/operators.npz')))
        assert probes and len(probes) == meta['checkpoints']
        contents = dict(id=key, **meta, files=files)
        write_json(manifest, contents)
    assert all(sha(folder / f) == h for f, h in contents['files'].items())
    # Manifest lists and verifies every payload. Keep catalog probes small.
    probe_paths = sorted(set(['manifest.json', probes[0], probes[-1]]))
    obj = dict(id=key, category='dataset' if data else 'model_checkpoint',
               title_cn=f'预测改法分组与公共预测复用 {stage}', kind='synthetic_next_word',
               payload_status='PREPARED_DATA_PRESENT' if data else 'MODEL_STATE_PRESENT',
               projects=['small-model-moe'], required_projects=[], storage_owner='MoE_Router',
               identity=dict(manifest=str(manifest), sha256=sha(manifest), files=len(contents['files']),
                             generated_by='Projects/small-model-moe/code/1216_function_moe/',
                             log='research/small-model-moe/main/explore/1216_function_moe/log.md'),
               locations=[dict(path=str(folder), expected='directory',
                               probes=[dict(expected='file', path=f) for f in probe_paths])])
    catalog = REPO / 'assets/catalog.json'
    with catalog.open('r+') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        old = f.read()
        before = json.loads(old)
        assert not any(e['id'] == key for e in before['assets'])
        i = old.index('[', old.index('"assets"')) + 1
        text = old[:i] + '\n    ' + json.dumps(obj, ensure_ascii=False, separators=(',', ':')) + ',' + old[i:]
        before['assets'].insert(0, obj)
        assert before == json.loads(text) and catalog.read_text() == old
        f.seek(0)
        f.write(text)
        f.truncate()
    print(key, len(contents['files']), sha(manifest))


if __name__ == '__main__':
    register(sys.argv[1])

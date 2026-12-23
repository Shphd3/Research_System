"""Derive the fixed-history release directly from the verified V7-Full run."""
from pathlib import Path
import hashlib
import json
import shutil
import sys

full, out = map(Path, sys.argv[1:])
assert not any((out / 'src').iterdir())
smoke = json.loads((full / 'run_full/smoke.json').read_text())
assert smoke['arm'] == 'full' and smoke['passed'] and smoke['checkpoint_roundtrip']
for line in (full / 'receipts/release.sha256').read_text().splitlines():
    digest, path = line.split()
    assert hashlib.sha256((full / path).read_bytes()).hexdigest() == digest, path
    if path.startswith('src/'):
        shutil.copyfile(full / path, out / path)
(out / 'input').symlink_to((full / 'input').resolve(), target_is_directory=True)

def change(name, old, new):
    path = out / 'src' / name
    text = path.read_text()
    assert text.count(old) == 1, (name, old)
    path.write_text(text.replace(old, new))

change('launch.sh', 'h100-1-reserved', 'h100-1-spot')
change('pair_single.py', "ARMS = ('full',)", "ARMS = ('fixed',)")
change('pair_single.py', """                    if os.environ.get('V7_FIRST_ONLY') == '1':
                        return
""", "")
change('pair_single.py', "    config_path = out / 'config.json'", """    config['history_v_keep'] = list(arch.HISTORY_V_KEEP)
    config['history_v_include_current'] = True
    config_path = out / 'config.json'""")
change('pair_single.py', "    initial_sha = single.parameter_digest(model)",
       "    initial_sha = single.parameter_digest(model)\n    assert initial_sha == " + repr(smoke['initial_model_sha256']))
change('v7_arch.py', 'class LoopA(V6LeanLoopLM):', '''HISTORY_V_KEEP = (0, 1, 2, 4, 7)


def fixed_history_mask(length):
    # True excludes a past source. The current round is always available.
    return torch.tensor([[i != t and i not in HISTORY_V_KEEP for i in range(length)]
                         for t in range(length)], dtype=torch.bool)


class LoopA(V6LeanLoopLM):''')
change('v7_arch.py', '        self.stride = cfg["stride"]', '''        self.stride = cfg["stride"]
        self.register_buffer("history_blocked", fixed_history_mask(L), persistent=False)''')
change('v7_arch.py', '                    sw = self.slot_gates[n - 2](xn).view(B, T, self.hkv, n).softmax(-1)',
       '''                    # All rounds write, so slot index and depth are identical.
                    assert n == t + 1
                    logits = self.slot_gates[n - 2](xn).view(B, T, self.hkv, n)
                    sw = logits.masked_fill(self.history_blocked[t, :n], -torch.inf).softmax(-1)''')
for p in (out / 'src').glob('*.py'):
    compile(p.read_bytes(), p.name, 'exec')

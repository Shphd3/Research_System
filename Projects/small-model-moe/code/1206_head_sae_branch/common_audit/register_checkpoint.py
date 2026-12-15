"""Register the immutable training checkpoint selected for a frozen audit."""
import argparse
import json
from pathlib import Path
import tempfile


def register(catalog, checkpoint, job):
    m = json.loads((checkpoint / "manifest.json").read_text())
    assert m["complete"] and m["parallel"]["world_size"] == 4
    step = m["optimizer_step"]
    key = f"checkpoint_1206_head_sae_common_step{step}"
    entry = dict(
        id=key, title_cn=f"1206 逐头 SAE 第 {step} 步冻结路由审计检查点",
        category="model_checkpoint", kind="training_checkpoint", payload_status="MODEL_STATE_PRESENT",
        projects=["moe-router-execution"], required_projects=[], storage_owner="MoE_Router",
        identity=dict(tokens_seen=m["tokens_seen"], optimizer_step=step, parallel=m["parallel"],
                      files=m["files"], digest_source="producer manifest; state rechecked at audit",
                      parents=["checkpoint_moe_baseline_1b_routing_probe_20261101", "dclm_pair_v1",
                               "tokenizer_qwen3_0p6b_base"], job=job,
                      model="14 Q / 8 KV in L4-L7; head SAE pre-RoPE Q Residual 128->1024 Top-2",
                      loader="release_02/attention.py:BranchA0", resume="model/optimizer/scheduler/geometry/RNG/data lanes",
                      use_boundary="partial trained checkpoint"),
        source_paths=[str(checkpoint / "manifest.json")],
        locations=[dict(path=str(checkpoint), expected="directory", required=True,
                        probes=[dict(path=name, expected="file", required=True)
                                for name in ["manifest.json", *[f["path"] for f in m["files"]]]])],
    )
    before = catalog.read_text()
    if f'"id": "{key}"' not in before:
        line = '  "assets": [\n'
        assert before.count(line) == 1
        block = "\n".join("    " + s for s in json.dumps(entry, ensure_ascii=False, indent=2).splitlines())
        after = before.replace(line, line + block + ",\n", 1)
        with tempfile.NamedTemporaryFile(mode="w", dir=catalog.parent, delete=False) as f:
            f.write(after)
        staged = Path(f.name)
        if catalog.read_text() != before:
            staged.unlink()
            raise RuntimeError("The catalog changed concurrently. Retry registration.")
        staged.chmod(catalog.stat().st_mode & 0o777)
        staged.replace(catalog)
    print(key)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--catalog", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--job", default="pt-mbwfpuhe")
    a = p.parse_args()
    register(a.catalog, a.checkpoint, a.job)

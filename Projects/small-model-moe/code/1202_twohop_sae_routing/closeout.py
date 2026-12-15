"""Register produced small-network checkpoints and verify the user-facing result package."""
import argparse
import csv
import hashlib
import json
import re
import zipfile
from pathlib import Path
from PIL import Image
from dispatch import ROOT, CODE, save


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def register():
    patterns = [
        ("a_retrieval","A/explicit_*/adapter.pt","generated first hop, L12-17 QKV rank 16"),
        ("a_dual", "A/dual_*/adapter.pt", "active two-softmax at L13 and L15, trained explicit lookup"),
        ("a_implicit","A/implicit_*/adapter.pt","A1 implicit control"),
        ("a_experts","A/A2_suffix/*/*.pt","suffix-conditioned A2; per-run config supplies adapter type and seed"),
        ("b_dictionary","B/lookup_seed*/fresh_SAE*.pt","trained checkpoint headwise OV residual write, nonzero token positions"),
        ("b_token_predictor","B/lookup_seed*/probe*.pt","one-layer causal feature forecast or last-position control"),
        ("b_step_predictor","B/lookup_seed*/step_level/probe*.pt","one-layer causal step-feature forecast or last-step control"),
        ("b_active_sae","B/dualactual_seed*/fresh_SAE*.pt","literal trained dual branch writes, matched checkpoint and layer"),
        ("b_active_probe","B/dualactual_seed*/probe*.pt","trained causal token-feature forecaster on actual lower branch"),
        ("b_active_step","B/dualactual_seed*/step_level/probe*.pt","step feature forecaster on actual lower branch"),
        ("b_ot_step","B/ot_step_probe/L*.pt","official SAE at unedited OpenThoughts step ends; discovery families only"),
        ("c_dictionary","C/*_s*/sae.pt","fresh TopK-16/2048 after warmup, native noninitial contributions"),
        ("c_router","C/*_s*/routers.pt","C1/C2 trained-only masks and sphere centroids"),
        ("c_warmup","C/*_s*/warm.pt","shared warmup weights"),
        ("c_experts","C/*_s*/*/latest.pt","updated bank, see adjacent config and FP32 test records"),
    ]
    assets=[]
    for kind, glob, hook in patterns:
        for path in sorted(ROOT.glob(glob)):
            if kind=="a_experts" and path.stem=="resume" and (path.parent/"adapter.pt").exists():
                continue
            key=path.relative_to(ROOT).as_posix()
            name=re.sub(r"[^a-z0-9]+","_",key.lower()).strip("_")
            assets.append(dict(id="e02_1202_"+name, category="checkpoint", title_cn=key, payload_status="MODEL_STATE_PRESENT",
                               locations=[dict(path=str(path),expected="file")], parent_experiment=kind,
                               interface=hook,sha256=digest(path),bytes=path.stat().st_size))
    save(ROOT/"receipts/outputs_catalog.json",dict(schema_version=1,projects=[],assets=assets))
    return assets


def package():
    figures = sorted(ROOT.glob("fig[1-4]*.png"))
    if len(figures)!=4:
        raise ValueError(f"Expected four figures, found {figures}")
    deliver = [ROOT/"summary_1202_cn.md",ROOT/"cases_1202_cn.md"]
    quality=[]
    for img in figures:
        pdf=img.with_suffix(".pdf")
        with Image.open(img) as im:
            dpi=im.info.get("dpi",(0,0))
            if min(dpi)<299 or min(im.size)<800:raise ValueError((str(img),dpi,im.size))
            quality.append(dict(file=img.name,dpi=dpi,pixels=im.size))
        with pdf.open("rb") as f:
            if f.read(5)!=b"%PDF-":raise ValueError(pdf)
        deliver.extend([img,pdf])
    if not all(p.is_file() and p.stat().st_size>0 for p in deliver):
        raise ValueError("Missing deliverable")
    assets=register()
    file=ROOT/"receipts/deliverables_integrity.json"
    save(file,dict(figures=quality,checked_files={p.name:digest(p) for p in deliver},checkpoint_assets=len(assets)))
    support = set()
    for glob in ("A/*.csv","A/*.md","B/*summary*.csv","B/*report*.md","B/*cases*.md",
                 "B/natural_top_features.jsonl","B/natural_unique_audit.json","B/natural_selected.jsonl","B/natural_differential_capture.csv","B/summary_metrics_ci.csv","C/*.csv","C/*.md","C/natural/*.csv","C/natural/*.md",
                 "C/natural/*examples.jsonl","C/natural_transfer/*.json","C/natural/step_edges/*.csv","A/panel_audit.json","B/*map*.png","B/*map*.pdf","B/maps/*.png","B/maps/*.pdf",
                 "B/lookup_seed17/map*.json","receipts/*integrity.json","receipts/*certificate*.md"):
        support.update(ROOT.glob(glob))
    support.update(ROOT.glob("B/case_map_*.png"))
    support.update(ROOT.glob("B/case_map_*.pdf"))
    support.update(ROOT.glob("B/case_maps/*.png"))
    support.update(ROOT.glob("B/case_maps/*.pdf"))
    support.update(ROOT.glob("B/lookup_seed17/*/*.png"))
    tmp=ROOT/"1202_报告与核心证据.partial"
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=4) as out:
        for path in sorted(set(deliver)|support):
            out.write(path,path.relative_to(ROOT))
    with zipfile.ZipFile(tmp) as out:
        if out.testzip():raise ValueError("Corrupt archive")
    tmp.replace(ROOT/"1202_报告与核心证据.zip")
    print(f"{len(assets)} assets, {len(deliver)} deliverables, {len(support)} supporting files")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--register-only",action="store_true")
    args=parser.parse_args()
    if args.register_only:register()
    else:package()

"""Extract causal behavior, layer representations, and Attention on a pinned panel."""

import argparse
from collections import defaultdict
import csv
import gzip
import importlib.util
import json
from pathlib import Path
import re
import string
import sys

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from spectral_attention import attention_replay, dependency_targets, layer_spectra, span_statistics


EXEC = Path("/data/250010109/MoE_Router/experiments")
QWEN = Path("/mnt/bucket/109_cache_dir/model_cache/Qwen")
CROSS = EXEC / "20261012_qwen3_crosscoder"
A22 = CROSS / "runs/formal_14layer_batchtopk_a22"
QD = QWEN / "SAE-Res-Qwen3.5-2B-Base-W32K-L0_50"
E16 = EXEC / "20260903_a15_13_e16_dclm_final_layer_sae/runs/full-20260903T150734Z/sae_full_final.pt"
BASE = {
    "qwen06": Path("/data/250010109/model_cache/Qwen3-0.6B-Base-official"),
    "qwen35": QWEN / "Qwen3.5-2B-Base",
}
ATTN = {"qwen06": tuple(range(9, 19)), "qwen35": (7, 11, 15, 19)}
LAYER = {"qwen06": tuple(range(9, 19)), "qwen35": (4, 8, 11, 12, 15, 16, 20)}
A22_LAYERS = tuple(range(1, 28, 2))
LEADING_MARKERS = re.compile(r"^\s*(?:(?:wait|so|therefore|thus|hence|now|finally|then)\b[\s,.:!—-]*)+", re.I)
TRAILING_PUNCTUATION = string.whitespace + string.punctuation + "，。；：！？》”“’—"


def dumps(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


def open_model(name):
    present = importlib.util.find_spec
    importlib.util.find_spec = lambda mod, *a, **kw: (
        None if mod.split(".")[0] in {"torchvision", "torchaudio", "librosa", "cv2", "flash_attn",
                                     "flash_attn_2_cuda", "apex", "causal_conv1d", "fla"}
        else present(mod, *a, **kw))
    if name == "qwen35":
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration, apply_rotary_pos_emb
        cls = Qwen3_5ForConditionalGeneration
    else:
        from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM, apply_rotary_pos_emb
        cls = Qwen3ForCausalLM
    model = cls.from_pretrained(BASE[name], local_files_only=True, dtype=torch.bfloat16,
                                attn_implementation="sdpa").to("cuda").eval()
    decoder = model.model.language_model if name == "qwen35" else model.model
    return model, decoder, apply_rotary_pos_emb


def validate_panel(panel):
    for doc in panel:
        text, ids = doc["text"], set()
        previous_end = 0
        for step in doc["steps"]:
            start, end = step["start"], step["end"]
            if (step["id"] in ids or not previous_end <= start < end <= len(text)
                    or step["text"] != text[start:end]):
                raise ValueError(f"Invalid step in {doc['id']}: {step}")
            previous_end = end
            ids.add(step["id"])
        for edge in doc["edges"]:
            if edge["source"] not in ids or edge["target"] not in ids:
                raise ValueError(f"Unknown edge endpoint in {doc['id']}: {edge}")


def overlapping(offsets, start, end):
    return [i for i, (a, b) in enumerate(offsets) if a < end and b > start and b > a]


def step_spans(doc, offsets):
    ranges, pools = [], []
    for step in doc["steps"]:
        start, end = step["start"], step["end"]
        tokens = overlapping(offsets, start, end)
        if not tokens:
            raise ValueError(f"No tokens for {doc['id']} step {step['id']}")
        text = step["text"]
        marker = LEADING_MARKERS.match(text)
        begin = start + marker.end() if marker else start
        core = overlapping(offsets, begin, end) or tokens
        ending = start + len(text.rstrip(TRAILING_PUNCTUATION))
        final = (overlapping(offsets, start, ending) or tokens)[-1]
        ranges.append((tokens[0], tokens[-1] + 1))
        pools.append((core, final))
    return np.asarray(ranges).T, pools


def next_nll(head, output, ids, positions):
    parts = []
    for k in positions.split(160):
        logits = head(output[0, k - 1]).float()
        parts.append(F.cross_entropy(logits, ids[0, k], reduction="none"))
    return torch.cat(parts)


def evaluate_probe(tokenizer, decoder, head, probe):
    scores, counts = [], []
    for option in probe["options"]:
        prefix = probe["prompt"]
        enc = tokenizer.encode(prefix + option, add_special_tokens=False)
        indices = [i for i in overlapping(enc.offsets, len(prefix), len(prefix + option)) if i > 0]
        if not indices:
            raise ValueError("A behavior option requires scored suffix tokens")
        ids = torch.tensor([enc.ids], device="cuda")
        hidden = decoder(input_ids=ids, use_cache=False).last_hidden_state
        nll = next_nll(head, hidden, ids, torch.tensor(indices, device="cuda"))
        counts.append(len(indices))
        scores.append(float(nll.sum()))
    avg = np.asarray(scores) / np.asarray(counts)
    predicted = int(np.argmin(avg))
    raw_predicted = int(np.argmin(scores))
    ordered = sorted(float(v) for v in avg)
    return {"choice": predicted, "sum_choice": raw_predicted, "nll_mean": avg.tolist(),
            "nll_sum": scores, "token_counts": counts, "margin_nat_per_token": ordered[1] - ordered[0],
            "correct": predicted == probe["gold"]}


class Dictionaries:
    def __init__(self, model, scope_path, a22_path, e16_path):
        self.model = model
        self.scope = {}
        if model == "qwen35":
            for layer in LAYER[model]:
                self.scope[layer] = torch.load(scope_path / f"layer{layer}.sae.pt", weights_only=True,
                                               map_location="cpu", mmap=True)
        else:
            sys.path.insert(0, str(CROSS))
            from crosscoder.batchtopk_a18 import BatchTopKCrossCoder
            from crosscoder.model import CrossCoderConfig
            payload = torch.load(a22_path, map_location="cpu", mmap=True, weights_only=False)
            state = payload["crosscoder"]
            self.crosscoder = BatchTopKCrossCoder(CrossCoderConfig(n_layers=14, hidden_size=1024, dict_size=16384),
                                                    device="meta", compute_dtype="bfloat16")
            self.crosscoder.load_state_dict(state, assign=True)
            self.crosscoder.to("cuda").eval()
            norm = json.loads((A22 / "normalization.json").read_text())
            self.mean = torch.tensor(norm["train_mean"], device="cuda")
            self.scale = torch.tensor(norm["rms"], device="cuda")[:, None]
            del payload, state
            self.e16 = torch.load(e16_path, map_location="cuda", weights_only=True)["state_dict"]

    def cross(self, captured, selected):
        values = torch.stack([captured[layer][selected].float() for layer in A22_LAYERS], 1)
        scaled = (values - self.mean) / self.scale
        out = self.crosscoder(scaled, use_threshold=True)
        recon = out.reconstruction.float() * self.scale + self.mean
        return {layer: recon[:, i] for i, layer in enumerate(A22_LAYERS)}, out.z

    def reconstruct(self, layer, selected, x, cross, pre_mlp):
        if self.model == "qwen06":
            if layer != 27:
                return cross.get(layer), None
            weight = self.e16
            scores = F.linear(pre_mlp[selected].float(), weight["encoder.weight"], weight["encoder.bias"])
            value, atom = scores.relu().topk(32)
            recon = F.linear(torch.zeros_like(scores).scatter_(1, atom, value),
                             weight["decoder.weight"], weight["decoder.bias"])
            return recon, None
        sae = self.scope[layer]
        weights = {key: tensor.to("cuda") if tensor.device.type == "cpu" else tensor for key, tensor in sae.items()}
        self.scope[layer] = weights
        scores = F.linear(x, weights["W_enc"], weights["b_enc"])
        value, atom = scores.topk(50)
        raw = torch.zeros_like(scores).scatter_(1, atom, value)
        recon = F.linear(raw, weights["W_dec"], weights["b_dec"])
        return recon, (value, atom, weights["b_dec"], float((value[:, -1] < 0).float().mean()))


def register_hooks(decoder, layers, attention_layers, capture, attn_inputs, attn_outputs, pre_mlp):
    def hooks(index):
        def output(_, _args, value):
            capture[index] = (value[0] if isinstance(value, tuple) else value)[0].detach()
        return output

    def attn(index):
        def capture_input(_module, args, kwargs):
            x = kwargs.get("hidden_states")
            attn_inputs[index] = (args[0] if x is None else x, kwargs["position_embeddings"])
        return capture_input

    result = [decoder.layers[index].register_forward_hook(hooks(index)) for index in layers]
    result.extend(decoder.layers[i].self_attn.register_forward_pre_hook(attn(i), with_kwargs=True)
                  for i in attention_layers)
    def native(index):
        def capture_output(_module, _args, result):
            attn_outputs[index] = (result[0] if isinstance(result, tuple) else result)[0].detach()
        return capture_output
    result.extend(decoder.layers[i].self_attn.register_forward_hook(native(i)) for i in attention_layers)
    if 27 in layers:
        result.append(decoder.layers[27].mlp.register_forward_pre_hook(
            lambda module, args: pre_mlp.update(value=args[0][0].detach())))
    return result


def collect_layer(output, pools, x, selected, recon, diagnostic, out_row, document):
    means = torch.stack([x[indices].mean(0) for indices, _ in pools])
    final = torch.stack([x[last] for _, last in pools])
    output["hidden_mean"].append(means.cpu().numpy())
    output["hidden_end"].append(final.cpu().numpy())
    if document["split"] == "discovery":
        positions = np.linspace(0, x.shape[0] - 1, min(x.shape[0], 128), dtype=int)
        output["pca_fit"].append(x[positions].float().cpu().numpy())
        output["pca_fit_domain"].append(np.full(len(positions), document["domain"]))
    if recon is None:
        return
    reference = x[selected]
    error = reference - recon
    index = {token: position for position, token in enumerate(selected)}
    for key, value in (("sae_recon", recon), ("sae_error", error)):
        output[f"{key}_mean"].append(torch.stack(
            [value[[index[i] for i in indices]].mean(0) for indices, _ in pools]).cpu().numpy())
        output[f"{key}_end"].append(torch.stack(
            [value[index[last]] for _, last in pools]).cpu().numpy())
    for key, values in (("sae_energy", reference.square().sum(-1)),
                        ("sae_error_energy", error.square().sum(-1))):
        output[key].append(np.array([float(values[[index[i] for i in indices]].sum()) for indices, _ in pools]))
    if diagnostic is not None:
        value, atom, bias, negative = diagnostic
        out_row["sae_rank50_negative_fraction"] = negative
        output["sae_position_values"].append(value.cpu().numpy())
        output["sae_position_atoms"].append(atom.cpu().numpy().astype(np.uint16))
        output["sae_position_decode"].append((recon - bias).cpu().numpy())
        output["sae_position_reference"].append(reference.cpu().numpy())
        output["sae_position_split"].append(np.full(len(selected), document["split"] == "holdout"))
        output["sae_position_document"].append(np.full(len(selected), document["id"]))


def write_components(out, name, layer, data, dictionaries):
    if "sae_position_values" not in data:
        return
    values = np.concatenate(data.pop("sae_position_values"))
    atoms = np.concatenate(data.pop("sae_position_atoms"))
    decoded = np.concatenate(data.pop("sae_position_decode"))
    ref = np.concatenate(data.pop("sae_position_reference"))
    split = np.concatenate(data.pop("sae_position_split"))
    documents = np.concatenate(data.pop("sae_position_document"))
    from representation_analysis import conditions
    _, bases, _ = conditions(np.concatenate(data["pca_fit"]), 1130)
    basis = torch.from_numpy(bases["minus_top_64"]).cuda().float()
    decoder = dictionaries.scope[layer]["W_dec"]
    projected_directions = decoder.T @ basis.T
    power = decoder.square().sum(0)
    full_row, common_row = [], []
    for start in range(0, len(values), 2048):
        selection = slice(start, start + 2048)
        weighted = torch.from_numpy(values[selection]).cuda().square()
        indices = torch.from_numpy(atoms[selection].astype(np.int64)).cuda()
        final = torch.from_numpy(decoded[selection]).cuda()
        full = final.square().sum(-1)
        diagonal = (power[indices] * weighted).sum(1)
        projection = final @ basis.T
        reference = torch.from_numpy(ref[selection]).cuda()
        full_row.append(torch.stack((reference.square().sum(-1), full, diagonal, full - diagonal), 1).cpu().numpy())
        pc_power = projected_directions.square().cumsum(-1)
        for rank in (1, 4, 16, 64):
            diag_pc = (pc_power[:, rank - 1][indices] * weighted).sum(-1)
            energy_pc = projection[:, :rank].square().sum(-1)
            common_row.append(np.stack((np.arange(start, start + len(final)), np.full(len(final), rank),
                                        energy_pc.cpu().numpy(), diag_pc.cpu().numpy()), axis=1))
    np.savez_compressed(out / f"{name}_L{layer:02d}_decode_components.npz",
                        projected_direction_coords=projected_directions.cpu().numpy(),
                        basis=basis.cpu().numpy(), atom_ids=atoms, z=values,
                        holdout=split, documents=documents,
                        full_power=np.concatenate(full_row), common_power=np.concatenate(common_row))


@torch.inference_mode()
def run(args):
    panel = [json.loads(row) for row in args.panel.read_text().splitlines() if row]
    if args.limit:
        panel = panel[:args.limit]
    validate_panel(panel)
    model, decoder, rotate = open_model(args.model)
    tokenizer = Tokenizer.from_file(str(BASE[args.model] / "tokenizer.json"))
    attention_layers = ATTN[args.model]
    layers = LAYER[args.model]
    capture_layers = sorted(set(layers) | (set(A22_LAYERS) if args.model == "qwen06" else set()))
    gated = args.model == "qwen35"
    modules = {layer: decoder.layers[layer].self_attn for layer in attention_layers}
    specs = {layer: layer_spectra(module, gated) for layer, module in modules.items()}
    dictionaries = Dictionaries(args.model, QD, A22 / "checkpoint_000999997440.pt", E16)
    capture, pre_mlp, attention, native_outputs = {}, {}, {}, {}
    handles = register_hooks(decoder, capture_layers, attention_layers, capture, attention, native_outputs, pre_mlp)
    arrays = {layer: defaultdict(list) for layer in layers}
    args.out.mkdir(parents=True, exist_ok=False)
    sources = args.out / "token_alignment.jsonl"
    behavior = args.out / "behavior.jsonl"
    case_path = args.out / "attention_cases.jsonl"
    verification = args.out / "attention_numeric_audit.jsonl"
    attention_csv = args.out / "attention_rows.csv.gz"
    spectra_json = {str(layer): [item[3] for item in factors] for layer, factors in specs.items()}
    (args.out / "spectra.json").write_text(dumps(spectra_json))
    with (sources.open("x") as mapping, behavior.open("x") as behavior_out, case_path.open("x") as case_out,
          verification.open("x") as check, gzip.open(attention_csv, "xt", compresslevel=3) as attn_out):
        attn_writer = None
        for document in panel:
            enc = tokenizer.encode(document["text"], add_special_tokens=False)
            ids = torch.tensor([enc.ids], device="cuda")
            aligned, pools = step_spans(document, enc.offsets)
            starts, ends = aligned
            query_positions = [int(start - 1) for start in starts]
            for index, step in enumerate(document["steps"]):
                for probe in document.get("probes", []):
                    end = probe.get("prefix_end")
                    if (probe["step_id"] == step["id"] and isinstance(end, int)
                            and step["start"] <= end <= step["end"] and probe["prompt"] == document["text"][:end]):
                        before = [i for i, (a, b) in enumerate(enc.offsets) if 0 <= a < b <= end]
                        if before:
                            query_positions[index] = before[-1]
                            break
            targets = dependency_targets(document, starts, ends, query_positions)
            queries = sorted({query_positions[j] for _, j, _, _, _ in targets} |
                             {query_positions[m[4]] for _, _, _, _, m in targets if m})
            capture.clear()
            attention.clear()
            native_outputs.clear()
            pre_mlp.clear()
            hidden = decoder(input_ids=ids, use_cache=False).last_hidden_state
            nll = next_nll(model.lm_head, hidden, ids, torch.arange(1, len(enc.ids), device="cuda"))
            selected = sorted({position for core, final in pools for position in [*core, final]})
            cross = dictionaries.cross(capture, selected)[0] if args.model == "qwen06" else {}
            out_row = {"id": document["id"], "split": document["split"], "tokens": len(enc.ids),
                       "offsets": [[a, b] for a, b in enc.offsets], "token_ids": enc.ids, "steps": []}
            for step, start, end in zip(document["steps"], starts, ends):
                if end > max(1, start):
                    vals = nll[max(1, start) - 1:end - 1]
                    row = {"doc_id": document["id"], "family": document["family"], "split": document["split"],
                           "dataset": document["dataset"], "model": args.model, "step_id": step["id"],
                           "operation": step["operation"], "teacher_forced_nll": float(vals.mean()),
                           "target_tokens": len(vals), "start": int(start), "end": int(end), "text": step["text"]}
                    out_row["steps"].append(row)
            for layer in layers:
                x = capture[layer].float()
                recon, diag = dictionaries.reconstruct(layer, selected, x[selected], cross, pre_mlp.get("value"))
                collect_layer(arrays[layer], pools, x, selected, recon, diag, out_row, document)
                arrays[layer]["step_token_start"].append(starts)
                arrays[layer]["step_token_end"].append(ends)
            probe_ids = {probe["step_id"] for probe in document.get("probes", [])}
            for layer, module in modules.items():
                if not queries:
                    continue
                x, positions = attention[layer]
                probabilities, audit, gate = attention_replay(module, x, positions, queries, rotate, specs[layer], gated)
                p_native, v_native = probabilities["native"]
                raw = p_native @ v_native.repeat_interleave(module.num_key_value_groups, dim=0)
                raw = raw.transpose(0, 1).flatten(1)
                if gate is not None:
                    raw = raw * gate[0]
                replayed = F.linear(raw, module.o_proj.weight.float())
                expected = native_outputs[layer][queries].float()
                native_error = float((expected - replayed).norm() / expected.norm().clamp_min(1e-12))
                if not np.isfinite(native_error) or native_error > 0.03:
                    raise ArithmeticError(f"Native Attention replay diverged at {document['id']} L{layer}: {native_error}")
                check.write(dumps({"doc_id": document["id"], "layer": layer, "cuts": audit,
                                   "native_output_relative_rmse": native_error}) + "\n")
                token_text = [document["text"][a:b] for a, b in enc.offsets]
                rows, cases = span_statistics(document, starts, ends, token_text, layer, module, probabilities,
                                               gate, targets, queries, query_positions, args.model, probe_ids)
                if rows and attn_writer is None:
                    attn_writer = csv.DictWriter(attn_out, fieldnames=list(rows[0]))
                    attn_writer.writeheader()
                if rows:
                    attn_writer.writerows(rows)
                for case in cases:
                    case_out.write(dumps(case) + "\n")
            # For option suffixes only, the decoder runs with representation capture hooks removed.
            for handle in handles:
                handle.remove()
            for probe in document.get("probes", []):
                result = evaluate_probe(tokenizer, decoder, model.lm_head, probe)
                behavior_out.write(dumps({"doc_id": document["id"], "dataset": document["dataset"],
                                         "family": document["family"], "split": document["split"],
                                         "model": args.model, **probe, **result}) + "\n")
            handles = register_hooks(decoder, capture_layers, attention_layers, capture, attention, native_outputs, pre_mlp)
            mapping.write(dumps(out_row) + "\n")
            if args.model == "qwen06":
                source = pre_mlp["value"].float()
                recon, _ = dictionaries.reconstruct(27, selected, capture[27][selected], {}, source)
                with (args.out / "e16_l27.jsonl").open("a") as stream:
                    delta = (source[selected] - recon).square().sum()
                    stream.write(dumps({"id": document["id"], "tokens": len(selected),
                                        "residual_energy_share": float(delta / source[selected].square().sum())}) + "\n")
            print(args.model, document["id"], len(enc.ids), len(targets), len(probe_ids), flush=True)
    for layer, data in arrays.items():
        if not args.limit:
            write_components(args.out, args.model, layer, data, dictionaries)
        trimmed = {key: np.concatenate(values) for key, values in data.items() if not key.startswith("sae_position_")}
        np.savez(args.out / f"L{layer:02d}.npz", **trimmed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=BASE)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args)


if __name__ == "__main__":
    main()

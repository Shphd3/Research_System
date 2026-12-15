"""Build teacher/plain and generated-scratchpad variants of the immutable 1201 panel."""
import numpy as np
import torch
from pathlib import Path

from a_model import LEGACY
from split_model import MODEL
from tokenizers import Tokenizer

ROOT = Path("/data/250010109/MoE_Router/experiments/1201_spectral_training/data")
OUT = ROOT.parent.parent / "1202_twohop_sae_routing" / "A"
TOK = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
def tokens(text):
    return TOK.encode(text, add_special_tokens=False).ids
DIGITS = np.array([tokens(str(i))[0] for i in range(4)])
ANSWERS = np.array([tokens(" " + c)[0] for c in "LMNP"])
UF, ZF, YF = tokens(" u ="), tokens(" z ="), tokens(" answer =")
assert all(len(tokens(str(i))) == 1 for i in range(4))


def inputs(rows, mode, middle=None, family_hint=False, include_answer_marker=False):
    base = rows["input_ids"]
    # Source panels all end with the same " =" token. Keep it as a delimiter.
    pieces = [base]
    if family_hint:
        cols = [tokens(" family " + c) for c in ("red", "blue", "green", "black")]
        assert len(set(map(len, cols))) == 1
        pieces.append(np.asarray(cols)[rows["family"]])
    n = len(base)
    suffix = UF if mode == "explicit" else ZF
    pieces.append(np.tile(suffix, (n, 1)))
    u_at = sum(x.shape[1] for x in pieces) - 1
    positions = [np.full(n, u_at)]
    if mode == "explicit" and middle is not None:
        pieces.extend([DIGITS[middle, None], np.tile(ZF, (n, 1))])
        positions.append(np.full(n, sum(x.shape[1] for x in pieces) - 1))
    if include_answer_marker:
        pieces.append(np.tile(YF, (n, 1)))
    return np.concatenate(pieces, axis=1), np.stack(positions, axis=1)


class Dataset:
    def __init__(self, split, variant="", distance=0):
        self.split, self.variant, self.distance = split, variant, distance
        path = ROOT / (split + ("_" + variant if variant else "") + ".npz")
        with np.load(path) as data:
            self.d = {k: data[k] for k in data.files if k != "choices"}
        if not np.all(self.d["lengths"] == self.d["input_ids"].shape[1]):
            raise ValueError("Expected fixed length unpadded rows")
        if distance:
            assert distance in (128, 256)
            with np.load(ROOT / (split + "_long.npz")) as long:
                with np.load(ROOT / (split + ".npz")) as short:
                    n = (short["input_ids"][0] != long["input_ids"][0,:short["input_ids"].shape[1]]).nonzero()[0][0]
                filler = long["input_ids"][:, n:n+128]
            if distance == 256:
                # Same number-token distribution; second block uses reversed row order.
                second = filler.reshape(len(filler), 16, 8)[:, ::-1].reshape(len(filler),128)
                filler = np.concatenate([filler, second], 1)
            ids = self.d["input_ids"]
            self.d["input_ids"] = np.concatenate([ids[:,:n], filler, ids[:,n:]], 1)
            self.d["lengths"] += distance
            self.d["distance"] += distance
            if n <= np.max(self.d["evidence_pos"]):
                raise ValueError("Distractors must follow all evidence tables")

    def take(self, i):
        return {k: v[i] for k,v in self.d.items()}

    def __len__(self):
        return len(self.d["middle"])


def tensor(x, device):
    return torch.as_tensor(x, device=device, dtype=torch.long)

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

from expert import Predictor
from model import _apply_rope

_PREDICTOR_ARMS = frozenset({"dense", "one", "grid1", "gridpast1", "gridpast"})
_HYBRID_SPACES = frozenset({"p60", "p67", "p0", "w4"})
_HYBRID_MODES = frozenset({"learn", "always", "prob"})
_STUDY_KINDS = frozenset({"static", "count", "center", "post", "surprise", "signal", "select"})
_STUDY_SUBS = frozenset({"dense", "gridpast1", "gridpast"})
_ASSOC_WRITES = frozenset({"select", "post", "count"})
_ASSOC_KEYS = frozenset({"prev", "event", "both"})
_ASSOC_POOLS = frozenset({"raw", "center", "tied"})
_ASSOC_SUBS = frozenset({"dense", "gridpast1", "gridpast"})
_ASSOC_FORBIDDEN_HOOKS = ("context_features", "context_fit", "recall_fit")
_OPERATOR_WRITES = frozenset({"gated", "post", "sig", "flat"})
_OPERATOR_QUERIES = frozenset({"both", "diff", "local"})
_OPERATOR_INITS = frozenset({"unit", "free", "fixed"})
_OPERATOR_SUBS = frozenset({"dense", "gridpast1", "gridpast"})
_FEATURE_WRITES = frozenset({"post", "select", "count", "sig", "gated", "signp", "gatep"})
_FEATURE_CONDS = frozenset({"hidden", "lag", "both", "static"})
_FEATURE_MAPS = frozenset({"relu", "top16", "top32", "joint16", "joint32", "signed"})
_FEATURE_SUBS = frozenset({"dense", "gridpast1", "gridpast"})
_FEATURE_EXPERTS = 4
_FEATURE_LAG_WINDOW = 9
_FAIR_BALANCES = frozenset({"raw", "bal", "aux"})
_GROUPED_STYLES = frozenset({"top", "parallel", "pair", "global", "pooled", "coarse"})
_GROUPED_WEIGHTS = frozenset({"soft", "sig"})
_STUDY_RMS_EPS = 1e-5
_OP_LAG_WINDOW = 9


def _get_hybrid_cls():
    """Lazily import Hybrid so Predictor-only bundles without hybrid.py stay usable."""
    try:
        from hybrid import Hybrid
    except ImportError:
        return None
    return Hybrid


def _get_study_cls():
    """Lazily import Study so Predictor-only bundles without study.py stay usable."""
    try:
        from study import Study
    except ImportError:
        return None
    return Study


def _get_assoc_cls():
    """Lazily import Associative so minimal bundles without associative.py stay usable."""
    try:
        from associative import Associative
    except ImportError:
        return None
    return Associative


def _get_operator_cls():
    """Lazily import OperatorMemory so minimal bundles without operator_memory.py stay usable."""
    try:
        from operator_memory import OperatorMemory
    except ImportError:
        return None
    return OperatorMemory


def _get_feature_cls():
    """Lazily import FeatureMemory so minimal bundles without feature_memory.py stay usable."""
    try:
        from feature_memory import FeatureMemory
    except ImportError:
        return None
    return FeatureMemory


def _get_fair_cls():
    """Lazily import FairLayers so minimal bundles without fair_layers.py stay usable."""
    try:
        from fair_layers import FairLayers
    except ImportError:
        return None
    return FairLayers


def _get_grouped_cls():
    """Lazily import GroupedLayers so minimal bundles without grouped_layers.py stay usable."""
    try:
        from grouped_layers import GroupedLayers
    except ImportError:
        return None
    return GroupedLayers


def _resolve_head_arm(model: Predictor, is_fair: bool, is_grouped: bool = False) -> str:
    if is_grouped:
        head_arm = getattr(model, "head_arm", None)
        if isinstance(head_arm, str) and head_arm:
            return head_arm
        arm = str(model.arm)
        body = arm[len("aligned_") :] if arm.startswith("aligned_") else arm
        if body.startswith("grouped_"):
            parts = body.split("_", 6)
            if (
                len(parts) == 7
                and parts[1].isdigit()
                and not parts[1].startswith("0")
                and parts[2] in _GROUPED_STYLES
                and parts[3] == "plain"
                and parts[4] in _FAIR_BALANCES
                and parts[5] in _GROUPED_WEIGHTS
                and parts[6]
            ):
                return parts[6]
        return body
    if is_fair:
        head_arm = getattr(model, "head_arm", None)
        if isinstance(head_arm, str) and head_arm:
            return head_arm
        arm = str(model.arm)
        while True:
            if arm.startswith("aligned_"):
                arm = arm[len("aligned_") :]
            elif arm.startswith("fair_top_plain_"):
                parts = arm.split("_", 4)
                if len(parts) == 5 and parts[3] in _FAIR_BALANCES and parts[4]:
                    arm = parts[4]
                else:
                    break
            elif arm.startswith("fair_"):
                arm = arm[len("fair_") :]
            else:
                break
        return arm
    arm = str(model.arm)
    return arm[len("aligned_") :] if arm.startswith("aligned_") else arm


class Decoder:
    """Incremental O(T)-per-step KV-cached online decoder for eval-mode Predictor, Hybrid, Study, OperatorMemory, and FairLayers wrappers.

    Supports:
    - Exact ``Predictor`` with arm in ``('dense', 'one', 'grid1', 'gridpast1', 'gridpast')``.
    - Exact ``Hybrid`` with ``sub='gridpast1'``, window in ``('p60', 'p67', 'p0', 'w4')``,
      strength mode in ``('learn', 'always', 'prob')``, and ``editors >= 0``.
    - Exact ``Study`` with kind in ``('static', 'count', 'center', 'post', 'surprise', 'signal', 'select')``,
      ``sub`` in ``('dense', 'gridpast1', 'gridpast')``, and any valid ``E`` dividing ``K``.
    - Exact ``OperatorMemory`` with ``operator_{gated|post|sig|flat}_{both|diff|local}_{unit|free|fixed}_{E}_{K}_{dense|gridpast1|gridpast}``.
    - Exact ``FeatureMemory`` with ``feature_{post|select|count|sig|gated|signp|gatep}_{hidden|lag|both|static}_{relu|top16|top32|joint16|joint32|signed}_{M}_{K}_{dense|gridpast1|gridpast}``.
    - ``FairLayers`` first in MRO wrapping exact ``Predictor``, ``Study``, ``OperatorMemory``, or ``FeatureMemory``
      with ``style='top'`` and ``feature='plain'``.
    - ``GroupedLayers`` first in MRO wrapping exact ``Predictor``, ``Study``, ``OperatorMemory``, or ``FeatureMemory``
      with ``feature='plain'`` and any supported grouped style/balance/weight.

    Exposes ``last_ffn_routes`` (a ``dict[int, dict[str, Tensor]]`` keyed by block ``layer_idx``
    with detached ``"gate"`` and ``"mask"`` tensors from the latest ``step()``, cleared on
    ``reset()`` without retaining history).

    Caches rotated per-layer K/V, projected memory keys ``mem_k([h_t, h_{t-1}])``,
    previous-step unedited public log-probs and pre-feedback attention, plus
    lightweight preallocated per-step state for Hybrid, Study, or OperatorMemory without
    materializing any ``T x T`` or ``V x T`` matrix.
    """

    def __init__(
        self,
        model: Predictor,
        batch_size: int,
        bias: float = 0.0,
        edit: bool = True,
    ) -> None:
        cls = type(model)
        is_fair = False
        is_grouped = False
        is_predictor = cls is Predictor
        is_hybrid = False
        is_study = False
        is_assoc = False
        is_operator = False
        is_feature = False

        if not is_predictor:
            hybrid_cls = _get_hybrid_cls()
            if hybrid_cls is not None and cls is hybrid_cls:
                is_hybrid = True
            else:
                study_cls = _get_study_cls()
                assoc_cls = _get_assoc_cls()
                if study_cls is not None and cls is study_cls:
                    is_study = True
                elif assoc_cls is not None and cls is assoc_cls:
                    is_assoc = True
                else:
                    operator_cls = _get_operator_cls()
                    if operator_cls is not None and cls is operator_cls:
                        is_operator = True
                    else:
                        feature_cls = _get_feature_cls()
                        if feature_cls is not None and cls is feature_cls:
                            is_feature = True
                        else:
                            fair_cls = _get_fair_cls()
                            if (
                                fair_cls is not None
                                and len(cls.__bases__) == 2
                                and cls.__bases__[0] is fair_cls
                                and not hasattr(model, "fair_groups")
                            ):
                                base_cls = cls.__bases__[1]
                                if base_cls is Predictor:
                                    is_fair = True
                                    is_predictor = True
                                elif study_cls is not None and base_cls is study_cls:
                                    is_fair = True
                                    is_study = True
                                elif assoc_cls is not None and base_cls is assoc_cls:
                                    is_fair = True
                                    is_assoc = True
                                elif operator_cls is not None and base_cls is operator_cls:
                                    is_fair = True
                                    is_operator = True
                                elif feature_cls is not None and base_cls is feature_cls:
                                    is_fair = True
                                    is_feature = True
                            else:
                                grouped_cls = _get_grouped_cls()
                                if (
                                    grouped_cls is not None
                                    and len(cls.__bases__) == 2
                                    and cls.__bases__[0] is grouped_cls
                                ):
                                    base_cls = cls.__bases__[1]
                                    if base_cls is Predictor:
                                        is_grouped = True
                                        is_predictor = True
                                    elif study_cls is not None and base_cls is study_cls:
                                        is_grouped = True
                                        is_study = True
                                    elif assoc_cls is not None and base_cls is assoc_cls:
                                        is_grouped = True
                                        is_assoc = True
                                    elif operator_cls is not None and base_cls is operator_cls:
                                        is_grouped = True
                                        is_operator = True
                                    elif feature_cls is not None and base_cls is feature_cls:
                                        is_grouped = True
                                        is_feature = True

        if not (is_predictor or is_hybrid or is_study or is_assoc or is_operator or is_feature):
            raise TypeError(
                f"Decoder requires an exact Predictor, Hybrid, Study, Associative, OperatorMemory, FeatureMemory, "
                f"or FairLayers/GroupedLayers wrapper around Predictor/Study/Associative/OperatorMemory/FeatureMemory, got {cls.__name__}"
            )
        if model.training:
            raise RuntimeError("Decoder requires model in eval mode")
        if hasattr(model, "compatibility"):
            raise ValueError("Decoder does not support custom compatibility hooks")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError(f"batch_size must be a positive int, got {batch_size!r}")
        if isinstance(bias, bool) or not isinstance(bias, (int, float)) or not math.isfinite(float(bias)):
            raise ValueError(f"bias must be a finite real number, got {bias!r}")
        if not isinstance(edit, bool):
            raise TypeError(f"edit must be a bool, got {type(edit).__name__}")

        if is_fair:
            if not getattr(model, "_fair_installed", False):
                raise ValueError("FairLayers model must call install_fair() before Decoder")
            if getattr(model, "fair_style", None) != "top":
                raise ValueError(
                    f"Decoder only supports FairLayers style='top', got {getattr(model, 'fair_style', None)!r}"
                )
            if getattr(model, "fair_feature", None) != "plain":
                raise ValueError(
                    f"Decoder only supports FairLayers feature='plain', got {getattr(model, 'fair_feature', None)!r}"
                )
            if getattr(model, "fair_balance", None) not in _FAIR_BALANCES:
                raise ValueError(
                    f"unsupported FairLayers balance {getattr(model, 'fair_balance', None)!r}"
                )
        elif is_grouped:
            if not getattr(model, "_fair_installed", False) or not hasattr(model, "fair_groups"):
                raise ValueError("GroupedLayers model must call install_grouped() before Decoder")
            groups = getattr(model, "fair_groups", None)
            if isinstance(groups, bool) or not isinstance(groups, int) or groups < 1:
                raise ValueError(f"invalid GroupedLayers groups {groups!r}")
            g_style = getattr(model, "fair_style", None)
            if g_style not in _GROUPED_STYLES:
                raise ValueError(f"unsupported GroupedLayers style {g_style!r}")
            if getattr(model, "fair_feature", None) != "plain":
                raise ValueError(
                    f"Decoder only supports GroupedLayers feature='plain', got {getattr(model, 'fair_feature', None)!r}"
                )
            g_balance = getattr(model, "fair_balance", None)
            if g_balance not in _FAIR_BALANCES:
                raise ValueError(f"unsupported GroupedLayers balance {g_balance!r}")
            if g_style == "parallel" and g_balance != "raw":
                raise ValueError(
                    f"unsupported GroupedLayers balance {g_balance!r} with style='parallel'"
                )
            if getattr(model, "fair_weight", None) not in _GROUPED_WEIGHTS:
                raise ValueError(
                    f"unsupported GroupedLayers weight {getattr(model, 'fair_weight', None)!r}"
                )

        head_arm = _resolve_head_arm(model, is_fair, is_grouped)

        if is_predictor:
            if head_arm not in _PREDICTOR_ARMS:
                raise ValueError(
                    f"unsupported Predictor arm {head_arm!r}; expected one of {sorted(_PREDICTOR_ARMS)}"
                )
            if any(getattr(b.attn, "lookback", None) is not None for b in model.blocks):
                raise ValueError("Decoder does not support sliding-window lookback on Predictor")
            kv_starts = tuple(0 for _ in range(model.span))
        elif is_hybrid:
            arm_parts = head_arm.split("_")
            if len(arm_parts) != 6 or arm_parts[0] != "hybrid":
                raise ValueError(f"unsupported Hybrid arm {head_arm!r}")
            _, _, _, space, mode, sub = arm_parts
            if sub != "gridpast1":
                raise ValueError(f"Decoder supports Hybrid sub='gridpast1' only, got {sub!r}")
            if space not in _HYBRID_SPACES:
                raise ValueError(
                    f"unsupported Hybrid window {space!r}; expected one of {sorted(_HYBRID_SPACES)}"
                )
            if mode not in _HYBRID_MODES:
                raise ValueError(
                    f"unsupported Hybrid mode {mode!r}; expected one of {sorted(_HYBRID_MODES)}"
                )
            if model.limited:
                span_at = model.span_at.detach().cpu().tolist()
                kv_starts = tuple(t - int(span_at[t]) for t in range(model.span))
            else:
                kv_starts = tuple(0 for _ in range(model.span))
        elif is_study:
            arm_parts = head_arm.split("_")
            if len(arm_parts) != 5 or arm_parts[0] != "study":
                raise ValueError(f"unsupported Study arm {head_arm!r}")
            _, kind, e_str, k_str, sub = arm_parts
            if kind not in _STUDY_KINDS:
                raise ValueError(
                    f"unsupported Study kind {kind!r}; expected one of {sorted(_STUDY_KINDS)}"
                )
            if sub not in _STUDY_SUBS:
                raise ValueError(
                    f"unsupported Study sub {sub!r}; expected one of {sorted(_STUDY_SUBS)}"
                )
            if (
                not e_str.isdigit()
                or e_str.startswith("0")
                or not k_str.isdigit()
                or k_str.startswith("0")
                or int(k_str) % int(e_str) != 0
            ):
                raise ValueError(f"invalid Study E/K configuration in arm {head_arm!r}")
            if any(getattr(b.attn, "lookback", None) is not None for b in model.blocks):
                raise ValueError("Decoder does not support sliding-window lookback on Study")
            kv_starts = tuple(0 for _ in range(model.span))
        elif is_assoc:
            for hook in _ASSOC_FORBIDDEN_HOOKS:
                if hasattr(model, hook):
                    raise ValueError(f"Decoder does not support Associative hook {hook!r}")
            arm_parts = head_arm.split("_")
            if len(arm_parts) != 7 or arm_parts[0] != "assoc":
                raise ValueError(f"unsupported Associative arm {head_arm!r}")
            _, a_write, a_key, a_pool, e_str, k_str, sub = arm_parts
            if a_write not in _ASSOC_WRITES:
                raise ValueError(
                    f"unsupported Associative write {a_write!r}; expected one of {sorted(_ASSOC_WRITES)}"
                )
            if a_key not in _ASSOC_KEYS:
                raise ValueError(
                    f"unsupported Associative key {a_key!r}; expected one of {sorted(_ASSOC_KEYS)}"
                )
            if a_pool not in _ASSOC_POOLS:
                raise ValueError(
                    f"unsupported Associative pool {a_pool!r}; expected one of {sorted(_ASSOC_POOLS)}"
                )
            if (
                not e_str.isdigit()
                or e_str.startswith("0")
                or int(e_str) < 2
                or not k_str.isdigit()
                or k_str.startswith("0")
            ):
                raise ValueError(f"invalid Associative E/K configuration in arm {head_arm!r}")
            if sub not in _ASSOC_SUBS:
                raise ValueError(
                    f"unsupported Associative sub {sub!r}; expected one of {sorted(_ASSOC_SUBS)}"
                )
            if any(getattr(b.attn, "lookback", None) is not None for b in model.blocks):
                raise ValueError("Decoder does not support sliding-window lookback on Associative")
            kv_starts = tuple(0 for _ in range(model.span))
        elif is_operator:
            arm_parts = head_arm.split("_")
            if len(arm_parts) != 7 or arm_parts[0] != "operator":
                raise ValueError(f"unsupported OperatorMemory arm {head_arm!r}")
            _, op_write, op_query, op_init, e_str, k_str, sub = arm_parts
            if op_write not in _OPERATOR_WRITES:
                raise ValueError(
                    f"unsupported OperatorMemory write {op_write!r}; expected one of {sorted(_OPERATOR_WRITES)}"
                )
            if op_query not in _OPERATOR_QUERIES:
                raise ValueError(
                    f"unsupported OperatorMemory query {op_query!r}; expected one of {sorted(_OPERATOR_QUERIES)}"
                )
            if op_init not in _OPERATOR_INITS:
                raise ValueError(
                    f"unsupported OperatorMemory init {op_init!r}; expected one of {sorted(_OPERATOR_INITS)}"
                )
            if (
                not e_str.isdigit()
                or e_str.startswith("0")
                or not k_str.isdigit()
                or k_str.startswith("0")
            ):
                raise ValueError(f"invalid OperatorMemory E/K configuration in arm {head_arm!r}")
            if sub not in _OPERATOR_SUBS:
                raise ValueError(
                    f"unsupported OperatorMemory sub {sub!r}; expected one of {sorted(_OPERATOR_SUBS)}"
                )
            if any(getattr(b.attn, "lookback", None) is not None for b in model.blocks):
                raise ValueError("Decoder does not support sliding-window lookback on OperatorMemory")
            kv_starts = tuple(0 for _ in range(model.span))
        else:  # is_feature
            arm_parts = head_arm.split("_")
            if len(arm_parts) != 7 or arm_parts[0] != "feature":
                raise ValueError(f"unsupported FeatureMemory arm {head_arm!r}")
            _, fw_write, fw_cond, fw_map, m_str, k_str, sub = arm_parts
            if fw_write not in _FEATURE_WRITES:
                raise ValueError(
                    f"unsupported FeatureMemory write {fw_write!r}; expected one of {sorted(_FEATURE_WRITES)}"
                )
            if fw_cond not in _FEATURE_CONDS:
                raise ValueError(
                    f"unsupported FeatureMemory cond {fw_cond!r}; expected one of {sorted(_FEATURE_CONDS)}"
                )
            if fw_map not in _FEATURE_MAPS:
                raise ValueError(
                    f"unsupported FeatureMemory map {fw_map!r}; expected one of {sorted(_FEATURE_MAPS)}"
                )
            if (
                not m_str.isdigit()
                or m_str.startswith("0")
                or not k_str.isdigit()
                or k_str.startswith("0")
                or int(k_str) % _FEATURE_EXPERTS != 0
            ):
                raise ValueError(f"invalid FeatureMemory M/K configuration in arm {head_arm!r}")
            if sub not in _FEATURE_SUBS:
                raise ValueError(
                    f"unsupported FeatureMemory sub {sub!r}; expected one of {sorted(_FEATURE_SUBS)}"
                )
            if any(getattr(b.attn, "lookback", None) is not None for b in model.blocks):
                raise ValueError("Decoder does not support sliding-window lookback on FeatureMemory")
            kv_starts = tuple(0 for _ in range(model.span))

        self.model = model
        self.batch_size = batch_size
        self.bias = float(bias)
        self.edit_enabled = edit
        self._is_fair = is_fair
        self._is_grouped = is_grouped
        self._is_hybrid = is_hybrid
        self._has_editor = is_hybrid and int(model.editors) > 0
        self._is_study = is_study
        self._study_kind: Optional[str] = model.study_kind if is_study else None
        self._is_assoc = is_assoc
        self._assoc_write: Optional[str] = model.assoc_write if is_assoc else None
        self._assoc_key: Optional[str] = model.assoc_key if is_assoc else None
        self._assoc_pool: Optional[str] = model.assoc_pool if is_assoc else None
        self._is_operator = is_operator
        self._op_write: Optional[str] = model.operator_write if is_operator else None
        self._op_query: Optional[str] = model.operator_query if is_operator else None
        self._is_feature = is_feature
        self._feature_write: Optional[str] = model.feature_write if is_feature else None
        self._feature_cond: Optional[str] = model.feature_cond if is_feature else None

        self._needs_prev_base = (
            (
                is_study
                and self._study_kind in ("center", "post", "surprise", "signal", "select")
            )
            or (is_assoc and self._assoc_write in ("post", "select"))
            or (
                is_operator
                and (
                    self._op_write in ("sig", "post", "gated")
                    or self._op_query in ("diff", "both")
                )
            )
            or (is_feature and self._feature_write != "count")
        )
        self._needs_prev_mem = model.parts > 0 and (
            (is_study and self._study_kind in ("post", "surprise", "signal", "select"))
            or (is_assoc and self._assoc_write in ("post", "select"))
            or (is_operator and self._op_write in ("post", "gated"))
            or (is_feature and self._feature_write in ("post", "select", "gated", "gatep"))
        )
        self._needs_h_prev = (model.parts > 0) or (
            is_assoc and self._assoc_key in ("prev", "both")
        )
        self._kv_starts: tuple[int, ...] = kv_starts
        self._pos = 0

        # Exposed diagnostics for Hybrid, Study, Associative, OperatorMemory, and FeatureMemory (cleared on reset()).
        self.edit_gate: Optional[torch.Tensor] = None
        self.edit_amount: Optional[torch.Tensor] = None
        self.study_gate: Optional[torch.Tensor] = None
        self.study_strength: Optional[torch.Tensor] = None
        self.assoc_keys: Optional[torch.Tensor] = None
        self.assoc_queries: Optional[torch.Tensor] = None
        self.assoc_values: Optional[torch.Tensor] = None
        self.operator_gate: Optional[torch.Tensor] = None
        self.operator_weight: Optional[torch.Tensor] = None
        self.feature_gain: Optional[torch.Tensor] = None
        self.feature_values: Optional[torch.Tensor] = None
        self.feature_state: Optional[torch.Tensor] = None
        self.last_ffn_routes: dict[int, dict[str, torch.Tensor]] = {}

        self._device = model.tok_emb.weight.device
        self._weight_dtype = model.tok_emb.weight.dtype
        bsz = self.batch_size
        span = model.span

        # Pre-allocate Transformer KV cache: [layers, B, heads, span, head_dim].
        self._k_cache = torch.zeros(
            (model.layers, bsz, model.heads, span, model.head_dim),
            dtype=self._weight_dtype,
            device=self._device,
        )
        self._v_cache = torch.zeros(
            (model.layers, bsz, model.heads, span, model.head_dim),
            dtype=self._weight_dtype,
            device=self._device,
        )
        self._caches: list[torch.Tensor] = [self._k_cache, self._v_cache]

        has_prev_base = False
        if model.parts > 0:
            self._tokens = torch.zeros((bsz, span), dtype=torch.long, device=self._device)
            self._h_prev = torch.zeros(
                (bsz, model.dim),
                dtype=self._weight_dtype,
                device=self._device,
            )
            self._mem_k_cache = torch.zeros(
                (bsz, model.parts, span, model.part_dim),
                dtype=torch.float32,
                device=self._device,
            )
            self._caches.extend([self._tokens, self._h_prev, self._mem_k_cache])

            if model.feedback:
                self._prev_base = torch.zeros(
                    (bsz, model.vocab),
                    dtype=torch.float32,
                    device=self._device,
                )
                self._prev_a = torch.zeros(
                    (bsz, model.parts, span),
                    dtype=torch.float32,
                    device=self._device,
                )
                self._caches.extend([self._prev_base, self._prev_a])
                has_prev_base = True

        if self._has_editor:
            self._sel_cache = torch.zeros(
                (bsz, span, int(model.editors) + 1),
                dtype=torch.float32,
                device=self._device,
            )
            self._caches.append(self._sel_cache)

        if self._is_study and self._study_kind != "static":
            self._study_s = torch.zeros(
                (bsz, int(model.study_dim)),
                dtype=torch.float32,
                device=self._device,
            )
            self._caches.append(self._study_s)

        if self._is_assoc:
            self._assoc_s = torch.zeros(
                (bsz, int(model.assoc_dim)),
                dtype=torch.float32,
                device=self._device,
            )
            self._caches.append(self._assoc_s)
            if self._assoc_pool in ("raw", "center"):
                self._assoc_a = torch.zeros(
                    (bsz, int(model.assoc_experts), int(model.assoc_dim)),
                    dtype=torch.float32,
                    device=self._device,
                )
                self._caches.append(self._assoc_a)
            if self._assoc_pool == "center":
                self._assoc_k_sum = torch.zeros(
                    (bsz, int(model.assoc_experts)),
                    dtype=torch.float32,
                    device=self._device,
                )
                self._caches.append(self._assoc_k_sum)
            if self._needs_h_prev and model.parts == 0:
                self._h_prev = torch.zeros(
                    (bsz, model.dim),
                    dtype=self._weight_dtype,
                    device=self._device,
                )
                self._caches.append(self._h_prev)

        if self._is_operator:
            self._op_s = torch.zeros(
                (bsz, int(model.salient_dim)),
                dtype=torch.float32,
                device=self._device,
            )
            self._op_q_buf = torch.zeros(
                (bsz, _OP_LAG_WINDOW, int(model.salient_experts)),
                dtype=torch.float32,
                device=self._device,
            )
            self._caches.extend([self._op_s, self._op_q_buf])

        if self._is_feature:
            self._feature_s = torch.zeros(
                (bsz, int(model.study_dim)),
                dtype=torch.float32,
                device=self._device,
            )
            self._caches.append(self._feature_s)
            if self._feature_cond in ("lag", "both"):
                self._feature_emb_buf = torch.zeros(
                    (bsz, _FEATURE_LAG_WINDOW, int(model.dim)),
                    dtype=torch.float32,
                    device=self._device,
                )
                self._caches.append(self._feature_emb_buf)

        if self._needs_prev_base and not has_prev_base:
            self._prev_base = torch.zeros(
                (bsz, model.vocab),
                dtype=torch.float32,
                device=self._device,
            )
            self._caches.append(self._prev_base)

        if self._needs_prev_mem:
            self._prev_unbiased_gate = torch.zeros(
                (bsz, model.parts + 1),
                dtype=torch.float32,
                device=self._device,
            )
            self._prev_post_a = torch.zeros(
                (bsz, model.parts, span),
                dtype=torch.float32,
                device=self._device,
            )
            self._caches.extend([self._prev_unbiased_gate, self._prev_post_a])

    @property
    def pos(self) -> int:
        """Number of tokens decoded so far."""
        return self._pos

    def reset(self) -> None:
        """Reset decode position, zero all pre-allocated caches, and clear diagnostics."""
        self._pos = 0
        self.edit_gate = None
        self.edit_amount = None
        self.study_gate = None
        self.study_strength = None
        self.assoc_keys = None
        self.assoc_queries = None
        self.assoc_values = None
        self.operator_gate = None
        self.operator_weight = None
        self.feature_gain = None
        self.feature_values = None
        self.feature_state = None
        self.last_ffn_routes = {}
        for buf in self._caches:
            buf.zero_()

    def cache_bytes(self) -> int:
        """Total size in bytes of decoder cache tensors only."""
        return sum(buf.numel() * buf.element_size() for buf in self._caches)

    def _validate_step_token(self, token: torch.Tensor) -> None:
        if self.model.training:
            raise RuntimeError("Decoder.step() requires model in eval mode")
        if self._pos >= self.model.span:
            raise ValueError(f"sequence length exceeds model span ({self.model.span})")
        if not isinstance(token, torch.Tensor) or token.dtype != torch.long:
            raise TypeError("token must be a torch.long tensor")
        if token.shape != (self.batch_size,):
            raise ValueError(
                f"token must have shape {(self.batch_size,)}, got {tuple(token.shape)}"
            )
        if token.device != self._device:
            raise ValueError(
                f"token device {token.device} does not match model device {self._device}"
            )
        if not self.model.trusted_inputs:
            min_v = int(token.min().item())
            max_v = int(token.max().item())
            if min_v < 0 or max_v >= self.model.vocab:
                raise ValueError(
                    f"token IDs must be in [0, {self.model.vocab - 1}], got [{min_v}, {max_v}]"
                )

    def _grid_last_row(self, t: int) -> torch.Tensor:
        """Compute row t of the causal 9x9 repeat-event convolution in O(T) time/memory."""
        seq_len = t + 1
        toks = self._tokens[:, :seq_len]  # [B, L]
        r_start = max(0, t - 8)
        n_valid = t - r_start + 1
        pad_top = 9 - n_valid

        r_idx = torch.arange(r_start, seq_len, device=self._device)
        c_idx = torch.arange(seq_len, device=self._device)
        strict_lower = c_idx[None, :] < r_idx[:, None]  # [n_valid, L]
        strip = (toks[:, r_start:seq_len, None] == toks[:, None, :]) & strict_lower[None, :, :]
        if pad_top > 0:
            strip = F.pad(strip, (0, 0, pad_top, 0), value=False)  # [B, 9, L]

        with torch.autocast(device_type=self._device.type, enabled=False):
            return F.conv2d(
                strip[:, None].float(),
                16.0 * self.model.offsets.float(),
                padding=(0, 4),
            ).squeeze(2)  # [B, E, L]

    def _apply_editor_step(
        self,
        t: int,
        h_t: torch.Tensor,
        raw_t: torch.Tensor,
        base_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute single-step low-rank vocabulary revision using row t of coverage."""
        seq_len = t + 1
        editor = self.model.editor
        s_vis = self._sel_cache[:, :seq_len, :]  # [B, L, n+1] FP32
        w_t = self.model.coverage[t, :seq_len].float()  # [L] FP32

        odds = torch.logsumexp(s_vis + w_t[None, :, None], dim=1)  # [B, n+1]
        edit_gate = odds.softmax(dim=-1)  # [B, n+1]

        if editor.mode == "learn":
            amount = editor.fraction(h_t).float().sigmoid()  # [B, 1]
        elif editor.mode == "prob":
            amount = base_t.amax(dim=-1, keepdim=True).exp()  # [B, 1]
        else:  # "always"
            amount = torch.ones_like(edit_gate[:, :1])

        with torch.autocast(device_type=self._device.type, enabled=False):
            q_ed = base_t.exp() @ editor.left.float()  # [B, k]
            w_ed = (q_ed[:, None, :] * edit_gate[:, 1:, None]).flatten(-2)  # [B, n*k]
            delta = 16.0 * (w_ed @ editor.right.float().flatten(0, 1))  # [B, V]
            adjusted = raw_t + amount * (delta + editor.cap * edit_gate[:, :1] * raw_t)
            revised_public = adjusted.log_softmax(dim=-1).exp()

        return revised_public, edit_gate, amount

    def _prev_public_posterior(
        self,
        t: int,
        token: torch.Tensor,
        prev_base: torch.Tensor,
    ) -> torch.Tensor:
        """Previous-step public posterior gamma_t [B] from unedited base, post-feedback addr, and unbiased gate."""
        b_prev = prev_base.gather(-1, token[:, None]).squeeze(-1)  # [B]
        match = self._tokens[:, None, :t].eq(token[:, None, None])  # [B, 1, t]
        prob = (self._prev_post_a[:, :, :t] * match).sum(dim=-1)  # [B, parts]
        mem = prob.clamp_min(1e-35).log().masked_fill(prob <= 0, -torch.inf)
        indiv = torch.cat((b_prev[:, None], mem), dim=-1)  # [B, 1 + parts]
        weighted = self._prev_unbiased_gate.clamp_min(1e-35).log() + indiv
        return weighted.softmax(dim=-1)[:, 0].float()

    def _apply_study_step(
        self,
        t: int,
        token: torch.Tensor,
        h_t: torch.Tensor,
        raw_t: torch.Tensor,
        base_t: torch.Tensor,
    ) -> torch.Tensor:
        """Advance Study causal state for step t and return public probs (revised if edit_enabled)."""
        m = self.model
        bsz = self.batch_size
        kind = self._study_kind
        strength_t: Optional[torch.Tensor] = None

        if kind == "static":
            s_t = m.study_static(h_t).float()  # [B, K]
        else:
            u_x = F.embedding(token, m.study_u).float()  # [B, K]
            if kind == "count" or t == 0:
                d_t = u_x
            else:
                prev = self._prev_base  # [B, V] unedited base_{t-1}
                p_prev = prev.exp()
                err = u_x
                if kind != "signal":
                    expected = torch.matmul(
                        p_prev.to(dtype=m.study_u.dtype), m.study_u
                    ).float()
                    err = err - expected

                if kind in ("surprise", "signal", "select"):
                    observed = prev.gather(-1, token[:, None])  # [B, 1]
                    excess = (p_prev * prev).sum(dim=-1, keepdim=True) - observed  # [B, 1]
                    if kind == "select":
                        strength_t = (
                            m.write_slope.float() * (excess - m.write_threshold.float())
                        ).sigmoid()  # [B, E]
                    else:
                        strength_t = (
                            (2.0 * (excess - 1.5))
                            .sigmoid()
                            .expand(-1, m.study_experts)
                        )  # [B, E]
                    err = (
                        err.unflatten(-1, (m.study_experts, m.study_group_dim))
                        * strength_t.unsqueeze(-1)
                    ).flatten(-2)

                if self._needs_prev_mem:
                    gamma_t = self._prev_public_posterior(t, token, prev)
                    err = gamma_t.unsqueeze(-1) * err

                d_t = err

            self._study_s.add_(d_t)
            s_t = self._study_s

        if not self.edit_enabled:
            self.study_gate = None
            self.study_strength = None
            return base_t.exp()

        u_t = s_t * torch.rsqrt(s_t.pow(2).mean(dim=-1, keepdim=True) + _STUDY_RMS_EPS)  # [B, K]
        r_t = 2.0 * torch.sigmoid(m.study_w(h_t).float())  # [B, E]
        gated = (
            u_t.reshape(bsz, m.study_experts, m.study_group_dim) * r_t.unsqueeze(-1)
        ).reshape(bsz, m.study_dim)
        delta = torch.matmul(gated.to(dtype=m.study_u.dtype), m.study_u.T).float()  # [B, V]

        self.study_gate = r_t
        self.study_strength = strength_t
        return (raw_t + delta).log_softmax(dim=-1).exp()

    def _apply_assoc_step(
        self,
        t: int,
        token: torch.Tensor,
        h_t: torch.Tensor,
        raw_t: torch.Tensor,
        base_t: torch.Tensor,
    ) -> torch.Tensor:
        """Advance Associative O(B*E*K) causal state for step t and return public probs."""
        m = self.model
        wmode = self._assoc_write
        key_mode = self._assoc_key
        pool = self._assoc_pool
        experts = int(m.assoc_experts)
        strength_t: Optional[torch.Tensor] = None

        u_x = F.embedding(token, m.study_u).float()  # [B, K]
        if wmode == "count" or t == 0:
            d_t = u_x
        else:
            prev = self._prev_base  # [B, V] unedited, unbiased base_{t-1}
            p_prev = prev.exp()
            expected = torch.matmul(
                p_prev.to(dtype=m.study_u.dtype), m.study_u
            ).float()
            err = u_x - expected
            if wmode == "select":
                observed = prev.gather(-1, token[:, None])  # [B, 1]
                excess = (p_prev * prev).sum(dim=-1, keepdim=True) - observed  # [B, 1]
                strength_t = (
                    m.write_slope.float() * (excess - m.write_threshold.float())
                ).sigmoid()  # [B, 1]
                err = err * strength_t
            if self._needs_prev_mem:
                gamma_t = self._prev_public_posterior(t, token, prev)
                err = gamma_t.unsqueeze(-1) * err
            d_t = err

        self._assoc_s.add_(d_t)
        s_t = self._assoc_s

        if key_mode == "prev":
            key_in = self._h_prev.to(dtype=h_t.dtype)
        elif key_mode == "event":
            emb_f = m.tok_emb(token).float()
            key_in = emb_f * torch.rsqrt(
                emb_f.pow(2).mean(dim=-1, keepdim=True) + _STUDY_RMS_EPS
            )
        else:  # "both"
            emb_f = m.tok_emb(token).float()
            emb_norm = emb_f * torch.rsqrt(
                emb_f.pow(2).mean(dim=-1, keepdim=True) + _STUDY_RMS_EPS
            )
            key_in = (self._h_prev.float() + emb_norm) / math.sqrt(2.0)

        k_logits = m.assoc_knet(key_in.to(dtype=m.assoc_knet.weight.dtype)).float()
        k_t = float(experts) * k_logits.softmax(dim=-1)  # [B, E] FP32

        if pool in ("raw", "center"):
            self._assoc_a.add_(k_t.unsqueeze(-1) * d_t.unsqueeze(-2))  # [B, E, K] FP32
        if pool == "center":
            self._assoc_k_sum.add_(k_t)  # [B, E] FP32

        if not self.edit_enabled:
            self.assoc_keys = None
            self.assoc_queries = None
            self.assoc_values = None
            self.study_gate = None
            self.study_strength = None
            return base_t.exp()

        u_t = s_t * torch.rsqrt(s_t.pow(2).mean(dim=-1, keepdim=True) + _STUDY_RMS_EPS)  # [B, K]
        r_t = 2.0 * torch.sigmoid(m.study_w(h_t).float())  # [B, 1]
        q_t = m.assoc_qnet(h_t).float().softmax(dim=-1)  # [B, E]

        if pool == "tied":
            t_mat = k_t.unsqueeze(-1) * s_t.unsqueeze(-2)
        elif pool == "raw":
            t_mat = self._assoc_a
        else:  # "center"
            if t == 0:
                t_mat = torch.zeros_like(self._assoc_a)
            else:
                t_mat = (
                    self._assoc_a
                    - (self._assoc_k_sum / float(t + 1)).unsqueeze(-1) * s_t.unsqueeze(-2)
                )

        t_norm = t_mat * torch.rsqrt(
            t_mat.pow(2).mean(dim=(-2, -1), keepdim=True) + _STUDY_RMS_EPS
        )  # [B, E, K] FP32

        t_flat = t_norm.transpose(0, 1)  # [E, B, K]
        b_t = m.assoc_b.transpose(-2, -1)  # [E, K_in, K_out]
        v_t = torch.bmm(t_flat.to(dtype=b_t.dtype), b_t).float().transpose(0, 1)  # [B, E, K] FP32

        v_latent = m.revise(u_t, r_t, q_t, v_t)  # [B, K] FP32
        vocab_delta = torch.matmul(
            v_latent.to(dtype=m.study_u.dtype), m.study_u.T
        ).float()  # [B, V] FP32

        self.assoc_keys = k_t
        self.assoc_queries = q_t
        self.assoc_values = v_t
        self.study_gate = r_t
        self.study_strength = strength_t
        return (raw_t + vocab_delta).log_softmax(dim=-1).exp()

    def _apply_operator_step(
        self,
        t: int,
        token: torch.Tensor,
        h_t: torch.Tensor,
        raw_t: torch.Tensor,
        base_t: torch.Tensor,
    ) -> torch.Tensor:
        """Advance OperatorMemory causal state for step t and return public probs (revised if edit_enabled)."""
        m = self.model
        bsz = self.batch_size
        wmode = self._op_write
        qmode = self._op_query
        experts = int(m.salient_experts)

        prev: Optional[torch.Tensor] = None
        p_prev: Optional[torch.Tensor] = None
        if t > 0 and self._needs_prev_base:
            prev = self._prev_base  # [B, V] unedited base_{t-1}
            p_prev = prev.exp()

        u_x = F.embedding(token, m.salient_u).float()  # [B, K]

        if wmode == "flat":
            w_t = torch.ones((bsz,), dtype=torch.float32, device=self._device)
            v_t = u_x
        elif wmode == "sig":
            if t == 0:
                excess_t = torch.zeros((bsz,), dtype=torch.float32, device=self._device)
            else:
                assert prev is not None and p_prev is not None
                observed = prev.gather(-1, token[:, None]).squeeze(-1)
                excess_t = (p_prev * prev).sum(dim=-1) - observed
            w_t = 2.0 * torch.sigmoid(
                4.0 * (m.query_write_a.float() * excess_t + m.query_write_b.float())
            )
            v_t = u_x
        elif wmode == "post":
            if t == 0:
                w_t = torch.ones((bsz,), dtype=torch.float32, device=self._device)
                v_t = u_x
            else:
                assert prev is not None and p_prev is not None
                expected = torch.matmul(
                    p_prev.to(dtype=m.salient_u.dtype), m.salient_u
                ).float()
                v_t = u_x - expected
                w_t = (
                    self._prev_public_posterior(t, token, prev)
                    if self._needs_prev_mem
                    else torch.ones((bsz,), dtype=torch.float32, device=self._device)
                )
        else:  # "gated"
            if t == 0:
                w_t = torch.ones((bsz,), dtype=torch.float32, device=self._device)
                v_t = u_x
            else:
                assert prev is not None and p_prev is not None
                expected = torch.matmul(
                    p_prev.to(dtype=m.salient_u.dtype), m.salient_u
                ).float()
                v_t = u_x - expected
                observed = prev.gather(-1, token[:, None]).squeeze(-1)
                excess_t = (p_prev * prev).sum(dim=-1) - observed
                sig_t = 2.0 * torch.sigmoid(
                    4.0 * (m.query_write_a.float() * excess_t + m.query_write_b.float())
                )
                gamma_t = (
                    self._prev_public_posterior(t, token, prev)
                    if self._needs_prev_mem
                    else torch.ones((bsz,), dtype=torch.float32, device=self._device)
                )
                w_t = gamma_t * sig_t

        self._op_s.add_(w_t.unsqueeze(-1) * v_t)

        # Update preallocated 9-lag query buffer in-place (slot 0 = lag 0, ..., slot 8 = lag 8).
        q_x = F.embedding(token, m.query_q).float()  # [B, E]
        if qmode in ("diff", "both") and t > 0:
            assert p_prev is not None
            expected_q = torch.matmul(
                p_prev.to(dtype=m.query_q.dtype), m.query_q
            ).float()
            u_tok_t = q_x - expected_q
        else:
            u_tok_t = q_x

        self._op_q_buf[:, 1:, :].copy_(self._op_q_buf[:, :-1, :].clone())
        self._op_q_buf[:, 0, :].copy_(u_tok_t)

        if not self.edit_enabled:
            self.operator_gate = None
            self.operator_weight = None
            return base_t.exp()

        u_t = self._op_s * torch.rsqrt(
            self._op_s.pow(2).mean(dim=-1, keepdim=True) + _STUDY_RMS_EPS
        )  # [B, K]
        z_q = (self._op_q_buf * m.query_k.float()[None, :, None]).sum(dim=1)  # [B, E]
        q_logits = 8.0 * z_q
        if qmode == "both":
            q_logits = q_logits + m.operator_both(h_t).float()
        q_prob = q_logits.softmax(dim=-1)  # [B, E]

        s0 = m.salient_w(h_t).float()  # [B, 1]
        c = torch.sigmoid(-s0 + math.log(experts))  # [B, 1]
        r_t = torch.cat([1.0 - c, c * q_prob], dim=-1)  # [B, E + 1]

        z_prime = m.revise(raw_t, u_t, r_t)  # [B, V] FP32
        self.operator_gate = r_t
        self.operator_weight = w_t
        return z_prime.log_softmax(dim=-1).exp()

    def _apply_feature_step(
        self,
        t: int,
        token: torch.Tensor,
        h_t: torch.Tensor,
        raw_t: torch.Tensor,
        base_t: torch.Tensor,
    ) -> torch.Tensor:
        """Advance FeatureMemory causal state for step t and return public probs (revised if edit_enabled)."""
        m = self.model
        bsz = self.batch_size
        wmode = self._feature_write
        cmode = self._feature_cond
        strength_t: Optional[torch.Tensor] = None

        u_x = F.embedding(token, m.study_u).float()  # [B, K]
        if wmode == "count":
            d_t = u_x
        elif wmode in ("post", "select"):
            if t == 0:
                d_t = u_x
            else:
                prev = self._prev_base  # [B, V] unedited base_{t-1}
                p_prev = prev.exp()
                expected = torch.matmul(
                    p_prev.to(dtype=m.study_u.dtype), m.study_u
                ).float()
                err = u_x - expected
                if wmode == "select":
                    observed = prev.gather(-1, token[:, None])  # [B, 1]
                    excess = (p_prev * prev).sum(dim=-1, keepdim=True) - observed  # [B, 1]
                    strength_t = (
                        m.write_slope.float() * (excess - m.write_threshold.float())
                    ).sigmoid()  # [B, E]
                    err = (
                        err.unflatten(-1, (m.study_experts, m.study_group_dim))
                        * strength_t.unsqueeze(-1)
                    ).flatten(-2)
                if self._needs_prev_mem:
                    gamma_t = self._prev_public_posterior(t, token, prev)
                    err = gamma_t.unsqueeze(-1) * err
                d_t = err
        elif wmode in ("sig", "signp"):
            if t == 0:
                excess_t = torch.zeros((bsz,), dtype=torch.float32, device=self._device)
            else:
                prev = self._prev_base
                p_prev = prev.exp()
                observed = prev.gather(-1, token[:, None]).squeeze(-1)
                excess_t = (p_prev * prev).sum(dim=-1) - observed
            w_t = 2.0 * torch.sigmoid(
                4.0 * (m.feature_write_a.float() * excess_t + m.feature_write_b.float())
            )
            strength_t = w_t
            d_t = w_t.unsqueeze(-1) * u_x
        else:  # "gated", "gatep"
            if t == 0:
                d_t = u_x
            else:
                prev = self._prev_base
                p_prev = prev.exp()
                observed = prev.gather(-1, token[:, None]).squeeze(-1)
                excess_t = (p_prev * prev).sum(dim=-1) - observed
                expected = torch.matmul(
                    p_prev.to(dtype=m.study_u.dtype), m.study_u
                ).float()
                err = u_x - expected
                sig_t = 2.0 * torch.sigmoid(
                    4.0 * (m.feature_write_a.float() * excess_t + m.feature_write_b.float())
                )
                strength_t = sig_t
                if self._needs_prev_mem:
                    gamma_t = self._prev_public_posterior(t, token, prev)
                    w_t = gamma_t * sig_t
                else:
                    w_t = sig_t
                d_t = w_t.unsqueeze(-1) * err

        self._feature_s.add_(d_t)

        if cmode in ("lag", "both"):
            emb_t = m.tok_emb(token).float()  # [B, D]
            self._feature_emb_buf[:, 1:, :].copy_(self._feature_emb_buf[:, :-1, :].clone())
            self._feature_emb_buf[:, 0, :].copy_(emb_t)

        if not self.edit_enabled:
            self.study_gate = None
            self.study_strength = None
            self.feature_gain = None
            self.feature_values = None
            self.feature_state = None
            return base_t.exp()

        u_t = self._feature_s * torch.rsqrt(
            self._feature_s.pow(2).mean(dim=-1, keepdim=True) + _STUDY_RMS_EPS
        )  # [B, K]
        r_t = 2.0 * torch.sigmoid(m.study_w(h_t).float())  # [B, 4]

        if cmode == "static":
            gain_t = torch.ones(
                (bsz, int(m.feature_width)), dtype=torch.float32, device=self._device
            )
        else:
            if cmode == "hidden":
                context_t = h_t.float()
            else:
                lag_sum = (
                    self._feature_emb_buf * m.feature_lag_k.float()[None, :, None]
                ).sum(dim=1)
                lag_ctx = lag_sum * torch.rsqrt(
                    lag_sum.pow(2).mean(dim=-1, keepdim=True) + _STUDY_RMS_EPS
                )
                context_t = (
                    lag_ctx
                    if cmode == "lag"
                    else (lag_ctx + h_t.float()) / math.sqrt(2.0)
                )
            proj_dtype = m.feature_cond_proj.weight.dtype
            gain_t = 2.0 * torch.sigmoid(
                m.feature_cond_proj(context_t.to(dtype=proj_dtype)).float()
            )

        v_total, features_t, _ = m.correction(u_t, r_t, gain_t)
        vocab_delta = torch.matmul(
            v_total.to(dtype=m.study_u.dtype), m.study_u.T
        ).float()

        self.study_gate = r_t
        self.study_strength = strength_t
        self.feature_gain = gain_t
        self.feature_values = features_t
        self.feature_state = u_t
        return (raw_t + vocab_delta).log_softmax(dim=-1).exp()

    @torch.no_grad()
    def step(
        self,
        token: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance one token [B] and return (p [B,V], gate [B,1+E], address [B,E,L], public [B,V])."""
        self._validate_step_token(token)
        self.last_ffn_routes = {}
        m = self.model
        bsz = self.batch_size
        t = self._pos
        seq_len = t + 1
        kv_start = self._kv_starts[t]

        # 1. Incremental single-token Transformer forward with rotated KV cache and active window.
        h = m.tok_emb(token).unsqueeze(1)  # [B, 1, D]
        cos = m.rope_cos[:, :, t : t + 1, :]
        sin = m.rope_sin[:, :, t : t + 1, :]

        for layer_idx, block in enumerate(m.blocks):
            x_a = block.norm1(h)
            qkv = block.attn.qkv(x_a).reshape(bsz, 1, 3, m.heads, m.head_dim)
            q, k, v = qkv.unbind(dim=2)
            q = q.transpose(1, 2)  # [B, H, 1, Dh]
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)

            c = cos.to(dtype=q.dtype)
            s = sin.to(dtype=q.dtype)
            q = _apply_rope(q, c, s)
            k = _apply_rope(k, c, s)

            self._k_cache[layer_idx, :, :, t : t + 1, :] = k
            self._v_cache[layer_idx, :, :, t : t + 1, :] = v

            k_vis = self._k_cache[layer_idx, :, :, kv_start:seq_len, :].to(dtype=q.dtype)
            v_vis = self._v_cache[layer_idx, :, :, kv_start:seq_len, :].to(dtype=q.dtype)

            # All keys in [kv_start, t] are visible to query t -> is_causal=False for Lq=1.
            attn_out = F.scaled_dot_product_attention(
                q, k_vis, v_vis, attn_mask=None, dropout_p=0.0, is_causal=False
            )
            attn_out = attn_out.transpose(1, 2).reshape(bsz, 1, m.dim)
            h = h + block.attn.out_proj(attn_out)
            if self._is_grouped or self._is_fair:
                moe_idx = m._intra_layer_to_idx.get(layer_idx)
                if moe_idx is not None:
                    ffn_in = block.norm2(h)
                    key = m._build_route_key(ffn_in, None)
                    if self._is_grouped:
                        ffn_out, ffn_gate, ffn_mask, _ = m._grouped_moe_ffn(
                            block.ffn, ffn_in, key, moe_idx
                        )
                    else:
                        ffn_out, ffn_gate, ffn_mask, _ = m._fair_moe_ffn(
                            block.ffn, ffn_in, key, moe_idx
                        )
                    self.last_ffn_routes[layer_idx] = {
                        "gate": ffn_gate.detach(),
                        "mask": ffn_mask.detach(),
                    }
                    h = h + ffn_out
                else:
                    h = h + block.ffn(block.norm2(h))
            else:
                h = h + block.ffn(block.norm2(h))

        h_t = m.norm(h)[:, 0, :]  # [B, D]
        raw_t = m.lm_head(h_t).float()  # [B, V] unedited vocab logits
        base_t = raw_t.log_softmax(dim=-1)  # [B, V] unedited public logp
        public = base_t.exp()  # [B, V]

        if self._has_editor:
            self._sel_cache[:, t, :] = 16.0 * m.editor.selector(token).float()

        if self._is_assoc:
            public = self._apply_assoc_step(t, token, h_t, raw_t, base_t)
        elif self._is_feature:
            public = self._apply_feature_step(t, token, h_t, raw_t, base_t)
        elif self._is_study:
            public = self._apply_study_step(t, token, h_t, raw_t, base_t)
        elif self._is_operator:
            public = self._apply_operator_step(t, token, h_t, raw_t, base_t)

        if m.parts == 0:
            if self._needs_prev_base:
                self._prev_base.copy_(base_t)
            if self._needs_h_prev:
                self._h_prev.copy_(h_t)
            gate = torch.ones((bsz, 1), dtype=torch.float32, device=self._device)
            address = torch.empty((bsz, 0, seq_len), dtype=torch.float32, device=self._device)
            self._pos = seq_len
            return public, gate, address, public

        # 2. Incremental O(T) memory readout, grid conv, feedback (on unedited base_t), and total gate.
        self._tokens[:, t] = token
        k_in = torch.cat([h_t, self._h_prev.to(dtype=h_t.dtype)], dim=-1)  # [B, 2D]
        q_mem = m.mem_q(h_t).reshape(bsz, m.parts, m.part_dim)
        k_mem = m.mem_k(k_in).reshape(bsz, m.parts, m.part_dim)

        self._mem_k_cache[:, :, t, :] = k_mem
        self._h_prev.copy_(h_t)

        k_mem_all = self._mem_k_cache[:, :, :seq_len, :].to(dtype=q_mem.dtype)  # [B, E, L, Pd]
        scale = 1.0 / math.sqrt(m.part_dim)
        score = (
            torch.matmul(q_mem.unsqueeze(2), k_mem_all.transpose(-2, -1)).squeeze(2).float()
            * scale
        )  # [B, E, L]

        dist = torch.arange(t, -1, -1, device=self._device, dtype=torch.float32)
        score = score - m.mem_slope.float()[None, :, None] * torch.log1p(dist)[None, None, :]

        if m.grid:
            score = score + self._grid_last_row(t)

        a = score.softmax(dim=-1)  # [B, E, L]
        a_pre = a

        add = torch.zeros((bsz, m.parts), dtype=torch.float32, device=self._device)
        if m.feedback:
            if t > 0:
                revealed = self._prev_base.gather(-1, token[:, None]).squeeze(-1)  # [B]
                prior = self._prev_a[:, :, :t].clamp_min(1e-30).log()  # [B, E, t]
                hit = token[:, None, None].eq(self._tokens[:, None, :t])  # [B, 1, t]
                ev_tail = F.softplus(prior - revealed[:, None, None]).masked_fill(~hit, 0.0)
                evidence = F.pad(ev_tail, (1, 0), value=0.0)  # [B, E, L]
                raw = a * (m.gain.float()[None, :, None] * evidence).clamp(-20.0, 20.0).exp()
                z = raw.sum(dim=-1, keepdim=True)
                a = raw / z.clamp_min(1e-20)
                add = add + m.trust.float()[None, :] * z.squeeze(-1).clamp_min(1e-20).log()
            # Feedback cache always stores unedited public logp (base_t).
            self._prev_base.copy_(base_t)
            self._prev_a[:, :, :seq_len] = a_pre
        elif self._needs_prev_base:
            self._prev_base.copy_(base_t)

        if m.sharp:
            peak = (a.square().sum(dim=-1) * float(seq_len)).clamp_min(1.0).log()
            add = add + m.reliability.float()[None, :] * peak

        router = m.route_head(h_t).float()  # [B, 1+E]
        if self._needs_prev_mem:
            unbiased_logits = torch.cat((router[:, :1], router[:, 1:] + add), dim=-1)
            gate_unbiased = unbiased_logits.softmax(dim=-1)
            self._prev_unbiased_gate.copy_(gate_unbiased)
            self._prev_post_a[:, :, :seq_len] = a
            if self.bias == 0.0:
                gate = gate_unbiased
            else:
                gate_logits = torch.cat((router[:, :1], router[:, 1:] + add + self.bias), dim=-1)
                gate = gate_logits.softmax(dim=-1)
        else:
            gate_logits = torch.cat((router[:, :1], router[:, 1:] + add + self.bias), dim=-1)
            gate = gate_logits.softmax(dim=-1)  # [B, 1+E]

        # 3. Optional low-rank vocabulary revision for Hybrid after address & total gate.
        if self._has_editor and self.edit_enabled:
            public, self.edit_gate, self.edit_amount = self._apply_editor_step(
                t, h_t, raw_t, base_t
            )
        else:
            self.edit_gate = None
            self.edit_amount = None

        weight = (a * gate[:, 1:].unsqueeze(-1)).sum(dim=1)  # [B, L]
        p = (gate[:, :1] * public).scatter_add(-1, self._tokens[:, :seq_len], weight)

        self._pos = seq_len
        return p, gate, a, public

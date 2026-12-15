"""Per-matrix extraction deadlines using observed spectral growth and residual LR."""
from __future__ import annotations

import math
import time

import torch
import torch.distributed as dist

from rankone import ExtractionScheduler, ExtractionResult, rankone_modules, spectral_check


class GrowthAwareExtractionScheduler(ExtractionScheduler):
    """A predictor, not a proof of an inter-update spectral bound.

    Positive secant slopes are measured per cumulative residual learning rate.
    Exact deadlines cannot be postponed by a low randomized SVD estimate.
    """

    def __init__(self, cfg, model):
        super().__init__(cfg, model)
        self.growth = dict(cfg.get("growth_scheduler", {}))
        self.mass = 0.0
        self.context = dict(base_lr=0.0, multiplier=1.0, target_multiplier=1.0)
        self.observations = {n: {"probe": [], "exact": []} for n in self.next_probe}
        self.errors = {n: 0.0 for n in self.next_probe}
        self.next_probe = {n: 0 for n in self.next_probe}
        self.exact_deadline = {n: 0 for n in self.next_probe}

    def set_learning_rate(self, base_lr, multiplier, target_multiplier):
        self.context = dict(base_lr=float(base_lr), multiplier=float(multiplier),
                            target_multiplier=float(target_multiplier))

    def state_dict(self):
        return {**super().state_dict(), "growth_state": dict(
            version=1, mass=self.mass, context=self.context,
            observations=self.observations, errors=self.errors)}

    def load_state_dict(self, payload):
        super().load_state_dict(payload)
        saved = payload.get("growth_state")
        if saved is None:
            # Intentional policy change at a parent checkpoint: immediately remeasure.
            self.next_probe = {n: 0 for n in self.next_probe}
            self.exact_deadline = {n: 0 for n in self.next_probe}
            return
        if saved["version"] != 1:
            raise ValueError("unknown growth scheduler checkpoint version")
        self.mass = saved["mass"]
        self.context = saved["context"]
        self.observations = saved["observations"]
        self.errors = saved["errors"]

    def _observe(self, name, kind, step, ratio):
        history = self.observations[name][kind]
        if history and history[-1][0] == step:
            history[-1] = [step, ratio, self.mass]
        else:
            history.append([step, ratio, self.mass])
        del history[:-5]

    def _plan(self, name, step, ratio, exact=False):
        c = max(1.0, self.context["multiplier"])
        probe_cap = max(1, min(self._max_interval(name, step), int(25 / c)))
        refresh_cap = max(1, int(math.ceil(50 / c)))
        slope = 0.0
        for history in self.observations[name].values():
            for left, right in zip(history, history[1:]):
                if right[2] > left[2]:
                    slope = max(slope, (right[1] - left[1]) / (right[2] - left[2]))
        future_lr = self.context["base_lr"] * max(c, self.context["target_multiplier"])
        rate = slope * future_lr
        margin = 0.0 if exact else max(float(self.growth.get("probe_error_floor", .002)),
                                       self.errors[name] + .001)
        guarded_ratio = ratio + margin
        cap = refresh_cap if exact else probe_cap
        if guarded_ratio >= .999:
            cap = min(cap, 1)
        elif guarded_ratio >= .995:
            cap = min(cap, 2)
        elif guarded_ratio >= .99:
            cap = min(cap, 5)
        elif guarded_ratio >= .98:
            cap = min(cap, 10)
        predicted = None if rate <= 0 else max(0.0, (1.0 - guarded_ratio) / rate)
        delay = cap if predicted is None else max(1, min(cap, int(math.floor(.5 * predicted))))
        # A probe may shorten an exact deadline but never extend it.
        deadline = step + delay
        if exact:
            self.exact_deadline[name] = deadline
        elif self.exact_deadline[name] is not None:
            self.exact_deadline[name] = min(self.exact_deadline[name], deadline)
        self.next_probe[name] = min(step + min(delay, probe_cap), self.exact_deadline[name])
        return dict(observed_growth_per_residual_lr=slope, predicted_growth_per_step=rate,
                    predicted_crossing_steps=predicted, guarded_sigma_over_tau=guarded_ratio,
                    probe_error_bound=margin, next_probe_step=self.next_probe[name],
                    exact_deadline_step=self.exact_deadline[name],
                    residual_learning_rate=self.context["base_lr"] * c,
                    residual_lr_multiplier=c, target_multiplier=self.context["target_multiplier"],
                    cumulative_residual_learning_rate=self.mass)

    @torch.no_grad()
    def run(self, model, step, tolerance):
        self.mass += self.context["base_lr"] * self.context["multiplier"]
        distributed = dist.is_available() and dist.is_initialized()
        rank = dist.get_rank() if distributed else 0
        modules = dict(rankone_modules(model))
        checks, probes, audit_pre = [], {}, {}
        exact_names = set()
        oracle = (bool(self.growth.get("force_exact_every_step", False)) or
                  step == int(self.growth.get("force_finish_step", -1)) or
                  step in self.growth.get("force_exact_steps", []))
        audit_due = self.audit_interval > 0 and step % self.audit_interval == 0

        def broadcast_value(value, module):
            tensor = (torch.tensor(value, device=module.residual.device) if rank == 0
                      else torch.empty((), device=module.residual.device))
            if distributed:
                dist.broadcast(tensor, 0)
            return float(tensor)

        for index, (name, module) in enumerate(modules.items()):
            if module.rank >= module.max_rank:
                continue
            if audit_due:
                started = time.perf_counter()
                value = (float(torch.linalg.svdvals(module.projected_residual().float())[0])
                         if rank == 0 else None)
                ratio = broadcast_value(value, module) / float(module.tau)
                audit_pre[name] = ratio
                checks.append(dict(event="rankone_audit_pre", step=step, module=name,
                                   exact_sigma_over_tau=ratio,
                                   threshold_violated=ratio >= 1 - tolerance,
                                   audit_seconds=time.perf_counter() - started))
                if ratio >= 1 - tolerance:
                    exact_names.add(name)
            due = (oracle or step >= self.next_probe[name] or
                   step >= self.exact_deadline[name] or name in exact_names)
            if not due:
                continue
            if oracle:
                # The full-SVD reference must not pay for a redundant randomized probe.
                exact_names.add(name)
                continue
            started = time.perf_counter()
            value = (self._lowrank_sigma(module.projected_residual(), step * 1009 + index)
                     if rank == 0 else None)
            ratio = broadcast_value(value, module) / float(module.tau)
            probes[name] = ratio
            forced = oracle or step >= self.exact_deadline[name]
            self._observe(name, "probe", step, ratio)
            plan = self._plan(name, step, ratio)
            trigger = forced or plan["guarded_sigma_over_tau"] >= self._trigger_ratio(name)
            if trigger:
                exact_names.add(name)
            checks.append(dict(event="rankone_probe", step=step, module=name,
                               estimated_sigma_over_tau=ratio, trigger_exact=trigger,
                               forced_by_exact_deadline=forced, **plan,
                               probe_seconds=time.perf_counter() - started))
        result = spectral_check(model, step, tolerance, exact_names, "growth_deadline",
                                self.extraction_mode) if exact_names else ExtractionResult(False, [], {}, [])
        before = {}
        for event in result.events:
            name = event["module"]
            before[name] = max(before.get(name, 0.), event["sigma_over_tau"])
        post = {}
        for check in result.checks:
            name = check["module"]
            ratio = float(check["final_sigma_over_tau"])
            pre = before.get(name, ratio)
            post[name] = ratio
            if name in probes:
                self.errors[name] = max(self.errors[name], pre - probes[name])
            self._observe(name, "exact", step, pre)
            if check["directions_extracted"]:
                # Extraction changes the leading residual direction: do not fit across it.
                self.observations[name] = {"probe": [], "exact": [[step, ratio, self.mass]]}
            check.update(pre_check_sigma_over_tau=pre, **self._plan(name, step, ratio, exact=True))
        if audit_due:
            for name, pre in audit_pre.items():
                ratio = post.get(name, pre)
                # Exact audit observations also refine future deadlines when no extraction is due.
                if name not in post:
                    self._observe(name, "exact", step, ratio)
                    self._plan(name, step, ratio, exact=True)
                checks.append(dict(event="rankone_audit", step=step, module=name,
                                   exact_sigma_over_tau=ratio, pre_check_sigma_over_tau=pre,
                                   threshold_violated=ratio >= 1 - tolerance,
                                   **modules[name].diagnostics()))
        return ExtractionResult(result.changed, result.events, result.replacements, checks + result.checks)

"""Token-weighted observations for the fixed-length sequential trainer."""

import datetime

import torch
import torch.distributed as dist


def open_tensorboard(out_dir, rank, resume_step):
    if rank:
        return None
    from torch.utils.tensorboard import SummaryWriter
    directory = out_dir / "tensorboard"
    if resume_step:
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        directory = directory / f"resume_{resume_step}_{stamp}"
    return SummaryWriter(log_dir=str(directory))


class UpdateMetrics:
    """Reduce one completed accumulation window across DP ranks, counting each target once."""
    def __init__(self, device):
        self.valid = torch.zeros((), dtype=torch.int64, device=device)
        self.sums = {}

    @torch.no_grad()
    def add(self, targets, lm_loss, objective, raw, weighted):
        valid = (targets != -100).sum()
        self.valid.add_(valid)
        components = {"train_lm_loss": lm_loss, "train_total_loss": objective}
        components.update({f"loss_component/{name}_raw": value for name, value in raw.items()})
        components.update({f"loss_component/{name}_weighted": value for name, value in weighted.items()})
        for key, value in components.items():
            if key not in self.sums:
                self.sums[key] = torch.zeros((), dtype=torch.float64, device=valid.device)
            self.sums[key].add_(value.detach().double() * valid)

    @torch.no_grad()
    def reduce(self, expected_tokens):
        names = sorted(self.sums)
        numbers = torch.stack([self.valid.double(), *(self.sums[name] for name in names)])
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(numbers)
        numbers = numbers.cpu().tolist()
        valid = int(numbers[0])
        if valid != expected_tokens or valid == 0:
            raise RuntimeError(f"fixed-length data contract expected {expected_tokens} valid targets, observed {valid}")
        return valid, {name: total / valid for name, total in zip(names, numbers[1:])}

    @staticmethod
    def write(writer, values, valid, step, tokens_seen, lr):
        if writer is None:
            return
        for key, value in values.items():
            writer.add_scalar(f"tokens/{key}", value, tokens_seen)
            writer.add_scalar(f"updates/{key}", value, step)
        writer.add_scalar("updates/learning_rate", lr, step)
        writer.add_scalar("progress/tokens_seen", tokens_seen, step)
        writer.add_scalar("progress/optimizer_step", step, tokens_seen)
        writer.add_scalar("progress/effective_tokens_per_update", valid, step)

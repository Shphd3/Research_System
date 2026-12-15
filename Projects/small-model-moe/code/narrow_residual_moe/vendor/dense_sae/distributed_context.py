"""DDP-only adapter for the copied checkpoint schema; no expert modules/groups."""
from dataclasses import dataclass
import torch.distributed as dist


@dataclass(frozen=True)
class ParallelContext:
    rank: int = 0
    world_size: int = 1

    @property
    def expert_parallel_size(self):
        return 1  # Legacy checkpoint schema compatibility, not an execution option.

    @property
    def expert_parallel_rank(self):
        return 0

    @property
    def expert_parallel_enabled(self):
        return False

    @property
    def data_parallel_size(self):
        return self.world_size

    @property
    def data_parallel_rank(self):
        return self.rank

    @classmethod
    def single_process(cls):
        return cls()

    @classmethod
    def current(cls):
        return cls(dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else cls()

"""Checkpointable sampling with the reference RandomSampler's global RNG use."""
import torch
from torch.utils.data import Sampler


class ReplaySampler(Sampler):
    def __init__(self, count):
        self.count, self.order, self.offset = count, None, 0

    def prepare(self):
        if self.order is None:
            seed = int(torch.empty((), dtype=torch.int64).random_().item())
            generator = torch.Generator().manual_seed(seed)
            self.order = torch.randperm(self.count, generator=generator).tolist()
        return self.order

    def __iter__(self):
        return iter(self.prepare()[self.offset:])

    def __len__(self):
        return self.count

    def next_epoch(self):
        self.order, self.offset = None, 0


def resumed_iterator(loader, sampler):
    # Persistent reference workers consume a base seed only on the first epoch.
    # Replacement workers after a checkpoint need a seed, but must not consume
    # an additional draw from the reference's shuffle stream.
    sampler.prepare()
    state = torch.get_rng_state()
    iterator = iter(loader)
    torch.set_rng_state(state)
    return iterator

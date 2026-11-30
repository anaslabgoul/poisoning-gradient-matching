"""Verify shuffle equivalence and mid-epoch restart against PyTorch's sampler."""
import gc
import torch
from torch.utils.data import DataLoader
from imagenette_gc_replay import ReplaySampler, resumed_iterator


def loader(sampler=None):
    return DataLoader(list(range(37)),batch_size=8,shuffle=sampler is None,
        sampler=sampler,num_workers=2,persistent_workers=True)


def initialize():
    torch.manual_seed(747815054)
    torch.nn.Linear(9,7)  # Model construction consumes the same initial RNG stream.


def main():
    torch.multiprocessing.set_sharing_strategy('file_system')
    initialize();original=loader();expected=[]
    for _ in range(3):
        expected.append([int(i) for batch in original for i in batch])
    final_rng=torch.get_rng_state().clone()
    del original;gc.collect()
    initialize();sampler=ReplaySampler(37);actual=loader(sampler);observed=[]
    for _ in range(3):
        row=[]
        for batch in actual:
            row.extend(batch.tolist());sampler.offset+=len(batch)
        observed.append(row);sampler.next_epoch()
    assert observed==expected and torch.equal(torch.get_rng_state(),final_rng)
    del actual;gc.collect()
    initialize();sampler=ReplaySampler(37);actual=loader(sampler);iterator=iter(actual)
    prefix=[]
    for _ in range(2):
        batch=next(iterator);prefix.extend(batch.tolist());sampler.offset+=len(batch)
    saved_rng=torch.get_rng_state().clone();order=sampler.order.copy();offset=sampler.offset
    del iterator,actual;gc.collect()
    # Simulate restoring a model before loading its saved RNG state.
    torch.nn.Linear(9,7)
    sampler=ReplaySampler(37);sampler.order,sampler.offset=order,offset
    actual=loader(sampler);torch.set_rng_state(saved_rng)
    row=prefix.copy()
    for batch in resumed_iterator(actual,sampler):
        row.extend(batch.tolist());sampler.offset+=len(batch)
    assert row==expected[0]
    sampler.next_epoch()
    for epoch in range(1,3):
        row=[]
        for batch in actual:
            row.extend(batch.tolist());sampler.offset+=len(batch)
        assert row==expected[epoch];sampler.next_epoch()
    assert torch.equal(torch.get_rng_state(),final_rng)
    # Also verify an epoch-boundary restart does not consume an extra base seed.
    saved_rng=torch.get_rng_state().clone();del actual;gc.collect()
    sampler=ReplaySampler(37);actual=loader(sampler)
    torch.set_rng_state(saved_rng)
    resumed=[int(i) for batch in resumed_iterator(actual,sampler) for i in batch]
    torch.set_rng_state(saved_rng)
    seed=int(torch.empty((),dtype=torch.int64).random_().item())
    expected_order=torch.randperm(37,generator=torch.Generator().manual_seed(seed)).tolist()
    assert resumed==expected_order
    print('PASS: reference shuffle orders and CPU RNG match across three epochs, mid-epoch restart, and epoch-boundary restart.',flush=True)


if __name__=='__main__':
    main()

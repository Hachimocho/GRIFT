"""`BasicTrainingCapability` must take one optimizer step per batch, not per chunk.

`train_basic` splits each `batch_size`-sized batch into `chunk_size=16` pieces purely to
bound peak memory while loading images. It used to call `optim.zero_grad()` /
`scaler.step()` / `scaler.update()` *inside* that chunk loop, so it took an optimizer step
every 16 samples while `DQNCapability` (the i-value path) takes one every `batch_size`
samples -- 625 steps/epoch against 313, at half the effective batch, for two arms that both
declared the same `batch_size`. Every i.i.d.-vs-i-value comparison this project has run was
confounded by it: more, smaller steps is not the same optimization trajectory as fewer,
larger ones. These tests pin that gradients from the chunked path now equal a single
full-batch backward, and that exactly one step happens per batch.
"""

import copy

import pytest
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler

from trainers.capabilities.BasicTrainingCapability import BasicTrainingCapability


class _StubData:
    def __init__(self, tensor):
        self._tensor = tensor

    def load_data(self):
        return self._tensor


class _StubNode:
    def __init__(self, tensor, label):
        self._data = _StubData(tensor)
        self.label = label

    def get_data(self):
        return self._data


class _StubModel(nn.Module):
    """Deliberately lacks `forward_with_uncertainty` and `.model`, so `train_basic` takes
    the plain-criterion branch -- the one the accumulation fix touches."""

    def __init__(self, state_dict=None):
        super().__init__()
        self.linear = nn.Linear(4, 1)
        if state_dict is not None:
            self.load_state_dict(state_dict)
        self.optim = torch.optim.SGD(self.parameters(), lr=0.1)

    def forward(self, x):
        return self.linear(x)

    @staticmethod
    def transform(tensor):
        return tensor


class _OneBatchTraversal:
    """Yields exactly one batch of `nodes`, then reports the epoch exhausted."""

    def __init__(self, nodes):
        self._nodes = nodes
        self._served = False

    def reset_pointers(self):
        self._served = False

    def traverse(self, batch_size=32):
        if self._served:
            return []
        self._served = True
        return list(self._nodes)


class _Capabilities:
    """Stands in for `trainer.capabilities`: no bias loss, no DQN warm-up."""


class _StubTrainer:
    def __init__(self, model, max_nodes_per_epoch):
        self.device = torch.device("cpu")
        self.models = [model]
        self.attribute_metadata = None
        self.max_nodes_per_epoch = max_nodes_per_epoch
        self.categorical_attrs_for_tracking = None
        self.capabilities = _Capabilities()
        self.criterion = nn.BCEWithLogitsLoss()


def _make_batch(count=32, seed=0):
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.randn(count, 4, generator=generator)
    labels = (torch.arange(count) % 2).float()
    nodes = [_StubNode(inputs[i], labels[i].item()) for i in range(count)]
    return inputs, labels, nodes


def _capability_for(model, nodes, max_nodes_per_epoch):
    trainer = _StubTrainer(model, max_nodes_per_epoch)
    capability = BasicTrainingCapability(trainer)
    # AMP's inf/nan check path assumes a CUDA scaler; disabling it keeps this test
    # CPU-only while exercising the exact same accumulate-then-step code.
    capability.scaler = GradScaler(enabled=False)
    return capability


def test_exactly_one_optimizer_step_per_batch_not_per_chunk():
    inputs, labels, nodes = _make_batch(count=32, seed=1)
    model = _StubModel()
    capability = _capability_for(model, nodes, max_nodes_per_epoch=32)

    step_calls = []
    real_step = model.optim.step

    def counting_step(*args, **kwargs):
        step_calls.append(1)
        return real_step(*args, **kwargs)

    model.optim.step = counting_step

    capability.train_basic(_OneBatchTraversal(nodes), epoch=0)

    assert len(step_calls) == 1, (
        "one 32-node batch split into two 16-node chunks must take exactly one "
        "optimizer step, not one per chunk"
    )


def test_accumulated_gradient_equals_a_single_full_batch_backward():
    inputs, labels, nodes = _make_batch(count=32, seed=7)
    init_state = copy.deepcopy(_StubModel().state_dict())

    # Reference: one ordinary backward over all 32 samples at once.
    reference_model = _StubModel(state_dict=init_state)
    reference_loss = nn.BCEWithLogitsLoss()(
        reference_model(inputs), labels.view(-1, 1)
    )
    reference_loss.backward()
    reference_grads = [p.grad.clone() for p in reference_model.parameters()]

    # Under test: the same batch, run through `train_basic`'s two 16-node chunks.
    test_model = _StubModel(state_dict=init_state)
    captured_grads = []

    def capturing_step(*args, **kwargs):
        captured_grads.extend(p.grad.clone() for p in test_model.parameters())

    test_model.optim.step = capturing_step

    capability = _capability_for(test_model, nodes, max_nodes_per_epoch=32)
    capability.train_basic(_OneBatchTraversal(nodes), epoch=0)

    assert captured_grads, "the optimizer step was never reached"
    for accumulated, reference in zip(captured_grads, reference_grads):
        assert torch.allclose(accumulated, reference, atol=1e-5, rtol=1e-4), (
            "two equal-sized chunks accumulated to a gradient different from a single "
            "full-batch backward -- accumulation is not weighting chunks correctly"
        )


def test_a_batch_with_no_valid_images_takes_no_step():
    """The `accumulated_samples > 0` guard: every chunk can be skipped (unreadable image,
    OOM), and stepping on empty/stale gradients would apply momentum from nothing."""

    class _UnreadableNode(_StubNode):
        def get_data(self):
            return None

    nodes = [_UnreadableNode(torch.zeros(4), 0.0) for _ in range(32)]
    model = _StubModel()
    capability = _capability_for(model, nodes, max_nodes_per_epoch=32)

    step_calls = []
    model.optim.step = lambda *a, **k: step_calls.append(1)

    capability.train_basic(_OneBatchTraversal(nodes), epoch=0)

    assert step_calls == [], "no chunk produced a valid image, so no step should occur"


@pytest.mark.parametrize("count", [16, 17, 48])
def test_step_count_matches_number_of_batches_for_various_sizes(count):
    """`accumulated_samples` resets and re-triggers correctly across chunk-count boundaries
    that are not exact multiples of `chunk_size=16` (17 leaves a 1-node second chunk)."""
    inputs, labels, nodes = _make_batch(count=count, seed=3)
    model = _StubModel()
    capability = _capability_for(model, nodes, max_nodes_per_epoch=count)

    step_calls = []
    real_step = model.optim.step

    def counting_step(*args, **kwargs):
        step_calls.append(1)
        return real_step(*args, **kwargs)

    model.optim.step = counting_step

    import math

    expected_batches = math.ceil(count / capability.batch_size)
    capability.train_basic(_OneBatchTraversal(nodes), epoch=0)

    assert len(step_calls) == expected_batches

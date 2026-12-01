"""`LossShortlist`: a per-epoch subsample scored by a real forward pass.

`docs/ivalue_gate_result.md` found predicted I-value uncorrelated with realised learning
gain while a sample's current loss predicts it at Spearman +0.33 for free. This is that
signal, made available to selection. These tests pin: disabled is a total no-op (no extra
forward passes, ever); a node outside this epoch's sample returns `None` rather than a
stale or default value; scoring never leaks gradient and never permanently changes the
model's train/eval mode; and node-to-loss identity is exact, not merely "the right count".
"""

import random

import pytest
import torch

from trainers.capabilities.loss_shortlist import LossShortlist


class _Node:
    def __init__(self, node_id, loss_value=0.0, loadable=True):
        self.node_id = node_id
        self.loss_value = loss_value
        self.loadable = loadable

    def get_label(self):
        return 0.0


class _StubModel:
    """Records enough about how it was called to check `refresh`'s discipline: eval mode,
    no_grad, and mode restored afterward -- without needing a real CNN or real images."""

    def __init__(self, start_training=True):
        self.training = start_training
        self.eval_calls = 0
        self.train_calls = 0
        self.was_training_during_call = None
        self.grad_enabled_during_call = None

    def eval(self):
        self.training = False
        self.eval_calls += 1

    def train(self, mode=True):
        self.training = mode
        self.train_calls += 1

    def __call__(self, images):
        self.was_training_during_call = self.training
        self.grad_enabled_during_call = torch.is_grad_enabled()
        return images  # identity: the stub preprocessor already encodes the target loss


class _StubTrainer:
    def __init__(self, model):
        self.models = [model]


class _StubCapability:
    """Stands in for `DQNCapability`: `refresh` only needs `.trainer`, `_preprocess_batch`,
    and `_per_sample_bce` off of it."""

    def __init__(self, model):
        self.trainer = _StubTrainer(model)
        self.preprocess_calls = []

    def _preprocess_batch(self, chunk):
        self.preprocess_calls.append(list(chunk))
        loadable = [node for node in chunk if node.loadable]
        if not loadable:
            return None, None
        images = torch.tensor(
            [[node.loss_value] for node in loadable], dtype=torch.float32
        )
        return images, loadable

    def _per_sample_bce(self, logits, labels, detach=True):
        # Identity: the stub model already returned exactly the intended loss value, so
        # whatever `refresh` stores must equal each node's `loss_value` unchanged.
        return logits.reshape(-1).float()


class _StubGraph:
    def __init__(self, nodes):
        self._nodes = nodes

    def get_nodes(self):
        return self._nodes


def _nodes(count, loadable=True):
    return [_Node(f"n{i}", loss_value=float(i), loadable=loadable) for i in range(count)]


def test_disabled_shortlist_never_touches_the_model():
    shortlist = LossShortlist(size=0)
    assert shortlist.enabled is False

    model = _StubModel()
    capability = _StubCapability(model)
    shortlist.refresh(
        capability=capability, graph=_StubGraph(_nodes(20)),
        rng=random.Random(0), epoch=0,
    )

    assert capability.preprocess_calls == [], "disabled must do zero forward passes"
    assert shortlist.nodes() == []
    assert shortlist.score(_Node("n0")) is None


def test_a_node_outside_this_epochs_sample_scores_none():
    all_nodes = _nodes(50)
    shortlist = LossShortlist(size=10, batch_size=100)
    capability = _StubCapability(_StubModel())
    shortlist.refresh(
        capability=capability, graph=_StubGraph(all_nodes),
        rng=random.Random(1), epoch=0,
    )

    assert len(shortlist.nodes()) == 10
    scored = set(shortlist.nodes())
    unscored = [node for node in all_nodes if node not in scored]
    assert unscored, "the sample must not cover the whole 50-node graph"
    assert shortlist.score(unscored[0]) is None


def test_refresh_populates_exactly_size_entries():
    shortlist = LossShortlist(size=7, batch_size=3)
    capability = _StubCapability(_StubModel())
    shortlist.refresh(
        capability=capability, graph=_StubGraph(_nodes(40)),
        rng=random.Random(2), epoch=0,
    )
    assert len(shortlist.nodes()) == 7
    assert shortlist.summary()["count"] == 7


def test_size_larger_than_the_graph_scores_every_node():
    nodes = _nodes(5)
    shortlist = LossShortlist(size=1000, batch_size=100)
    capability = _StubCapability(_StubModel())
    shortlist.refresh(
        capability=capability, graph=_StubGraph(nodes),
        rng=random.Random(3), epoch=0,
    )
    assert set(shortlist.nodes()) == set(nodes)


def test_scores_are_keyed_correctly_not_just_the_right_count():
    nodes = _nodes(6)
    shortlist = LossShortlist(size=6, batch_size=4)
    capability = _StubCapability(_StubModel())
    shortlist.refresh(
        capability=capability, graph=_StubGraph(nodes),
        rng=random.Random(4), epoch=0,
    )
    for node in nodes:
        assert shortlist.score(node) == pytest.approx(node.loss_value), (
            "a node's stored score must be its own measured loss, not another node's"
        )


def test_scoring_runs_under_no_grad_and_in_eval_mode():
    model = _StubModel(start_training=True)
    capability = _StubCapability(model)
    shortlist = LossShortlist(size=5, batch_size=10)
    shortlist.refresh(
        capability=capability, graph=_StubGraph(_nodes(5)),
        rng=random.Random(5), epoch=0,
    )
    assert model.was_training_during_call is False, "must forward in eval mode"
    assert model.grad_enabled_during_call is False, "must forward under no_grad"


def test_model_train_mode_is_restored_after_refresh():
    model = _StubModel(start_training=True)
    capability = _StubCapability(model)
    LossShortlist(size=5, batch_size=10).refresh(
        capability=capability, graph=_StubGraph(_nodes(5)),
        rng=random.Random(6), epoch=0,
    )
    assert model.training is True, "a training-mode model must return to training mode"
    assert model.eval_calls == 1
    assert model.train_calls == 1


def test_an_already_eval_model_is_left_in_eval_mode():
    """The guard is `if was_training: model.train()` -- an eval-mode model (e.g. a
    validation-time caller) must not be flipped into training mode as a side effect."""
    model = _StubModel(start_training=False)
    capability = _StubCapability(model)
    LossShortlist(size=5, batch_size=10).refresh(
        capability=capability, graph=_StubGraph(_nodes(5)),
        rng=random.Random(7), epoch=0,
    )
    assert model.training is False
    assert model.train_calls == 0


def test_unloadable_nodes_are_skipped_not_crashed():
    nodes = _nodes(6, loadable=False) + _nodes(4, loadable=True)
    # The 4 loadable nodes have ids n0-n3 (from the second `_nodes` call), colliding with
    # the first batch's ids -- disambiguate by object identity, which `.score` uses.
    shortlist = LossShortlist(size=10, batch_size=3)
    capability = _StubCapability(_StubModel())
    shortlist.refresh(
        capability=capability, graph=_StubGraph(nodes),
        rng=random.Random(8), epoch=0,
    )
    loadable_nodes = [node for node in nodes if node.loadable]
    assert set(shortlist.nodes()) == set(loadable_nodes)
    for node in nodes:
        if not node.loadable:
            assert shortlist.score(node) is None


def test_refresh_splits_the_sample_into_batches():
    shortlist = LossShortlist(size=10, batch_size=4)
    capability = _StubCapability(_StubModel())
    shortlist.refresh(
        capability=capability, graph=_StubGraph(_nodes(40)),
        rng=random.Random(9), epoch=0,
    )
    assert len(capability.preprocess_calls) == 3  # ceil(10 / 4)
    assert [len(chunk) for chunk in capability.preprocess_calls] == [4, 4, 2]


def test_summary_reports_count_mean_and_median():
    shortlist = LossShortlist(size=3, batch_size=10)
    capability = _StubCapability(_StubModel())
    nodes = [_Node("a", loss_value=1.0), _Node("b", loss_value=2.0), _Node("c", loss_value=3.0)]
    shortlist.refresh(
        capability=capability, graph=_StubGraph(nodes),
        rng=random.Random(10), epoch=2,
    )
    summary = shortlist.summary()
    assert summary["count"] == 3
    assert summary["mean_loss"] == pytest.approx(2.0)
    assert summary["median_loss"] == pytest.approx(2.0)
    assert summary["epoch"] == 2


def test_a_fresh_refresh_replaces_the_previous_epochs_scores():
    """Staleness must be bounded to one epoch: a node dropped from this epoch's sample
    must not still answer with last epoch's score."""
    nodes = _nodes(3)
    shortlist = LossShortlist(size=3, batch_size=10)
    capability = _StubCapability(_StubModel())
    shortlist.refresh(
        capability=capability, graph=_StubGraph(nodes),
        rng=random.Random(11), epoch=0,
    )
    assert shortlist.score(nodes[0]) is not None

    shortlist.refresh(
        capability=capability, graph=_StubGraph(_nodes(3)),  # a disjoint set of node objects
        rng=random.Random(12), epoch=1,
    )
    assert shortlist.score(nodes[0]) is None, "stale entries from the previous epoch must be gone"

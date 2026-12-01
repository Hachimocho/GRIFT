"""A per-epoch shortlist of nodes scored by measured loss, not a learned proxy.

`docs/ivalue_gate_result.md` found predicted I-value ranks realised learning gain at
Spearman +0.0102 (chance), against a sample's *current loss*, which ranks it at +0.3306 for
free -- the training loop already computes it for every visited node. Every learned
estimator gated since (`run_outputs/gate_*`) tops out around +0.18, still well short. This
module is that +0.33 signal, made available to *unvisited* nodes too: a bounded uniform
subsample, scored by an actual forward pass under the model's current weights, refreshed
every epoch because the signal is non-stationary (the gate doc: the same node's measured
gain correlates only +0.257 between two consecutive epochs).

Disabled by default (`size=0`), so a run that never passes `--ivalue-shortlist` is
unaffected -- `refresh` is then a no-op and `score` always returns `None`, so callers fall
back to whatever they used before this existed.
"""

import statistics
import time

import torch


class LossShortlist:
    """Owns one epoch's worth of (node -> measured loss) pairs.

    Keyed by node object, matching `IValueTraversal`'s own `pointer_data['i_values']` cache
    rather than `NodeTrainingState`'s node-id keying: `node_state.py` keys by id because it
    must survive a graph rebuilt from cache *across runs*, which does not apply here -- a
    shortlist never outlives the epoch that built it, let alone the process.
    """

    def __init__(self, size=0, batch_size=256, enabled=None):
        self.size = max(0, int(size or 0))
        self.batch_size = max(1, int(batch_size or 256))
        # `enabled=None` derives from size, so `LossShortlist()` with no arguments is the
        # off state a bare `IValueTraversal`/`DQNCapability` construction expects.
        self.enabled = (self.size > 0) if enabled is None else (bool(enabled) and self.size > 0)
        self._scores = {}
        self.last_refresh_epoch = None
        self.last_refresh_seconds = None

    def refresh(self, capability, graph, rng, epoch):
        """Rescore a fresh uniform subsample under the model's current weights.

        `capability` supplies `_preprocess_batch` and `_per_sample_bce` (both on
        `DQNCapability`), so the shortlist's loss is defined identically to the loss
        training actually optimizes rather than a second, potentially-diverging
        implementation. Runs under `no_grad` in eval mode and restores the model's prior
        mode and `requires_grad` state are untouched -- this is a measurement pass, not a
        training step, and must not perturb one.
        """
        if not self.enabled:
            return

        start = time.monotonic()
        all_nodes = list(graph.get_nodes())
        sample = rng.sample(all_nodes, min(self.size, len(all_nodes))) if all_nodes else []

        model = capability.trainer.models[0]
        # `CNNModel` is not an `nn.Module` -- it wraps one and exposes mode as a
        # `current_mode` string ("train"/"eval") rather than the usual boolean `.training`,
        # the same duck-typing split `BasicTrainingCapability.train_basic` already handles
        # for its own `.train()` call. Support both so this also works against a bare
        # `nn.Module` in tests.
        was_training = (
            getattr(model, 'current_mode', None) == 'train'
            if hasattr(model, 'current_mode') else bool(getattr(model, 'training', True))
        )
        model.eval()
        scores = {}
        try:
            with torch.no_grad():
                for start_index in range(0, len(sample), self.batch_size):
                    chunk = sample[start_index:start_index + self.batch_size]
                    images, loaded = capability._preprocess_batch(chunk)
                    if images is None or not loaded:
                        continue
                    labels = [float(node.get_label()) for node in loaded]
                    if hasattr(model, 'forward_with_uncertainty'):
                        # `update_precision=False`: this pass must not perturb SNGP's
                        # running precision matrix, which a real training step would.
                        bundle = model.forward_with_uncertainty(
                            images, nodes=loaded, update_precision=False,
                            use_mc_dropout=False, compute_variance=False,
                        )
                        logits = bundle.logits
                    else:
                        logits = model(images)
                    per_sample = capability._per_sample_bce(logits, labels, detach=True)
                    for node, loss in zip(loaded, per_sample.tolist()):
                        scores[node] = loss
        finally:
            if was_training:
                model.train()

        self._scores = scores
        self.last_refresh_epoch = int(epoch or 0)
        self.last_refresh_seconds = time.monotonic() - start

    def score(self, node):
        """The node's measured loss, or `None` if it was not in this epoch's sample."""
        return self._scores.get(node)

    def nodes(self):
        """Every node this epoch's refresh actually scored, for drawing real candidates."""
        return list(self._scores.keys())

    def summary(self):
        if not self._scores:
            return {
                'count': 0, 'mean_loss': None, 'median_loss': None,
                'refresh_seconds': self.last_refresh_seconds, 'epoch': self.last_refresh_epoch,
            }
        values = list(self._scores.values())
        return {
            'count': len(values),
            'mean_loss': sum(values) / len(values),
            'median_loss': statistics.median(values),
            'refresh_seconds': self.last_refresh_seconds,
            'epoch': self.last_refresh_epoch,
        }

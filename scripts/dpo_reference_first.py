"""Compute the frozen reference before retaining policy gradients; objective unchanged."""

def reference_first_class(base):
    class ReferenceFirstDPOTrainer(base):
        def get_batch_loss_metrics(self, model, batch, train_eval='train'):
            reference = super().compute_reference_log_probs(model, batch)
            self._reference_first_cache = (id(batch), reference)
            try:
                return super().get_batch_loss_metrics(model, batch, train_eval)
            finally:
                del self._reference_first_cache

        def compute_reference_log_probs(self, model, batch):
            cached = getattr(self, '_reference_first_cache', None)
            if cached is not None and cached[0] == id(batch):
                return cached[1]
            return super().compute_reference_log_probs(model, batch)
    return ReferenceFirstDPOTrainer


def install():
    from llamafactory.train.dpo import workflow
    from llamafactory.train.dpo.trainer import CustomDPOTrainer
    workflow.CustomDPOTrainer = reference_first_class(CustomDPOTrainer)
    return 'frozen_sft_reference_before_policy_forward; same DPO objective'


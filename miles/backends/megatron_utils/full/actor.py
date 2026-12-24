"""Tinker full fine-tuning trainer: one model (slot 0) trains the base weights.

The command surface mirrors ``lora.actor.MultiLoRATrainRayActor``; sampler
weights reach the engines through the base actor's ``update_weights``, which
the gateway brackets with the inference controller.
"""

from contextlib import ExitStack

from miles.backends.megatron_utils.actor import MegatronTrainRayActor
from miles.backends.megatron_utils.full import model as full_model
from miles.backends.megatron_utils.full.reference import ReferencePolicy
from miles.backends.training_utils.checkpoint.adapter.commit import UncommittedAdapterDir
from miles.backends.training_utils.data.rollout import get_data_iterator, get_rollout_data
from miles.backends.training_utils.parallel import get_parallel_state
from miles.utils.object_store import StoreObjectRef
from miles.utils.tracking_utils.structured_log import with_logs


class FullTinkerTrainRayActor(MegatronTrainRayActor):
    _tinker_reference: ReferencePolicy | None = None

    def _load_auxiliary_checkpoints(self) -> None:
        super()._load_auxiliary_checkpoints()
        # --tinker-kl-coef: keep the starting weights as the KL reference (full/reference.py)
        if float(getattr(self.args, "tinker_kl_coef", 0.0) or 0.0) > 0.0:
            self._tinker_reference = ReferencePolicy(
                self.weights_backuper, set_active_tag=lambda tag: setattr(self, "_active_model_tag", tag)
            )

    def _add_reference_log_probs(self, batch_id: int, rollout_data) -> None:
        """Score the batch with the starting weights into rollout_data["ref_log_probs"] (the KL term's input)."""

        def score() -> dict:
            data_iterator, num_microbatches = get_data_iterator(self.args, self.model, rollout_data)
            return self._compute_log_prob(data_iterator, num_microbatches, rollout_id=batch_id, store_prefix="ref_")

        outputs = self._tinker_reference.score(score)
        if "ref_log_probs" in outputs:  # stages without the LM head score nothing
            rollout_data["ref_log_probs"] = outputs["ref_log_probs"]

    @with_logs
    def forward_backward(self, batch_id: int, rollout_data_ref: StoreObjectRef) -> dict:
        return self._run_batch(batch_id, rollout_data_ref, forward_only=False)

    @with_logs
    def forward_only(self, batch_id: int, rollout_data_ref: StoreObjectRef) -> dict:
        """Same loss pass as forward_backward, without the backward."""
        return self._run_batch(batch_id, rollout_data_ref, forward_only=True)

    def _run_batch(self, batch_id: int, rollout_data_ref: StoreObjectRef, *, forward_only: bool) -> dict:
        self._heartbeat.bump()
        with ExitStack() as stack:
            rollout_data, store_get_result = get_rollout_data(
                args=self.args,
                rollout_data_ref=rollout_data_ref,
                output_store=self.output_store,
                train_parallel_config=get_parallel_state().train_parallel_config(supports_precomputed_schedule=True),
                token_space_processor=self.token_space_processor,
            )
            stack.enter_context(store_get_result)
            if self._tinker_reference is not None and not forward_only:
                self._add_reference_log_probs(batch_id, rollout_data)
            result = full_model.forward_backward(
                self.args,
                batch_id,
                self.model,
                self.optimizer,
                rollout_data,
                forward_only=forward_only,
                output_store=self.output_store,
            )
        self.prof.step(rollout_id=batch_id)
        return result

    @with_logs
    def optim_step(self, adam_params_by_slot: dict[int, dict]) -> dict[int, dict]:
        self._heartbeat.bump()
        ((slot, adam_params),) = adam_params_by_slot.items()  # full fine-tuning serves a single model
        metrics = full_model.optim_step(self.args, self.model, self.optimizer, adam_params)
        if self._tinker_reference is not None:
            self._tinker_reference.weights_changed()
            metrics.update(self._tinker_reference.pop_window_metrics())
        return {slot: metrics}

    @with_logs
    def load_slot(self, slot: int, rank: int, alpha: float, source: dict | None = None) -> dict | None:
        """A new model starts from the base weights; a load_state restores a full checkpoint. rank/alpha unused."""
        self._heartbeat.bump()
        if source is None:
            full_model.reset_to_base(self.args, self.model, self.optimizer)
        else:
            full_model.load_state(self.args, self.model, self.optimizer, source["path"], source["load_optimizer"])
        if self._tinker_reference is not None:
            self._tinker_reference.weights_changed()
        return None

    @with_logs
    def save_slot(
        self, slot: int, root: str, name: str, tenant_digest: str, parametrization_fields: dict
    ) -> UncommittedAdapterDir:
        self._heartbeat.bump()
        return full_model.save_state(
            self.args,
            self.model,
            self.optimizer,
            root=root,
            name=name,
            tenant_digest=tenant_digest,
            parametrization_fields=parametrization_fields,
        )

    @with_logs
    def export_slot(
        self, slot: int, root: str, name: str, tenant_digest: str, parametrization_fields: dict
    ) -> UncommittedAdapterDir:
        raise NotImplementedError("full fine-tuning publishes sampler weights with update_weights, not export_slot")

    @with_logs
    def unload_slot(self, slot: int) -> dict | None:
        """The model's pending gradients die with it; its weights stay until the next model resets them."""
        full_model.discard_grads(self.model, self.optimizer)
        return None

"""Tinker full fine-tuning trainer: one model (slot 0) trains the base weights.

The command surface mirrors ``lora.actor.MultiLoRATrainRayActor``; sampler
weights reach the engines through the base actor's ``update_weights``, which
the gateway brackets with the inference controller.
"""

from contextlib import ExitStack

from miles.backends.megatron_utils.actor import MegatronTrainRayActor
from miles.backends.megatron_utils.full import model as full_model
from miles.backends.megatron_utils.full.online_draft import OnlineDraft
from miles.backends.training_utils.checkpoint.adapter.commit import UncommittedAdapterDir
from miles.backends.training_utils.data.rollout import get_rollout_data
from miles.backends.training_utils.parallel import get_parallel_state
from miles.utils.object_store import StoreObjectRef
from miles.utils.tracking_utils.structured_log import with_logs


class FullTinkerTrainRayActor(MegatronTrainRayActor):
    def _init_training_state(self) -> None:
        super()._init_training_state()
        if self.args.train_dflash:
            if len(self.model) != 1 or self.weight_updater is None or self.hf_config.model_type != "muse_glimmer":
                raise ValueError("online DFlash requires a single Glimmer model chunk and live rollout engines")
            path = self.args.sglang.common_value("speculative_draft_model_path")
            draft = OnlineDraft(self.model[0], path, get_parallel_state().tp)
            if draft.draft.block != self.args.sglang.common_value("speculative_num_draft_tokens"):
                raise ValueError("the assistant block size must match SGLang's draft token count")
            # This plain object is deliberately outside Megatron's policy parameter tree.
            self.model[0].online_draft = draft
            self.weight_updater.draft_weights = draft.draft.named_parameters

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
        return {slot: full_model.optim_step(self.args, self.model, self.optimizer, adam_params)}

    @with_logs
    def load_slot(self, slot: int, rank: int, alpha: float, source: dict | None = None) -> dict | None:
        """A new model starts from the base weights; a load_state restores a full checkpoint. rank/alpha unused."""
        self._heartbeat.bump()
        if source is None:
            full_model.reset_to_base(self.args, self.model, self.optimizer)
        else:
            full_model.load_state(self.args, self.model, self.optimizer, source["path"], source["load_optimizer"])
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

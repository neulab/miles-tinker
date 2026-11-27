from miles.ray.specs import inference, train
from miles.utils.tinker_args import is_critic_only_server
from miles.utils.workers.worker_spec import BaseWorkerSpec


def compute_specs(args) -> list[BaseWorkerSpec]:
    return [
        *inference.specs_router(args),
        # A critic-only Tinker gateway samples nothing, so it runs no session server either.
        *([] if is_critic_only_server(args) else [inference.spec_session_server(args)]),
        *inference.specs_inference_engine(args),
        *train.specs_trainer(args),
    ]

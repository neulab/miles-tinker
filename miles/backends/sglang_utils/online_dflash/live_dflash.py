"""Use SGLang's per-layer context KV path so every draft weight update takes effect."""

from sglang.srt.models import dflash


class DFlash2DraftModel(dflash.DFlash2DraftModel):
    supports_fused_context_kv = False


# SGLang resolves the checkpoint architecture by EntryClass.__name__.
EntryClass = DFlash2DraftModel

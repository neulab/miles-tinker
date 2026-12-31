"""SGLang external model package for online DFlash-2 engines only."""

from sglang.srt.environ import envs

# SGLang skips individual modules on import errors. Import here so a missing
# implementation fails startup instead of silently selecting the stock class.
from miles.backends.sglang_utils.online_dflash import live_dflash

if live_dflash.__name__.split(".")[-1] in envs.SGLANG_DISABLED_MODEL_ARCHS.get():
    raise RuntimeError("--train-dflash requires live_dflash in the SGLang model registry")

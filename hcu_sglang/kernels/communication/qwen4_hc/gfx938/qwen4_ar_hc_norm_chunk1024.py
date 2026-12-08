from .qwen4_ar_hc_norm_chunk4096 import Qwen4ArHc as ChunkArHc
from .qwen4_ar_hc_norm_wave import DEFAULT_WAVES, MAX_CTAS


class Qwen4ArHc(ChunkArHc):
    def __init__(
        self, group, device, max_rows=256, *, waves=DEFAULT_WAVES,
        max_ctas=MAX_CTAS, exact_norm=False,
    ):
        super().__init__(
            group, device, max_rows, waves=waves, max_ctas=max_ctas,
            exact_norm=exact_norm, chunk_rows=1024,
        )

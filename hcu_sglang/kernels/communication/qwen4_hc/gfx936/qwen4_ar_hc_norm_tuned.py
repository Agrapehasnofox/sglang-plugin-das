from .qwen4_ar_hc_norm_wave import Qwen4ArHc as Narrow
from .qwen4_ar_hc_norm_wavewide import Qwen4ArHc as Wide


class Qwen4ArHc:
    def __init__(self, group, device, max_rows=256):
        self.narrow = Narrow(group, device, max_rows)
        self.wide = None
        if max_rows > 128:
            try:
                self.wide = Wide(group, device, max_rows, max_ctas=256)
            except BaseException:
                self.narrow.close()
                raise
        self._limits = {
            "narrow": self.narrow._limits,
            "wide": self.wide._limits if self.wide is not None else None,
        }

    def forward(self, x, *args, **kwargs):
        operator = self.wide if x.shape[0] > 128 and self.wide is not None else self.narrow
        return operator.forward(x, *args, **kwargs)

    def check_status(self):
        self.narrow.check_status()
        if self.wide is not None:
            self.wide.check_status()

    def close(self):
        if self.wide is not None:
            self.wide.close()
        self.narrow.close()

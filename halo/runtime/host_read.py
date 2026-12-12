"""Event-scoped host reads of small metric tensors."""

import torch


class HostRead:
    """Own the CPU snapshot until its producer stream has finished the copy."""

    def __init__(self, values: torch.Tensor):
        values = values.detach()
        self.ready = None
        if values.is_cuda:
            self.host = torch.empty_like(values, device="cpu", pin_memory=True)
            self.host.copy_(values, non_blocking=True)
            self.ready = torch.cuda.Event()
            self.ready.record(torch.cuda.current_stream(values.device))
        else:
            self.host = values.to("cpu", copy=True)

    def tolist(self):
        if self.ready is not None:
            self.ready.synchronize()
        return self.host.tolist()

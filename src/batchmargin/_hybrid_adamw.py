import torch


TENSOR_COUNT = 12
_MIN_8BIT_ELEMENTS = 4096


class HybridUnavailable(ValueError):
    """The model cannot be split into the tested fused and 8-bit groups."""


class HybridAdamW(torch.optim.Optimizer):
    """Run fused AdamW and AdamW8bit on disjoint parameters."""

    def __init__(self, fused, quantized):
        self._fused = fused
        self._quantized = quantized
        self._split_fixed = False
        super().__init__([*fused.param_groups, *quantized.param_groups], {})
        self._split_fixed = True
        self._sync_children()

    def _sync_children(self):
        # Schedulers must change the same learning rates read by the children.
        self.param_groups = [*self._fused.param_groups, *self._quantized.param_groups]
        self._refresh_state()

    def _refresh_state(self):
        self.state = {**self._fused.state, **self._quantized.state}

    def add_param_group(self, param_group):
        if self._split_fixed:
            raise ValueError("Hybrid AdamW has a fixed parameter split.")
        super().add_param_group(param_group)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._fused.step()
        self._quantized.step()
        self._refresh_state()
        return loss

    def state_dict(self):
        return {"fused": self._fused.state_dict(), "8bit": self._quantized.state_dict()}

    def load_state_dict(self, state_dict):
        self._fused.load_state_dict(state_dict["fused"])
        self._quantized.load_state_dict(state_dict["8bit"])
        self._sync_children()


def make_hybrid_adamw(
    params, fused_builder, quantized_builder, *, lr=1e-3, betas=(.9, .999), eps=1e-8, weight_decay=.01,
):
    parameters = tuple(params)
    if any(not isinstance(param, torch.Tensor) for param in parameters):
        raise HybridUnavailable("Hybrid AdamW needs a flat iterable of parameters.")
    # Stable sorting keeps equal-size tensors in model parameter order.
    eligible = [param for param in parameters if param.requires_grad and param.numel() >= _MIN_8BIT_ELEMENTS]
    selected = sorted(eligible, key=lambda param: param.numel(), reverse=True)[:TENSOR_COUNT]
    selected_ids = {id(param) for param in selected}
    remaining = [param for param in parameters if id(param) not in selected_ids]
    if len(selected_ids) != TENSOR_COUNT or not remaining:
        raise HybridUnavailable("Hybrid AdamW needs twelve eligible tensors and a remaining fused group.")
    if len({id(param) for param in parameters}) != len(parameters):
        raise ValueError("Hybrid AdamW requires unique parameters.")
    options = {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay}
    return HybridAdamW(fused_builder(remaining, **options), quantized_builder(selected, **options))

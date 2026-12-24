"""Single-GPU AdamW with selected FP32 moments stored in pinned host memory."""

import torch
from torch.optim import AdamW
from torch.optim._functional import adamw


MOMENTS = ("exp_avg", "exp_avg_sq")


class OffloadedAdamW(AdamW):
    def __init__(self, params, *, offload_tensors, lr, betas, eps, weight_decay):
        params = tuple(params)
        if (not params or any(not isinstance(p, torch.Tensor) or p.dtype != torch.float32
                              or not p.is_cuda or not p.is_contiguous() for p in params)
                or len({p.device for p in params}) != 1 or len({id(p) for p in params}) != len(params)):
            raise ValueError("Supply unique contiguous FP32 parameters on one CUDA device.")
        eligible = [p for p in params if p.requires_grad]
        if type(offload_tensors) is not int or not 1 <= offload_tensors <= len(eligible):
            raise ValueError("offload_tensors must be within the trainable parameter count.")
        selected = sorted(eligible, key=lambda p: p.numel(), reverse=True)[:offload_tensors]
        self._selected = frozenset(selected)
        self._device = params[0].device
        self._stream = None
        self._staging = None
        self._staging_size = max(p.numel() for p in selected)
        super().__init__(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                         foreach=False, fused=True)

    def add_param_group(self, param_group):
        if getattr(self, "param_groups", None):
            raise ValueError("Offloaded AdamW uses a fixed, flat parameter group.")
        super().add_param_group(param_group)

    def _state_for(self, param, *, pinned):
        state = self.state[param]
        if not state:
            state["step"] = torch.zeros((), device=self._device, dtype=torch.float32)
            for name in MOMENTS:
                state[name] = torch.zeros(param.shape, dtype=torch.float32,
                                          device="cpu" if pinned else self._device, pin_memory=pinned)
        return state

    def _update(self, params, first, second, steps):
        group = self.param_groups[0]
        beta1, beta2 = group["betas"]
        adamw(params, [p.grad for p in params], first, second, [], steps, fused=True,
              foreach=False, amsgrad=False, beta1=beta1, beta2=beta2, lr=group["lr"],
              weight_decay=group["weight_decay"], eps=group["eps"], maximize=False)

    @torch.no_grad()
    def step(self, closure=None):
        stream = torch.cuda.current_stream(self._device)
        if self._stream is not None and self._stream != stream:
            raise RuntimeError("Use offloaded AdamW on one CUDA stream.")
        if getattr(self, "grad_scale", None) is not None or getattr(self, "found_inf", None) is not None:
            raise ValueError("Offloaded AdamW supports BF16 or FP32 training without GradScaler.")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Offloaded AdamW requires eager optimizer updates.")
        self._stream = stream
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        active = [p for p in self.param_groups[0]["params"] if p.grad is not None]
        if any(p.grad.layout != torch.strided for p in active):
            raise ValueError("Offloaded AdamW requires dense gradients.")
        resident = [p for p in active if p not in self._selected]
        if resident:
            states = [self._state_for(p, pinned=False) for p in resident]
            self._update(resident, [s[MOMENTS[0]] for s in states], [s[MOMENTS[1]] for s in states],
                         [s["step"] for s in states])
        for param in active:
            if param not in self._selected:
                continue
            if self._staging is None:
                self._staging = tuple(torch.empty(self._staging_size, device=self._device, dtype=torch.float32)
                                      for _ in MOMENTS)
            state = self._state_for(param, pinned=True)
            staged = tuple(block[:param.numel()].view_as(param) for block in self._staging)
            for key, buffer in zip(MOMENTS, staged, strict=True):
                buffer.copy_(state[key], non_blocking=True)
            self._update([param], [staged[0]], [staged[1]], [state["step"]])
            for key, buffer in zip(MOMENTS, staged, strict=True):
                state[key].copy_(buffer, non_blocking=True)
        return loss

    @property
    def pinned_state_bytes(self):
        return sum(t.numel() * t.element_size() for param in self._selected
                   for key in MOMENTS if (t := self.state.get(param, {}).get(key)) is not None)

    def state_dict(self):
        if self._stream is not None:
            self._stream.synchronize()
        return super().state_dict()

    def load_state_dict(self, state_dict):
        if self._stream is not None:
            self._stream.synchronize()
        groups = state_dict["param_groups"]
        if len(groups) != 1:
            raise ValueError("Offloaded AdamW requires a single checkpoint parameter group.")
        group = groups[0]
        if (group.get("amsgrad") or group.get("maximize") or group.get("differentiable")
                or group.get("capturable")):
            raise ValueError("Optimizer checkpoint uses unsupported AdamW options.")
        params = self.param_groups[0]["params"]
        by_id = dict(zip(group["params"], params, strict=True))
        state = dict(state_dict["state"])
        restore = {}
        for key, param in by_id.items():
            if param in self._selected and key in state and state[key]:
                row = state[key]
                restore[param] = {}
                for name in MOMENTS:
                    source = row[name]
                    if source.shape != param.shape or source.dtype != torch.float32:
                        raise ValueError("Offloaded AdamW requires matched FP32 checkpoint moments.")
                    host = torch.empty(param.shape, dtype=torch.float32, pin_memory=True)
                    host.copy_(source)
                    restore[param][name] = host
                state[key] = {"step": row["step"].detach().clone()}
            elif key in state:
                state[key] = {name: value.detach().clone() if torch.is_tensor(value) and value.device == self._device
                              else value for name, value in state[key].items()}
        safe_group = {**group, "fused": True, "foreach": False, "capturable": False}
        super().load_state_dict({"state": state, "param_groups": [safe_group]})
        for param, moments in restore.items():
            self.state[param].update(moments)
        self._stream = None

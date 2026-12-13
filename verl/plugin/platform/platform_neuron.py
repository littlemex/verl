# Copyright 2026 Amazon.com, Inc. or its affiliates. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""AWS Neuron (Trainium / Inferentia) platform implementation.

Training uses torch-neuronx, which registers the ``neuron`` device as
PrivateUse1 and provides ``torch.neuron``. Rollout runs on vLLM Neuron, which
is usually installed in a different image without torch-neuronx, so every
method here must also work in a process that only has ``vllm_neuron``.

Ray resource: Ray's built-in ``neuron_cores`` resource rejects fractional
requests, and verl requests ``1 / max_colocate_count`` per worker. The
platform therefore uses a custom resource, ``NEURON`` by default, which the
node must advertise (``ray start --resources='{"NEURON": 1}'``). Core
visibility is left to the process environment (for example
``NEURON_RT_VISIBLE_CORES`` from the Kubernetes device plugin), so the
visible-devices variable verl writes per worker is a variable Neuron ignores.
"""

import importlib.util
import logging
import os
from contextlib import contextmanager
from types import ModuleType
from typing import Any, Optional

import torch

from .platform_base import PlatformBase
from .platform_manager import PlatformRegistry

logger = logging.getLogger(__name__)


def _ensure_torch_neuron() -> bool:
    # ``torch.neuron`` can exist without torch-neuronx (vLLM Neuron's worker sets
    # an attribute of that name), so only torch-neuronx's module counts.
    if importlib.util.find_spec("torch_neuronx") is None:
        return False
    if hasattr(torch, "neuron") and hasattr(torch.neuron, "empty_cache"):
        return True
    try:
        import torch_neuronx  # noqa: F401
    except Exception as e:  # pragma: no cover - depends on the image
        logger.debug("torch_neuronx failed to import: %s", e)
    return hasattr(torch, "neuron") and hasattr(torch.neuron, "empty_cache")


def _host_device_module() -> ModuleType:
    """``torch.cpu`` plus no-op memory calls that verl makes on its device module."""
    module = ModuleType("verl_neuron_host_device")
    module.__dict__.update({k: getattr(torch.cpu, k) for k in dir(torch.cpu) if not k.startswith("__")})
    for name in ("empty_cache", "ipc_collect", "reset_peak_memory_stats"):
        module.__dict__.setdefault(name, lambda *args, **kwargs: None)
    for name in ("memory_allocated", "memory_reserved", "max_memory_allocated", "max_memory_reserved"):
        module.__dict__.setdefault(name, lambda *args, **kwargs: 0)
    module.__dict__.setdefault("mem_get_info", lambda *args, **kwargs: (0, 0))
    return module


_HOST_DEVICE_MODULE = _host_device_module()


def _has_neuron_stack() -> bool:
    return any(importlib.util.find_spec(m) is not None for m in ("torch_neuronx", "vllm_neuron"))


@PlatformRegistry.register(platform="aws")
class PlatformNeuron(PlatformBase):
    """Platform backend for AWS Neuron devices."""

    @property
    def device_name(self) -> str:
        return "neuron"

    @property
    def vendor_name(self) -> str:
        return "aws"

    @property
    def device_module(self) -> ModuleType:
        # A rollout process has vLLM Neuron but not torch-neuronx; verl's own
        # tensors there live on the host, so a host stand-in is returned.
        return torch.neuron if _ensure_torch_neuron() else _HOST_DEVICE_MODULE

    def is_available(self) -> bool:
        return _ensure_torch_neuron() and torch.neuron.is_available()

    def is_platform_available(self, use_smi_check=False) -> bool:
        if use_smi_check:
            return _has_neuron_stack()
        return self.is_available()

    def current_device(self) -> int:
        return torch.neuron.current_device() if self.is_available() else 0

    def device_count(self) -> int:
        return torch.neuron.device_count() if self.is_available() else 0

    def set_device(self, device_index: int) -> None:
        if self.is_available():
            torch.neuron.set_device(device_index)

    def synchronize(self, device_index: Optional[int] = None) -> None:
        if self.is_available():
            torch.neuron.synchronize(device_index)

    def manual_seed(self, seed: int) -> None:
        if self.is_available():
            torch.neuron.manual_seed(seed)

    def manual_seed_all(self, seed: int) -> None:
        if self.is_available():
            torch.neuron.manual_seed_all(seed)

    def set_allocator_settings(self, settings: str) -> None:
        return None

    def empty_cache(self) -> None:
        if self.is_available():
            torch.neuron.empty_cache()

    def get_device_capability(self, device_index: int = 0) -> tuple[Optional[int], Optional[int]]:
        return (None, None)

    def communication_backend_name(self) -> str:
        return "neuron"

    def visible_devices_envvar(self) -> str:
        return "VERL_NEURON_ASSIGNED_DEVICES"

    @contextmanager
    def nvtx_range(self, msg: str):
        yield

    def profiler_start(self) -> None:
        return None

    def profiler_stop(self) -> None:
        return None

    def ray_resource_name(self) -> str:
        return os.environ.get("VERL_NEURON_RAY_RESOURCE", "NEURON")

    def ray_noset_envvars(self) -> list[str]:
        return []

    def is_ipc_supported(self) -> bool:
        return False

    def rollout_env_vars(self) -> dict[str, str]:
        return {"NEURON_SKIP_EFA_AFFINITY": os.environ.get("NEURON_SKIP_EFA_AFFINITY", "1")}

    def cudart(self) -> Any:
        return None

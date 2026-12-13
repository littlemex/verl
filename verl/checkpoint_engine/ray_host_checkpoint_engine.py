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
"""Device-neutral checkpoint engine that moves weights through host memory and Ray.

Trainer rank 0 copies the full parameters to CPU and publishes them to a Ray
actor; each rollout worker fetches the snapshot through the Ray object store.
No collective library is shared between trainer and rollout, so the two sides
can run on different accelerator types, different images or different nodes.
The cost is one host copy and one object-store transfer per sync, which makes
this backend a portable baseline rather than the fastest path.

Only the latest snapshot is kept: publishing version ``v`` drops older ones.
"""

import asyncio
from collections.abc import AsyncGenerator, Generator
from typing import Any

import ray
import torch

from .base import CheckpointEngine, CheckpointEngineRegistry


@ray.remote(num_cpus=0)
class _HostSnapshotStore:
    def __init__(self):
        self._version = None
        self._snapshot = None
        self._published = asyncio.Condition()

    async def publish(self, version, snapshot: list[tuple[str, torch.Tensor]]) -> None:
        async with self._published:
            self._version = version
            self._snapshot = snapshot
            self._published.notify_all()

    async def get(self, version) -> list[tuple[str, torch.Tensor]]:
        async with self._published:
            await self._published.wait_for(lambda: self._snapshot is not None and self._version == version)
            return self._snapshot


@CheckpointEngineRegistry.register("ray_host")
class RayHostCheckpointEngine(CheckpointEngine):
    """Publish trainer weights to host memory and let rollout fetch them through Ray."""

    support_publish_weights = True

    def __init__(self, bucket_size: int, is_master: bool = False, **kwargs) -> None:
        del bucket_size, kwargs
        self.is_master = is_master
        self.store = None
        self.is_trainer = False

    def prepare(self) -> dict[str, Any]:
        return {"store": _HostSnapshotStore.remote() if self.is_master else None}

    @classmethod
    def build_topology(cls, actor_wg_world_size: int, rollout_world_size: int, metadata: list[dict[str, Any]]):
        store = metadata[0]["store"]
        if store is None:
            raise RuntimeError("Trainer rank 0 must own the host snapshot store")
        actor_kwargs = {"store": [store] * actor_wg_world_size, "is_trainer": [True] * actor_wg_world_size}
        rollout_kwargs = {"store": [store] * rollout_world_size, "is_trainer": [False] * rollout_world_size}
        return actor_kwargs, rollout_kwargs

    def init_process_group(self, store, is_trainer: bool) -> None:
        self.store = store
        self.is_trainer = is_trainer

    def finalize(self) -> None:
        self.store = None
        self.is_trainer = False

    @torch.no_grad()
    async def send_weights(self, weights: Generator[tuple[str, torch.Tensor], None, None], global_steps=None) -> None:
        if not self.is_trainer:
            raise RuntimeError("Only trainer workers publish weights")
        # Every rank drains the generator: producing a full parameter can involve collectives.
        snapshot = []
        for name, weight in weights:
            if self.is_master:
                snapshot.append((name, weight.detach().to("cpu", copy=True)))
        if self.is_master:
            await self.store.publish.remote(global_steps, snapshot)

    @torch.no_grad()
    async def receive_weights(self, global_steps=None) -> AsyncGenerator[tuple[str, torch.Tensor], None]:
        if self.is_trainer:
            raise RuntimeError("Trainer workers do not receive weights")
        for name, weight in await self.store.get.remote(global_steps):
            yield name, weight

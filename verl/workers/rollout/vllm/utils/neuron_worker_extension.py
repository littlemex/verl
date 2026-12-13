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
"""vLLM worker extension for vLLM Neuron.

verl's default extension loads each received bucket with ``model.load_weights``.
vLLM Neuron models load a Hugging Face checkpoint once, into a model built on
the meta device, and their ``load_weights`` takes a checkpoint directory rather
than an iterator of tensors. This extension therefore collects every bucket on
the host, writes the full state as a Hugging Face checkpoint, loads it into a
host-side model of the same class and copies each tensor into the live model's
storage, which keeps the compiled Neuron graphs valid.

Select it with
``+actor_rollout_ref.rollout.engine_kwargs.vllm.worker_extension_cls=verl.workers.rollout.vllm.utils.neuron_worker_extension.NeuronWorkerExtension``.
"""

import logging
import os
import shutil
import tempfile
import time
from typing import Optional

import torch

from verl.workers.rollout.vllm.utils.bucketed_weight_transfer import BucketedWeightReceiver
from verl.workers.rollout.vllm.utils.vllm_utils import vLLMColocateWorkerExtension

logger = logging.getLogger(__name__)

_CONFIG_FILES = ("config.json", "generation_config.json")


class NeuronWorkerExtension:
    """Worker extension implementing verl's weight-update calls on vLLM Neuron."""

    _get_zmq_handle = vLLMColocateWorkerExtension._get_zmq_handle

    def monkey_patch_model(self, vocab_size: int, banned_token_ids: Optional[list[int]] = None):
        # The Neuron model computes logits inside its compiled graph; there is no
        # Python compute_logits to patch.
        return None

    def reset_encoder_cache(self) -> None:
        # vLLM pauses with clear_cache=True before a weight update, which resets the
        # encoder cache on every worker. vLLM Neuron's worker does not define it and
        # serves text-only models here, so there is nothing to reset.
        return None

    def update_weights_from_ipc(self, peft_config: dict = None, base_sync_done=False, use_shm: bool = False):
        if peft_config and base_sync_done:
            raise NotImplementedError("LoRA weight sync is not supported on vLLM Neuron")
        state: dict[str, torch.Tensor] = {}

        def on_bucket_received(weights, is_last):
            for name, tensor in weights:
                state[name] = tensor.to("cpu", copy=True)

        t0 = time.perf_counter()
        BucketedWeightReceiver(
            zmq_handle=self._get_zmq_handle(), device=torch.device("cpu"), use_shm=use_shm
        ).receive_weights(on_bucket_received=on_bucket_received)
        t1 = time.perf_counter()
        copied = self._load_state_into_live_model(state)
        logger.warning(
            "Neuron weight update: %d tensors received in %.2f s, %d copied in %.2f s",
            len(state),
            t1 - t0,
            copied,
            time.perf_counter() - t1,
        )

    def _load_state_into_live_model(self, state: dict[str, torch.Tensor]) -> int:
        from safetensors.torch import save_file
        from vllm.config import set_current_vllm_config

        runner = self.model_runner
        vllm_config = runner.vllm_config
        live = getattr(runner.model, "_orig_mod", runner.model)
        model_dir = vllm_config.model_config.model
        with tempfile.TemporaryDirectory(prefix="verl-neuron-weights-") as ckpt:
            save_file({k: v.contiguous() for k, v in state.items()}, os.path.join(ckpt, "model.safetensors"))
            for f in _CONFIG_FILES:
                src = os.path.join(model_dir, f)
                if os.path.exists(src):
                    shutil.copy(src, ckpt)
            with set_current_vllm_config(vllm_config), torch.device("meta"):
                fresh = type(live).from_configs(vllm_config.model_config.hf_config, runner.neuron_config)
            with set_current_vllm_config(vllm_config):
                fresh.load_weights(ckpt, torch.device("cpu"), vllm_config.load_config.download_dir)
        live_state = live.state_dict()
        copied = 0
        with torch.no_grad():
            for name, tensor in fresh.state_dict().items():
                target = live_state.get(name)
                if target is not None and tensor.device.type != "meta":
                    target.copy_(tensor.to(target.dtype))
                    copied += 1
        return copied

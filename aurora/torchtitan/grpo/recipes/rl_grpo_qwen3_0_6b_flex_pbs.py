"""2-node full-parameter GRPO on Qwen3-0.6B alphabet sort, torch 2.15.

Layout on two 12-GPU nodes:

    node 0: trainer, TP=2 x FSDP=6 (12 GPUs)
    node 1: 12 vLLM generators, 1 GPU each

Wraps the upstream ``rl_grpo_qwen3_0_6b_flex`` recipe with the XPU settings
needed on Aurora/Sunspot and the upstream PBSLauncher. No torchtitan fork is
used.
"""

import os

from torchtitan.rl.actors.monarch.launcher.base import (
    MonarchControllerWithLauncher,
)
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.rl.actors.monarch.launcher.pbs import PBSLauncher
from torchtitan_recipes.rl.alphabet_sort import (
    _qwen3_rl_model_configs,
    rl_grpo_qwen3_0_6b_flex,
)

WF_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TT_DIR = os.path.dirname(WF_DIR)
GPUS_PER_NODE = int(os.environ.get("GPUS_PER_NODE", "12"))
TP = int(os.environ.get("TP", "2"))
GEN_TP = int(os.environ.get("GEN_TP", "1"))
MODEL_FLAVOR = os.environ.get("MODEL_FLAVOR", "0.6B")


def _assets_path() -> str:
    if os.environ.get("HF_ASSETS_PATH"):
        return os.environ["HF_ASSETS_PATH"]
    data = os.environ.get("DATA_MODEL_PATH", os.path.join(TT_DIR, "assets"))
    return os.path.join(data, "Qwen", f"Qwen3-{MODEL_FLAVOR}")


def rl_grpo_qwen3_0_6b_flex_pbs() -> MonarchControllerWithLauncher.Config:
    config = rl_grpo_qwen3_0_6b_flex()
    config.hf_assets_path = _assets_path()
    config.dump_folder = os.environ.get(
        "TORCHTITAN_RL_DUMP_FOLDER",
        os.path.join(TT_DIR, "outputs", "grpo_2n"),
    )
    config.async_loop.num_training_steps = int(os.environ.get("NUM_STEPS", "10"))
    # The pinned base recipe already uses ValidationConfig(steps=20,
    # temperature=1.0, num_samples_per_prompt=1, validate_at_step_0=True);
    # the reference wrapper only adds the final-policy pass.
    config.async_loop.validation.steps = int(os.environ.get("VAL_SAMPLES", "20"))
    config.async_loop.validation.validate_after_training = True

    # XPU has no CUDA graphs; vLLM rejects them at startup otherwise.
    config.generator.engine.cuda_graph.mode = "NONE"
    # Sampling and optimizer are inherited unchanged from the pinned base
    # recipe, exactly as in the reference: SamplingConfig(temperature=0.8,
    # top_p=1.0, max_tokens=100) and AdamW(lr=2e-6) with linear warmup
    # (warmup_steps=2).
    # Monarch has no RDMA backend on this XPU stack: send microbatches in RPC
    # messages and move weights through TorchStore, not RDMA.
    config.async_loop.batcher.rdma_min_tensor_bytes = None
    config.model_state_dict_transport = None
    # Avoid a step-10 checkpoint. The checkpointer must stay enabled: its
    # initial_load_in_hf path is what loads the pretrained weights.
    config.trainer.checkpointer.interval = int(
        os.environ.get("CHECKPOINT_INTERVAL", "1000")
    )

    # Fill node 0 with the trainer and node 1 with generators.
    config.trainer.parallelism.tensor_parallel_degree = TP
    config.trainer.parallelism.data_parallel_shard_degree = GPUS_PER_NODE // TP
    config.generator.parallelism.tensor_parallel_degree = GEN_TP
    config.num_generators = GPUS_PER_NODE // GEN_TP

    # Keep the 0.6B recipe as the default; rebuild the model configs for a
    # different Qwen3 flavor (e.g. MODEL_FLAVOR=4B) and refresh the loss's
    # vocabulary size, which the base recipe computes from the 0.6B model.
    if MODEL_FLAVOR != "0.6B":
        trainer_model, generator_model = _qwen3_rl_model_configs(
            MODEL_FLAVOR,
            seq_len=2048,
            attn_backend="flex",
            trainer_parallelism=config.trainer.parallelism,
            generator_parallelism=config.generator.parallelism,
        )
        config.trainer.model = trainer_model
        config.generator.model = generator_model
        config.trainer.loss.loss_fn.global_vocab_size = decoder_vocab_size(
            trainer_model
        )

    return MonarchControllerWithLauncher.Config.from_controller_config(
        config,
        launcher=PBSLauncher.Config(
            gpus_per_node=GPUS_PER_NODE,
            job_name=os.environ.get("JOB_NAME", "grpo-qwen3-0-6b-2n"),
            # One wrapper for both modes: give Monarch a bare-hostname
            # PBS_NODEFILE before _pbs_batch reads it, and warm torch so
            # Monarch's 10s setup-actor timeout does not fire cold.
            python_exe=os.environ.get(
                "TORCHTITAN_RL_PYTHON_EXE",
                os.path.join(TT_DIR, "scripts", "python_job_wrapper.sh"),
            ),
            mpiexec_args=["--cpu-bind=none"],
            env={
                "PYTORCH_ALLOC_CONF": "expandable_segments:False",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False",
                # Monarch's control plane talks to bare cluster IPs; the site
                # proxy cannot route those.
                "no_proxy": "*",
                "NO_PROXY": "*",
                "HF_HUB_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
                "PYTHONPATH": os.pathsep.join(
                    [os.path.join(WF_DIR, "recipes"), TT_DIR]
                    + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])
                ),
            },
        ),
    )
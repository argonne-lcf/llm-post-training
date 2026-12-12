"""Prepare Monarch state for an interactive PBS allocation.

Run inside ``qsub -I``. Writes the BatchJob state and launch environment that
``monarch._src.job._pbs_batch`` needs so ``torchtitan.rl.train`` can attach to
the allocation's workers through ``PBSLauncher.acquire_hosts``.
"""

import argparse
import os
import shlex

from monarch._src.job.job import BatchJob
from monarch.job import PBSJob
from torchtitan.config import ConfigLoader

WF_DIR = os.path.dirname(os.path.abspath(__file__))
TT_DIR = os.path.dirname(WF_DIR)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--state-dir", required=True)
    args = parser.parse_args()

    controller_args = ["--module", args.module, "--config", args.config]
    config = ConfigLoader().load(controller_args)
    config.resolve_overrides()
    launcher = config.launcher.build()
    plan = launcher.plan(config, controller_args)

    os.makedirs(args.state_dir, exist_ok=True)
    state_path = os.path.join(args.state_dir, "job_state.pkl")
    BatchJob(
        PBSJob(
            meshes=dict(plan.layout.mesh_nodes),
            python_exe=os.environ.get(
                "TORCHTITAN_RL_PYTHON_EXE",
                os.path.join(TT_DIR, "scripts", "python_job_wrapper.sh"),
            ),
        )
    ).dump(state_path)

    env_path = os.path.join(args.state_dir, "launch_env.sh")
    with open(env_path, "w") as env_file:
        for key, value in plan.env.items():
            env_file.write(f"export {key}={shlex.quote(value)}\n")
        env_file.write(
            f"export TORCHTITAN_RL_PBS_JOB_STATE={shlex.quote(state_path)}\n"
        )
    print(env_path)


if __name__ == "__main__":
    main()
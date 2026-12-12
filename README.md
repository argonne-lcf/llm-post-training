# Post-training LLMs on ALCF systems

Reproducible reinforcement-learning (GRPO) examples for ALCF supercomputers.
Each leaf directory is self-contained: build an environment, submit a job, read
the result, with the exact commands in its README.

## What is here

One leaf directory per combination of system, framework and task. Each carries
its own README, which is the authority for that example: what it trains, the
hyperparameters, its current status and the results measured on real hardware.
Browse the top-level system directories to see which combinations exist.

Where a system has a test and development twin running the same stack, both
share one directory — the scripts detect the host and adjust the filesystem,
queue, and how the software stack is loaded.

## Layout

```
<system>/<framework>/
├── scripts/                   shared environment and launch helpers
└── <workflow>/                one directory per training recipe (grpo, sft, ...):
    ├── README.md              the recipe, end to end
    ├── run_<workflow>.sh      the launcher that runs on the compute nodes
    ├── submit_<workflow>.sh   qsub wrapper
    ├── train_<workflow>.py    the training script
    └── ...                    rewards, data, generation helpers
```

Not every example has every entry; this is the naming convention, not a
required set. A file's directory says when it executes: `scripts/` is sourced
by the launcher; `<workflow>/` holds the training recipe and its launchers. A
framework with several training recipes puts each in its own `<workflow>/`
directory; the environment they share stays in `scripts/`.

## Configuration

Nothing site- or user-specific is hardcoded. Every script reads its
configuration from the environment, with defaults derived from `$HOME`,
`$USER`, or the host name — so an example runs unmodified for a different user
on a different allocation. Each leaf README documents the variables that
example actually reads, and what they default to there.

## Getting started

Pick a leaf directory and follow its README. They all have the same shape:

```bash
git clone <this repo>
cd <system>/<framework>
bash scripts/create_env.sh          # once
source scripts/setup_env.sh
bash scripts/download_assets.sh
bash grpo/submit_grpo.sh
```

The exact commands, the variables worth setting, and what a healthy run looks
like are in that directory's README. Start there rather than here.

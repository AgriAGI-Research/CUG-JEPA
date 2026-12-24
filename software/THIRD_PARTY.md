# Third-party software and external assets

## Sources and included notices

| Source | Use in this package | Included notice |
| --- | --- | --- |
| [AdaJEPA](https://github.com/agentic-learning-ai-lab/adajepa/tree/a29975964f966f2836a2c7e26f464367c795c333) | Planning, adaptation, simulation, data processing and model code. The local checkout recorded this revision as HEAD. The evaluation snapshot includes changes to the planner, evaluation and environment code, including corruption scheduling, drift detection and serial execution. | [MIT, © 2025 gaoyuezhou](licenses/AdaJEPA-LICENSE.txt) |
| [CoTTA](https://github.com/qinenergy/cotta/tree/c212a204b32be4005092e4323105a24a29ad2952) | Reference implementation used for the CoTTA-style world-model baseline. The archived commit metadata records this revision. | [MIT, © 2021 Qin Wang, including the TENT notice for Dequan Wang and Evan Shelhamer](licenses/CoTTA-LICENSE.txt) |

AdaJEPA credits [temporal-straightening](https://github.com/agentic-learning-ai-lab/temporal-straightening) and [DINO-WM](https://github.com/gaoyuezhou/dino_wm). The Q8 comparison uses an EMA teacher for planning, 32 photometric views, a regression consistency loss and stochastic restoration. It omits the original classifier confidence gate and geometry-changing transformations. Report this baseline as **CoTTA-style WM**.

## Nested source notices to review before publication

The following references come from source headers. Preserve the headers. Verify the corresponding upstream revisions, redistribution terms and any additional notices before publishing the affected files. This inventory remains open pending that review.

| File within the evaluation source | Provenance indicated in the file |
| --- | --- |
| `models/proprio.py` | AdaJEPA credits [I-JEPA](https://github.com/facebookresearch/ijepa/blob/main/src/models/vision_transformer.py). This export removes both unused positional embedding functions. The remaining checkpoint adapter retains the original attribution. Check the scope of [I-JEPA's CC BY-NC 4.0 terms](licenses/I-JEPA-LICENSE.txt) before distribution. |
| `models/vit.py` | Adaptation of [vit-pytorch](https://github.com/lucidrains/vit-pytorch/blob/main/vit_pytorch/vit.py). [MIT notice](licenses/vit-pytorch-LICENSE.txt). |
| `models/vqvae.py` | Port of [Sonnet](https://github.com/google-deepmind/sonnet/tree/v2). The module credits the Sonnet Authors, 2018. [Apache 2.0 text](licenses/Sonnet-LICENSE.txt). The package omits a parent path modification. |
| `env/pusht/pusht_env.py` | Credits [Implicit Behavior Cloning](https://github.com/google-research/ibc) for the environment. [Apache 2.0 text](licenses/IBC-LICENSE.txt). Check intermediate Push-T ports and PyMunk rendering helper attribution. |
| `datasets/traj_dset.py` | The exported version uses Python's standard `itertools.accumulate` in place of the old compatibility helper. |

The four additional reference license files were retrieved from the I-JEPA and vit-pytorch main branches, Sonnet v2 and IBC master. The snapshots do not record the original import commits for these components.

## Dependencies and data

The Python dependencies are installed separately. [DINOv2](https://github.com/facebookresearch/dinov2) code and weights are resolved through Torch Hub. AdaJEPA model files and PushObj target segments are supplied by the user. This package excludes those external assets. Consult their respective providers for usage and redistribution terms. See [ENVIRONMENT.md](ENVIRONMENT.md) for the expected layout and observed versions.

These notices cover the listed third-party materials. The project authors still need to specify the license for their own contributions.

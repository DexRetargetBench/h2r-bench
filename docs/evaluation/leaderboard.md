# Leaderboard submissions

The [project page](https://dexretargetbench.github.io/#leaderboard) lists results on the physics of the bench:
suite v0.2, `sim`, MuJoCo, evaluation seeds 0-9. An entry is listed as **self-evaluated** when its authors ran it
with the released code, and becomes **bench-evaluated** once the maintainers have re-run the submitted controller
and the authors have accepted that result.

## What to submit

1. **Results.** A frozen [result release](README.md#result-releases) with `sim` for all 50 cases, and the batches
   its reports come from. Run the bench from a public tag or commit with a clean working tree.
2. **A controller image** (Docker), whose command
   `controller --socket <path> --case <case_id> --method <name>` connects to the bench and controls one case. It
   runs without network as an arbitrary non-root user and may write only to `/tmp`. Source code is not required.
3. **Artifacts** (recommended): each case's checkpoint and the method's own references, mounted read-only at
   `/artifacts`. Kept outside the image, their hashes are checked against the build records. Small artifacts may
   instead be copied into the image.
4. **Build records** from [`time-stage`](README.md#build-time-time-stage) and the hardware they ran on: the
   processing time comes from them. The bench does not re-run training, so the page marks it as reported by the
   authors, also for bench-evaluated entries, with the recorded GPUs and how many cases match the checkpoint.
5. **Method information**: name, paper and code links, a short description of the method type, training seed.

Publishing the code that adapts your method to the bench is encouraged though not required: it lets others
reproduce the training and retrain on later suite versions. Link it at the commit that produced the results.

## Official entries and reproductions

An entry submitted by the authors of a method, or confirmed by them in the submission issue, is the official entry
of that method. Anyone else may submit a **reproduction**: it follows the same steps, its code must be public, and
the page shows it as "reproduced by" the submitter. Before a reproduction is listed, the maintainers notify the
method's authors in the submission issue. The maintainers may add reproductions of their own, and withdraw them
once the method has an official entry.

[examples/submission/](../../examples/submission/) holds an example image for the
[hold-pose client](../../examples/clients/hold_pose.py) and `evaluate_image.sh`, the script the maintainers use to
re-run a submission. Before submitting, run it with your image on the Quickstart task:

```bash
examples/submission/evaluate_image.sh --image my-controller --method my-method --batch "$BATCH" \
  --task "$TASK" --case pour --artifacts /path/to/artifacts --gpus all
```

## Process

1. Open a "Leaderboard submission" issue on [GitHub](https://github.com/DexRetargetBench/h2r-bench/issues/new/choose)
   with links to the results, image and artifacts. Images and artifacts may be shared with the maintainers privately.
2. After the release checks pass, the entry is listed as self-evaluated.
3. The maintainers re-run the image on all cases and post the result in the issue. Once the authors accept it, it
   replaces the self-evaluated result. If they do not, the cause is found and the image re-run; without an
   accepted re-run within four weeks, the entry is removed.

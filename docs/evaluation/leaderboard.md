# Leaderboard submissions

The [project page](https://dexretargetbench.github.io/#leaderboard) lists results on the physics of the bench:
[set 1](../suites/set1.md) version `v0.4` and [set 3](../suites/set3.md) version `set3-v0.1`, `sim`, MuJoCo,
evaluation seeds 0-9. Set 3's train and test cases are listed in separate tables; a method that trained on its test
cases, or on data containing them, is listed only under train. Neither open code nor a publication is required. Each entry
shows how far the maintainers have verified it:

| Tier | Requires | Verifies |
| --- | --- | --- |
| **Self-evaluated** | A submission package that passes `check-submission` | The results follow from the submitted rollouts; the suite, condition, seeds and cases are complete; the bench commit was public and clean |
| **Bench-evaluated** | A controller image, re-run by the maintainers on seeds 0-9 and on unpublished seeds; the authors accept the re-run | The results come from a closed-loop controller that sees only the bench's observations and does not depend on knowing the seeds |
| **Training-reproduced** | The build code; the maintainers rebuild some or all cases on their hardware and evaluate them as above; the authors accept the comparison | The method reproduces, not only this set of checkpoints; the offline time is measured by the maintainers |

Each tier includes the ones before it. Below Training-reproduced, the offline time is reported by the authors
from their [`time-stage`](README.md#build-time-time-stage) records, with the recorded GPUs and the number of cases
whose checkpoint hash matches. Set 1 optionally reports online control time on the authors' machine for
Self-evaluated entries and on the maintainers' machine for re-runs.

## Submitting

Run the bench from a commit of the public repository with a clean working tree; each rollout records the commit.
Evaluate [the whole suite](README.md#a-whole-suite) in `sim` with your build records. On set 1, use
`evaluate-suite --timing` to include online control time. Missing timing gives a warning and leaves the column blank.

Each robot of a suite version has its own table. For a version with several robots, evaluate on the whole official
suite, not on one built for a single robot, and give `--robot <name>` to `evaluate-suite` and `create-release`.

```bash
h2r-bench create-release --name my-method-v0.4 --suite "$SUITE" --method my-method --modes sim
h2r-bench add-to-release runs/results/my-method-v0.4 --report "$BATCH/reports/<report_id>"
h2r-bench freeze-release runs/results/my-method-v0.4
h2r-bench pack-submission runs/results/my-method-v0.4 --output my-method-v0.4.tar.gz
h2r-bench check-submission my-method-v0.4.tar.gz --suite "$SUITE" --output /tmp/my-method-check
```

The package holds the release, reports, evaluation sets, rollouts, timing runs and build records.
It leaves out what scoring does not read (observation logs, rendered videos), and keeps only the timing, GPU names
and artifact hash of each build record. Run records and reports keep the paths and host names of the machine they
were made on. `check-submission` is the check the maintainers run: it rebuilds the metric specs from the suite,
re-scores every episode and compares it with your reports. The leaderboard lists the maintainers' re-scored values. A
suite built on another machine differs in last digits, and for a few meshes in the surface points sampled for
scoring; such differences are reported as a warning, not a failure.

1. Upload the package as a pull request to the Hugging Face dataset
   [unilabsim/DexRetargetBench-submissions](https://huggingface.co/datasets/unilabsim/DexRetargetBench-submissions);
   no write access is needed:

   ```bash
   hf upload unilabsim/DexRetargetBench-submissions my-method-v0.4.tar.gz \
     submissions/my-method/my-method-v0.4.tar.gz --repo-type dataset --create-pr
   ```

   Submitted data is published under CC-BY-4.0. For unpublished work, share the package with the maintainers
   privately instead; the entry is listed as "data not public" until you publish it.
2. Open a "Leaderboard submission" issue on [GitHub](https://github.com/DexRetargetBench/h2r-bench/issues/new/choose)
   with the method information, the tier you apply for, deviations of your own recipe across cases (or "none"), and
   the link to the pull request. The evaluation protocol cannot deviate; such results belong to another comparison.
3. For Bench-evaluated, also provide a controller image and its [deployment artifacts](#deployment-artifacts); for
   Training-reproduced, also the build code. All may be shared privately.

An entry with fewer cases is listed with its case count, without a rank.

### Several entries from one training

Entries that trade offline time for accuracy may share one training per case, each with a record
[cut at a milestone](README.md#milestones). State in the submission that they share it, and the stopping rule of each
entry. One rule applies to every case of an entry, and it may use only what the method itself had measured by the time
it stops, never bench results.

## Deployment artifacts

The files the controller loads (checkpoints, plans, references, normalization data) form a second archive, next to
the package under the same method and file name:

```text
submissions/my-method/my-method-v0.4.tar.gz   # results
artifacts/my-method/my-method-v0.4.tar.gz     # deployment artifacts
```

The archive's root is the controller's read-only `/artifacts`. Choose the layout inside, for example one
`<case_id>/` directory per case and a shared checkpoint once, and include only files you may share. They are
optional for Self-evaluated, also after the entry is listed, and required for Bench-evaluated and
Training-reproduced. Adding them changes neither the tier nor the scores. Pack the directory, check the archive
against the package, then upload it as a pull request like the package:

```bash
tar czf my-method-artifacts.tar.gz -C /path/to/artifacts .
h2r-bench check-artifacts my-method-artifacts.tar.gz --submission my-method-v0.4.tar.gz --output /tmp/my-method-artifacts
hf upload unilabsim/DexRetargetBench-submissions my-method-artifacts.tar.gz \
  artifacts/my-method/my-method-v0.4.tar.gz --repo-type dataset --create-pr
```

`check-artifacts` matches the files by sha256 against the controller bindings and build records of each case and
reports verified, missing, mismatched and unverifiable files; a case is supported only when its files are verified.
In the submission issue, or in a comment on it for a later upload, give the pull request, the archive's sha256, the
cases it covers and how case ids map to files.

## Controller image

The image provides `controller --socket <path> --case <case_id> --method <name>`, which connects to the bench and
controls one case. It runs without network as an arbitrary non-root user and may write only to `/tmp`. The unpacked
[artifact archive](#deployment-artifacts) is mounted read-only at `/artifacts`.
[examples/submission/](../../examples/submission/) holds an example image for the
[hold-pose client](../../examples/clients/hold_pose.py) and `evaluate_image.sh`, the script the maintainers use for
the re-run. Test your image with it on the Quickstart task first:

```bash
BATCH=$(h2r-bench create-evaluation-batch --label my-method-image)
examples/submission/evaluate_image.sh --image my-controller --method my-method --batch "$BATCH" \
  --task "$TASK" --case pour --timing --artifacts /path/to/artifacts --gpus all
```

The maintainers re-run all cases with this script (`--suite`, `--jobs` for several cases at a time) on seeds 0-9,
whose results are listed, and in another batch on ten seeds drawn anew for each re-run (`--random-seeds 10`) and
published with the result. The re-run is accepted when seeds 0-9 agree closely with the submission and the
other seeds show no marked drop. Agreement need not be exact: the physics is deterministic, but a controller's GPU
inference may not be, and small differences grow through contact. Without an accepted re-run within four weeks, the entry stays Self-evaluated.

## Build code

For Training-reproduced, the build code runs each case's preparation and training as one command, without network
once the data and weights are in place, from a fixed commit with locked dependencies and the submitted training
seed. The maintainers time each command with `time-stage`, put the new checkpoints into the same controller image
and evaluate them as for Bench-evaluated. They post the comparison with the submitted results, overall and per
dataset, in the issue; the tier is granted when the authors accept it.

## Rollout media

The project page shows each entry's rollout of every task of set 1, as a video beside the other entries' and in
3D: the evaluation seed whose AUC10-All is the median of the entry's seeds 0-9 (with ten seeds, the upper of the
two middle ones). The media are display only. For a Self-evaluated entry, generate them from the frozen release
and add the method's directory of the output to your submission as a pull request to the Hugging Face dataset
[unilabsim/DexRetargetBench-media](https://huggingface.co/datasets/unilabsim/DexRetargetBench-media), under
`<suite version>/<method>/`. It needs the `media` and `video` extras and `ffmpeg`:

```bash
h2r-bench export-task-media --suite "$SUITE" --output runs/media/tasks
h2r-bench export-leaderboard-media --release runs/results/my-method-v0.4 --suite "$SUITE" \
  --tasks runs/media/tasks --output runs/media/my-method-v0.4
hf upload unilabsim/DexRetargetBench-media runs/media/my-method-v0.4/my-method v0.4/my-method \
  --repo-type dataset --create-pr
```

The maintainers check them against the submission and render them again if they do not match. For a
Bench-evaluated entry, the maintainers make them from their re-run.

## Contributors

Each entry names its **contributor**: who integrated the method with the bench, trained it and submitted the
result. An entry from the method's authors, or confirmed by them in the submission issue, is the method's official
entry. Anyone else may submit a reproduction, shown under their name; the maintainers' own entries are shown as
**Bench Team**. Publishing the code is encouraged but not required. Before a reproduction is listed, the maintainers
notify the method's authors in the submission issue. Entries of one method by different contributors stay side by
side, each under its own `--method` identity and ranked on its own. The contributor says who made the entry, the
tier how far it was verified; any tier applies to any contributor.

## Maintainers

Each entry has its own leaderboard release, filled from the report `check-submission` wrote, which is scored with
this bench's code; the page repository merges the entries of a suite version into one table. A new entry does not
need the releases of the others:

```bash
h2r-bench check-submission hf://datasets/unilabsim/DexRetargetBench-submissions@refs%2Fpr%2F<n>/submissions/... \
  --suite "$SUITE" --output runs/submissions/<method>     # hf:// needs the data extra
h2r-bench create-release --name leaderboard-v0.4-<method>-r1 --suite "$SUITE" --method <method> --modes sim \
  --training-seeds <seed>
h2r-bench add-to-release runs/results/leaderboard-v0.4-<method>-r1 --report runs/submissions/<method>/check/report
h2r-bench freeze-release runs/results/leaderboard-v0.4-<method>-r1
h2r-bench export-leaderboard runs/results/leaderboard-v0.4-<method>-r1 --output leaderboard-v0.4-<method>-r1.json
```

Changing a listed entry freezes the method's next release (`-r2`), which replaces it on the page.

`check-submission --replay` also re-runs every MuJoCo rollout on CPU from the controller commands it recorded
(`controls.npz`) and requires the same states bit for bit, about two minutes per case; a task that compiles to
another model than the submitter's (a suite built on another machine) is only reported. Keep the unpacked submission:
the release reads its cells from there. The page repository merges the export with
its display information (`tools/sync_leaderboard.py --keep-existing`). A tier upgrade is the method's next release
with the re-run's cells.

Deployment artifacts are checked against the package they belong to, both at the dataset revision that was
accepted, and the coverage is recorded on the pull request:

```bash
h2r-bench check-artifacts hf://datasets/unilabsim/DexRetargetBench-submissions@<revision>/artifacts/... \
  --submission hf://datasets/unilabsim/DexRetargetBench-submissions@<revision>/submissions/... \
  --output runs/submissions/<method>-artifacts
```

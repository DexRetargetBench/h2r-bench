# External method integration constraints

Applies to method entry points, process interaction, boundary conversion and changes to external repositories. Keeping a baseline's native behaviour, simulation migration and clock requirements are in [baseline-adaptation.md](baseline-adaptation.md). Where an implementation belongs is in [architecture.md](architecture.md); machine-specific locations, if recorded, are in `local/`.

## Repositories and scope of changes

- Prefer the method's integration fork, keeping the native entry points and a separate environment. The original upstream clone is for comparison when needed; do not switch the working repository silently.
- Changing an external method needs the user's explicit authorization to change that repository; an integration request is not authorization to change upstream at will. An existing authorization stays valid within the session and is not asked for again.
- Do not change external repositories automatically. After entering an authorized target repository, read its applicable rules and relevant files; do not import all of its rules into the bench.
- An integration covers only the scope the current task needs. Distinguish the official recipe, task adaptation and algorithm variants, record the entry point and configuration actually used, and do not hide a reimplementation in a wrapper.

## Build and deployment

- The build entry point may run preprocessing, IK, offline optimization, per-demonstration training or load an existing checkpoint. This method logic stays in the fork; the bench only starts it and collects the necessary state and artifact references.
- Artifacts include the reference, control sequence, checkpoint, normalization and startup information actual deployment needs. Methods are not all forced to export ONNX, nor to output only trajectories.
- A complete controller includes the method-specific observations, internal state, reference phase, action decoding, filtering and high-rate feedback. Exporting the actor alone does not make the deployment semantics equivalent.
- Receding-horizon MPC entry points such as SPIDER are handled as feedback methods. If offline control replay is used, state it as that deployment mode; it cannot be labelled online replanning.

## Interaction boundary

- Pass physical state with names, units, coordinates and time semantics, not native simulator objects. Expose only the observations the task allows. When a required field is missing, reject explicitly; do not fill it in silently with zeros or the reference object state.
- The bench is responsible for the necessary representation conversions. The method's feature construction, reference assembly, normalization, policy state and action processing are provided by the external entry point.
- In the start binding, the client reports the method identity and the checkpoint path, sha256 and the training progress actually completed; the evaluation manifest declares the same method identity. Training progress is the number actually completed and is not inferred from a file name (for example `model_N` contains `N+1` updates).
- State whether a control command is a position target, a torque or a wrench, and when it is updated; the execution channel obeys the common capability. When the semantics cannot be kept, record an adaptation or mark it unsupported; do not add implicit driving forces to make it look compatible.
- The `reset` of an external controller only resets its internal state. A method's internal model may search or restore, but cannot override the state, physical conditions, reset or termination of the evaluation world.
- Keep the update order of the low-rate policy and the high-rate control. High-rate feedback cannot be precomputed into a low-rate output that does not depend on the real state.

## How things run

- The bench and each baseline keep separate processes, interpreters and dependency recipes. Method-specific environment variables apply only to the corresponding process; machine-specific run environments are described in `local/`, which is not in the repository.
- Offline, work is handed over through files; online, a long-running method process communicates locally, with logs and protocol kept apart. Do not start a process or write files to exchange state at every control step.
- An evaluation runs only the documented bench and method entry points. Performance or field problems are fixed in the common code or an authorized fork and rerun; do not replace bench functions at runtime, wrap the sealed pipeline or rewrite rollouts.
- Methods are not required to be installed into the bench environment, and their training dependencies are not core dependencies of the bench. A small protocol client is extracted only when real reuse appears.
- Repository locations on a machine may be recorded in `local/` for navigation. The paths, devices and environment actually used at run time come from uncommitted local configuration or environment variables, and are not written into public defaults.

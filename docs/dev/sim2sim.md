# Experimental sim2sim backend

`mode=sim2sim` runs a task on MotrixSim through UniSim's CPU path. It is not part of the standard evaluation: batches
never declare it, and no standard result requires it. It is kept for explicit cross-engine experiments and for
improving the support later. The standard rules are in the [evaluation protocol](../evaluation/protocol.md).

```bash
UV_PROJECT_ENVIRONMENT=/path/to/sim2sim-env uv sync --locked --extra evaluation --extra motrix

UV_PROJECT_ENVIRONMENT=/path/to/sim2sim-env uv run --no-sync h2r-bench evaluate-server \
  task=/path/to/task spec=/path/to/metric-spec mode=sim2sim contact_sensing.enabled=false \
  'seeds=[11,23]' socket=/path/to/eval.sock output=/path/to/motrix-rollout
```

`mode=sim2sim` uses `backend=motrixsim`. The code is in `src/h2r_bench/evaluation/backends/` (`cpu.py`,
`unisim_cpu.py`, `backend_config.py`):

- MuJoCo compiles and verifies the sealed MJCF and runs the common initial collision check. The runtime MJCF expands
  its physical parameters and exports the compiled convex collision geometry; `compiled.json.native_physics` audits
  the requested against the effective native parameters and lists the known differences.
- Each physics tick evaluates the source actuator law (an affine servo with its force limits) from the actual state
  and applies it as a unit-gear motor. This explicit feedback differs from MuJoCo's `implicitfast` integration.
- The native solver choice is read from [motrix.yaml](../../conf/evaluation/backends/motrix.yaml); its hash is
  recorded in `run.json.backend_config_sha256`, and reports do not pair runs with different settings.

Known gaps: no pose joints (so no task with `vw_free_sharpa_wave`, which includes all of suite v0.1; such a task ends
with `unsupported_backend`), no contact observations (sensing must be disabled), no DR or seed disturbance, no
finger contact force trace (contact metrics stay unavailable), no tendons, equality constraints, ball joints or
nonzero joint anchors. Contact softening, friction mixing and limit responses can still differ from MuJoCo.

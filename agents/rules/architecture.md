# Architecture and responsibility constraints

Applies to the division of implementation responsibilities, common data, public interfaces and backend boundaries. The project entry point is [AGENTS.md](../../AGENTS.md); the design rationale is in [design.md](../../docs/dev/design.md). This file sets boundaries; it does not claim that a capability already runs.

The data flow, modules and external script responsibilities of the current implementation are maintained in one place, [architecture.md](../../docs/dev/architecture.md). Concrete fields and physical conditions are maintained in the corresponding protocol documents, and historical design analysis does not replace navigation of the current code.

## Where an implementation belongs

| Content | This repository | External method codebase |
| --- | --- | --- |
| Data and tasks | Reading the common demonstrations, normalizing units / coordinates, task clips, time, fixed targets and common assets | Method-specific references, robot IK, contact features, smoothing and retargeting |
| Build and training | The calling entry point, the necessary input mapping, run state and resource records | Optimization, PPO, MPC, networks, rewards, curricula and training environments |
| Deployment and control | Sending the allowed state, validating control commands, applying the common actuator model | Observation features, normalization, policy state, residual decoding, filtering and the method's control algorithm |
| Physical execution | Evaluation scene, reset, sensing, actuators, step, termination and rollout | Internal planning / training models; it does not own the evaluation world |
| Results | Common metrics, failure handling, statistics and aggregation | Provides the actual method artifacts; does not define its own scoring target |

Labelling the measurement quality of a dataset and explicitly configured common denoising belong to the bench's preprocessing: they are shared by all methods, keep the original observations and the processing provenance, and are fixed as a new reference identity. This does not include method-specific smoothing, contact correction or robot IK; a method's derived reference still cannot override the common target.

An adaptation layer may only call, and convert at the boundary: units, coordinates, joint order, time and the like. Do not write an algorithm in this repository because an existing method function is hard to separate out. When an algorithm change is needed, first determine the method-side scope, then handle it in the corresponding repository according to the authorization.

## Data and dependency boundaries

- Keep common inputs, a method's internal reference and the independent evaluation target apart. A method may change its own reference but cannot use it to override the task definition.
- Methods connect through explicit files and a control protocol, preferably with their own process and dependency environment. Installing the whole benchmark package into an old method environment is not required.
- Do not copy upstream source wholesale, do not create implicit runtime dependencies on private modules of neighbouring research repositories, and do not promote a method's training dependencies to mandatory core dependencies.
- The maintainers' own methods connect through the same external entry points and cannot become an implicit basis of the data standard, the metrics or the evaluation runtime.

## Evaluation world and backend

- The evaluation scene, state advance, reset and end conditions are owned by the bench. A method's internal simulation may search or restore states, but cannot modify the evaluation world.
- The common actuator model may live in the bench; method-specific feedback control stays in the external entry point. The boundary between hardware capability and control algorithm must be explicit; a uniform `action` field name must not hide differences in capability.
- Method identity, planning / training backend and evaluation backend are configured separately. Independent evaluation does not require deliberately using a different engine, and an engine does not become the common backend just because some method supports it natively.
- Initially, build only the one evaluation backend the current comparison actually needs. When infrastructure such as UniSim is reused, confine it to the concrete backend, so that tasks, protocol and metrics do not depend on its internal objects.
- Asset verification and conversion cover only the robots and objects actually used. Do not build in advance a converter for arbitrary URDF/MJCF/USD, a multi-backend framework or a registry of all methods.

The control interface and the evaluation semantics are in [integrations.md](integrations.md) and [evaluation.md](evaluation.md).

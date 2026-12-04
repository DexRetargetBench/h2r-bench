# DexRetargetBench agent guide

## Positioning

This repository is responsible only for the common tasks and the evaluation. The algorithms, training and method-specific control logic of every method, baseline or new, belong to their own codebases. The project's positioning and comparison principles are in [README.md](README.md).

```text
common demonstrations and tasks → build / training and controller of the external method → independent physical evaluation by the bench → common metrics
```

The current user request defines the goal, the scope and the authorization. Do not derive extra requirements from other repositories, past discussions, templates or existing infrastructure.

## Key invariants

- Within one comparison group, the task target, the complete robot capability, the initialization rule and the physical conditions of the evaluation are fixed.
- The task clip, speed, target trajectory and scoring clock belong to the benchmark; a method's output cannot redefine them.
- Method identity, planning / training backend and evaluation backend are separate; do not assume they use the same simulator.
- The main metrics come from a physical rollout produced by actual control; feedback control consumes the real evaluation observations.
- A method cannot override the evaluation protocol by submitting a scene, object states, assistive forces, a reset or early-stop logic.
- Every method, including the maintainers' own, follows the same rules; a support claim covers only the combinations actually verified.

## Document responsibilities and sources of authority

| Content | Location and use |
| --- | --- |
| Current task and authorization | The user request; a later stage described in a document does not automatically become the current task |
| Project positioning and actual usage | [README.md](README.md) |
| Current architecture, inputs / outputs and script responsibilities | [architecture.md](docs/dev/architecture.md), maintained as responsibilities and call chains change |
| Agent entry point and global invariants | This file |
| Stable architecture and execution constraints | `agents/rules/`, read according to the routing below |
| Machine-specific notes: repository locations, run environment, integration procedures | `local/` (not in the repository; may not exist); not a public run configuration or a support claim |
| Design rationale and stage plans | `agents/journals/` (not in the repository; may not exist); not history to load in full by default |

Directory and interface sketches do not mean something is implemented. Run state stays in the corresponding run records and is not written into stable rules. Chat replies are not archived automatically.

## Context routing

Before implementing, read the [architecture constraints](agents/rules/architecture.md) first, then the rules relevant to the task. For documentation and read-only investigation, load only the directly relevant content. A task that spans areas reads several rule files as needed; do not recursively load every link.

| Task | Read first |
| --- | --- |
| Division of responsibilities, data boundaries, backends or public interfaces | [architecture.md](agents/rules/architecture.md) |
| Locating the current data flow, modules or script responsibilities | [architecture.md](docs/dev/architecture.md); maintain the affected responsibilities and call relations |
| Tasks, ARCTIC data, robot / object assets, initialization, clocks, metrics or experiments | [evaluation.md](agents/rules/evaluation.md) |
| Suite versions: creating, modifying or releasing a version directory, or shared meshes | [evaluation.md](agents/rules/evaluation.md#suite-versions) and [suite versions](docs/suites/README.md) |
| Starting external methods, observation / action conversion, method-side changes | [integrations.md](agents/rules/integrations.md) |
| Method checkouts, run environment and mounts on this machine | `local/` if it exists; otherwise set up from the public docs |
| Integrating / maintaining a baseline or checking the complete deployment chain | [baseline-adaptation.md](agents/rules/baseline-adaptation.md) and [integrations.md](agents/rules/integrations.md) |
| Code, configuration, dependencies, tests, documentation maintenance or review | [development.md](agents/rules/development.md), plus the rules of the affected areas |
| Understanding the architecture and its rationale | The design summary [design.md](docs/dev/design.md) |

## How to work

- Make the smallest change the current goal needs. Verify locally first, then tidy up shared capabilities when real reuse calls for it.
- Once a Python implementation exists, use the `uv` environment and locked dependencies this repository declares; external methods keep their own environments.
- Choose the smallest sufficient check that directly confirms the change, and distinguish accurately between what is verified, what failed and what is unverified.
- The pinning and reproduction requirements of formal results apply only to the formal experiment concerned; they do not extend to everyday exploration or documentation changes.

## Ask first

Ask only when the user request in the session has not yet authorized the operation; do not confirm again what is already clearly authorized:

- Changing a published task definition, a main metric or the format of formal results.
- Creating a new suite version or choosing a version number.
- Modifying a published suite version directory (one with a `release.json`).
- Changing the boundary that this repository is responsible only for tasks and evaluation.
- Adding a mandatory heavyweight dependency or binding the public core to a single simulator.
- Modifying external methods, shared base libraries or upstream repositories.
- Introducing public architecture or governance mechanisms clearly beyond the scope of the current task.

## Writing

- Documents maintained in the repository, including the agent-facing instructions, are written in English. The only Chinese document is [README_zh.md](README_zh.md), the companion of the English README. Code identifiers, paths and commands stay as they are.
- Public documents hold only basic information and usage and stay short; details are left to the code, which readers can have an agent read. The full standard is in [development.md](agents/rules/development.md#review-and-documentation-updates).
- Stable rules go into the corresponding `rules/` file, and this file maintains the routing. Designs and staged plans are referenced by link, so that the same long content is not maintained in several places.
- Project documents do not store chat logs, temporary task lists or volatile TODOs. A design that is not yet implemented or verified must not be written as an existing capability.

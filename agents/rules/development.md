# Development, verification and documentation maintenance

Applies to implementation, configuration, dependencies, tests, review and documentation changes. Read the rules of the affected areas according to the routing in [AGENTS.md](../../AGENTS.md).

## Scope and implementation

- First read the code and documents directly relevant to the current task; do not load unrelated history, reports or all the rules of other repositories.
- Make the smallest change that meets the current goal, and keep it local and clear. An initial integration may explore locally; shared capabilities are tidied up only when real reuse appears.
- Do not build a registry, compatibility layer, configuration framework, public SDK or experiment governance mechanism in advance for potential needs, and do not refactor unrelated modules along the way.
- Configuration should keep task, method, planning / training backend and evaluation conditions apart. Local paths and devices are provided through local configuration or environment variables.
- Once a Python implementation exists, use the `uv` environment and locked dependencies this repository declares; documentation and repository initialization do not create extra environments. External methods follow their own environment requirements.
- Templates are a reference for structure only and do not automatically bring in Issue, branch, Formal Review or PR gates. GitHub operations follow the current request and existing authorization.
- All titles, controls, hints, parameter sources and configuration / rationale notes of Viser visualization panels are in English; no Chinese may appear. New display text is written in English; Chinese notes in historical artifacts are translated at the display layer only, without rewriting sealed files.

## Smallest sufficient verification

| Change | Corresponding check |
| --- | --- |
| Documentation and routing | Consistency of content, relative links, the local paths mentioned and the diff; do not start training or a simulator |
| Data / asset boundary | The affected fields, units, coordinates, joints / parts, and the mapping from source frames to task time |
| External control entry point | Compare the native control semantics under the same state and reference, and check the relevant internal state and control clock |
| Evaluation behaviour | A short physical rollout of the task concerned, initialization, actuators, termination and recording |
| Metrics and aggregation | The affected scoring definition, time coverage, failure handling and denominators |

- Choose a check that directly confirms the current change and stop once it has served its purpose. Local exploration is no reason to add a test matrix over all methods, robots or backends by default.
- Do not add tests mechanically for low-impact documentation or reversible adjustments. Verification of stable behaviour and key boundaries should target the actual risk and avoid merely restating the implementation.
- Report the checks actually run and their results, and distinguish accurately between failure, unverified and the supported scope. Formal experiments keep the corresponding reproduction information according to [evaluation.md](evaluation.md).

## Review and documentation updates

- A review first checks where responsibilities lie, the task and physical conditions, the control semantics, scoring and conclusions, and only then implementation details. Style issues should not hide or replace validity issues.
- A rule change is maintained in the corresponding `rules/` file, and the references in the root entry point and the related procedures are checked. Do not maintain several long versions of the same rule.
- When a module's or script's responsibility, inputs / outputs or call chain is added, moved or changed, update the relevant part of [architecture.md](../../docs/dev/architecture.md) as well. Concrete protocols stay maintained in the corresponding protocol documents; do not copy the implementation again for a local change that does not move an architecture boundary.
- Public documents (README.md, README_zh.md, `docs/`, notes such as `suites/_meshes/*/IMPORT.md`) hold only basic information and usage, and stay short enough that a person reads them. A reader who needs details asks an agent to read the code. So a public document does not describe how the code works step by step, list internal checks or error messages, repeat values that live in configuration files, keep verification records, history or status notes, or explain the same thing as another page: it links instead. When adding to a public document, add the shortest text that lets a user use the feature, and cut something if the page grows.
- The README describes positioning, boundaries and actual usage; AGENTS maintains the key invariants and the routing; machine-specific notes stay in `local/` and designs and staged plans in `agents/journals/`, neither of which is in the repository.
- Project documents do not store chat logs, temporary task lists or volatile TODOs. Run progress and faults are written into the corresponding run records, and the status of candidate interfaces and unverified capabilities must be stated.

# Common metrics

Commands for running and rescoring are in the [evaluation workflow](README.md); what a rollout records and the clock conventions are in the [evaluation protocol](protocol.md).

## Metric overview

The metrics fall into three groups. Reports, cross-batch comparisons and the results dashboard all show these three groups (`reporting.METRIC_GROUPS`). In the Direction column, ↑ / ↓ means higher / lower is better. A metric marked "context" has no better or worse direction: it only helps to read the other metrics of its group and is not ranked. Within an evaluation seed the cases are averaged with equal weight, and reports give the mean ± sample standard deviation over evaluation seeds; the dashboard's summary rows are aggregated the same way. The exact formulas, the failure handling and the aggregation are in the code: `metrics.py` (per-trajectory metrics) and `aggregate.py` (set aggregation) in `src/h2r_bench/evaluation/`.

### Tracking Accuracy: do the objects follow the reference

| Metric | Field | Unit | Direction | Definition | Trajectories |
| --- | --- | --- | --- | --- | --- |
| SR | `success_rate_pct` | % | ↑ | The rollout is complete and valid and, at every frame, each object's mean surface-point distance is ≤ 5 cm (a hinged object counts as one object), each part's orientation error is ≤ 30° and each hinge's angle error is ≤ 30° | All declared |
| AUC10-All | `add_auc_10_all_pct` | % | ↑ | Area under the ADD accuracy curve up to 10 cm: the mean over frames of `max(1 − d / 10 cm, 0)`, where `d` is the mean distance of the surface points of all scored parts; invalid or missing frames count as 0 | All declared |
| AUC10-SR | `add_auc_10_success_pct` | % | ↑ | Same | Successful |
| Surface position error | `surface_position_error_cm` | cm | ↓ | Distance of corresponding surface points to the reference, averaged over frames, parts and points | Successful |
| Surface velocity error | `surface_velocity_error_m_s` | m/s | ↓ | Norm of the difference between the velocity of corresponding surface points and the reference velocity, averaged over frames, parts and points | Successful |
| Object position error | `object_position_error_cm` | cm | ↓ | Distance of each part's body origin to the reference, averaged over frames and parts; an auxiliary metric that depends on where the part frame's origin is | Successful |
| Object orientation error | `object_orientation_error_deg` | ° | ↓ | Rotation angle of each part relative to the reference, averaged over frames and parts | Successful |
| Articulation error | `articulation_joint_error_deg` | ° | ↓ | Absolute hinge angle error, averaged over frames and hinges; not applicable when the task has no object joint | Successful |

### Action Quality: how the robot moves and touches

All of these are averaged over complete rollouts (the whole task was run, whether or not SR passed). Trajectories that terminated early, crashed, were rejected at initialization or are missing are not included.

| Metric | Field | Unit | Direction | Definition |
| --- | --- | --- | --- | --- |
| Wrist translation acceleration | `wrist_translation_acceleration_m_s2` | m/s² | ↓ | Norm of the second difference of the wrist position, RMS over time, hands weighted equally |
| Wrist angular acceleration | `wrist_rotation_acceleration_rad_s2` | rad/s² | ↓ | Norm of the first difference of the wrist angular velocity, RMS over time, hands weighted equally |
| Finger joint acceleration | `finger_joint_acceleration_rad_s2` | rad/s² | ↓ | Second difference of the finger joint positions, RMS over time and all finger joints of the hand, hands weighted equally |
| Hand keypoint acceleration | `hand_keypoint_acceleration_m_s2` | m/s² | ↓ | Second difference of the world positions of each hand's keypoints (the wrist frame origin and points along every finger), RMS over time and keypoints, hands weighted equally; one quantity for wrist and finger motion together |
| Wrist translation jerk | `wrist_translation_jerk_m_s3` | m/s³ | ↓ | Same, third difference |
| Wrist rotation jerk | `wrist_rotation_jerk_rad_s3` | rad/s³ | ↓ | Same, second difference of the angular velocity |
| Finger joint jerk | `finger_joint_jerk_rad_s3` | rad/s³ | ↓ | Same, third difference |
| Hand keypoint jerk | `hand_keypoint_jerk_m_s3` | m/s³ | ↓ | Same as the hand keypoint acceleration, third difference |
| CCR (contact chattering rate) | `contact_chattering_rate_200ms` | 1/(finger·s) | ↓ | Number of brief touches and brief dropouts between a finger and the target object lasting 33.3-200 ms, divided by the number of fingers and the task duration |
| Contact force fluctuation | `contact_force_fluctuation_per_s` | 1/s | ↓ | Rate of change of a loaded finger's frame-mean contact force between consecutive frames, divided by its mean force |
| Contact coverage | `contact_coverage_pct` | % | context | Share of the task during which at least one finger touches the target object. CCR is normalized by the whole task time, so a method that touches less also has fewer events; read CCR together with it |
| Grip force | `grip_force_to_weight` | × object weight | context | Mean of the summed contact force of all fingers while a finger is loaded, divided by the nominal weight of the target object. Force fluctuation is normalized by the mean force, so pressing harder lowers it; read it together with this |

A complete rollout in which no finger ever touches the target object has no CCR, contact force fluctuation or grip force: it is left out of their means and counted separately as `no_contact`. Its contact coverage is 0 and enters the mean, and the acceleration and jerk metrics include it as usual.

### Efficiency: the cost of processing human data

| Metric | Field | Unit | Direction | Definition | Sequences |
| --- | --- | --- | --- | --- | --- |
| Processing time | `synthesis_time_ratio` | s/s (shown as × in the dashboard) | ↓ | Wall-clock time of the successful runs of the method's build (preparation and training), divided by the duration of the human clip | From each case's build record: sequences with a deployable artifact that was executed |

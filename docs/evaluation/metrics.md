# Common metrics

Commands for running and rescoring are in the [evaluation workflow](README.md); what a rollout records and the clock conventions are in the [evaluation protocol](protocol.md).

## Metric overview

The metrics fall into five groups. Reports, cross-batch comparisons and the results dashboard all show these groups (`reporting.METRIC_GROUPS`). In the Direction column, ↑ / ↓ means higher / lower is better. A metric marked "context" has no better or worse direction: it only helps to read the other metrics of its group and is not ranked. Within an evaluation seed the cases are averaged with equal weight, and reports give the mean ± sample standard deviation over evaluation seeds; the dashboard's summary rows are aggregated the same way. The exact formulas, the failure handling and the aggregation are in the code: `metrics.py` (per-trajectory metrics) and `aggregate.py` (set aggregation) in `src/h2r_bench/evaluation/`.

### Success: did the task succeed

All four count every declared trajectory; a rollout that is not complete and valid fails. SR-Mean and SR-Max come first: they also require the robot hands to stay near the human hand (see Human Hand Fidelity) and are unavailable without a hand correspondence. The object rates SR-Obj-Mean and SR-Obj-Max judge only the objects. The thresholds are in `conf/evaluation/metrics/default.yaml`.

| Metric | Field | Unit | Direction | Definition |
| --- | --- | --- | --- | --- |
| SR-Mean | `mean_success_rate_pct` | % | ↑ | SR-Obj-Mean, and each hand's fingertip (averaged over the fingertips), wrist position and wrist orientation distances from the human hand, each averaged over the task, are within the thresholds of `mean_success` |
| SR-Max | `max_success_rate_pct` | % | ↑ | SR-Obj-Max, and the same hand distances are within the thresholds of `max_success` at every frame |
| SR-Obj-Mean | `object_mean_success_rate_pct` | % | ↑ | Each object's mean surface-point distance (a hinged object counts as one object), each part's orientation error and each hinge's angle error, each averaged over the whole task, are within the thresholds of `object_mean_success`; a brief excursion can pass |
| SR-Obj-Max | `success_rate_pct` | % | ↑ | The same object errors are within the looser thresholds of `success` at every frame |

### Object Tracking: how closely the objects follow the reference

"Successful" means SR-Obj-Max.

| Metric | Field | Unit | Direction | Definition | Trajectories |
| --- | --- | --- | --- | --- | --- |
| AUC10-All | `add_auc_10_all_pct` | % | ↑ | Area under the ADD accuracy curve up to 10 cm: the mean over frames of `max(1 − d / 10 cm, 0)`, where `d` is the mean distance of the surface points of all scored parts; invalid or missing frames count as 0 | All declared |
| AUC10-SR | `add_auc_10_success_pct` | % | ↑ | Same | Successful (SR-Obj-Max) |
| Surface position error | `surface_position_error_cm` | cm | ↓ | Distance of corresponding surface points to the reference, averaged over frames, parts and points | Successful |
| Surface velocity error | `surface_velocity_error_m_s` | m/s | ↓ | Norm of the difference between the velocity of corresponding surface points and the reference velocity, averaged over frames, parts and points | Successful |
| Object position error | `object_position_error_cm` | cm | ↓ | Distance of each part's body origin to the reference, averaged over frames and parts; an auxiliary metric that depends on where the part frame's origin is | Successful |
| Object orientation error | `object_orientation_error_deg` | ° | ↓ | Rotation angle of each part relative to the reference, averaged over frames and parts | Successful |
| Articulation error | `articulation_joint_error_deg` | ° | ↓ | Absolute hinge angle error, averaged over frames and hinges; not applicable when the task has no object joint | Successful |

### Human Hand Fidelity: how far the robot hand is from the human hand

Averaged over complete rollouts, successful or not, like Action Quality. They use the bench's correspondence in `conf/evaluation/hands/<hand>/correspondence.yaml` ([robots](../robots.md)); a hand model without one leaves them unavailable. They are a reference: a method may rightly move differently from the human hand, so they are not ranked.

| Metric | Field | Unit | Direction | Definition |
| --- | --- | --- | --- | --- |
| Fingertip vs human | `human_fingertip_error_cm` | cm | context | Distance of each robot fingertip from the corresponding fingertip of the demonstrated MANO hand, averaged over frames and fingertips, hands weighted equally |
| Wrist position vs human | `human_wrist_position_error_cm` | cm | context | Distance of the wrist measurement frame from the MANO wrist, averaged over frames, hands weighted equally |
| Wrist orientation vs human | `human_wrist_orientation_error_deg` | ° | context | Rotation angle between the wrist measurement frame (mapped to MANO axes) and the MANO wrist, averaged over frames, hands weighted equally |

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
| Grip force | `grip_force_to_weight` | × object weight | ↓ | Mean of the summed contact force of all fingers while a finger is loaded, divided by the nominal weight of the target object; lower is a gentler grip. Force fluctuation is normalized by the mean force, so pressing harder lowers it; read the two together. The project page ranks it; reports and the dashboard still show it as context |

A complete rollout in which no finger ever touches the target object has no CCR, contact force fluctuation or grip force: it is left out of their means and counted separately as `no_contact`. Its contact coverage is 0 and enters the mean, and the acceleration and jerk metrics include it as usual.

### Efficiency

| Metric | Field | Unit | Direction | Definition | Sequences |
| --- | --- | --- | --- | --- | --- |
| Offline time | `synthesis_time_ratio` | s/s (shown as × in the dashboard) | ↓ | Wall-clock time of the successful runs of the method's build (preparation and training), divided by the duration of the human clip. Training may count up to a [milestone](README.md#milestones) at which it could have stopped | From each case's build record: sequences with a deployable artifact that was executed |
| Online control time | `online_control_time_ratio` | s/s (× task) | ↓ | Total server wait from observation to command, including communication, divided by total executed task time. Both totals omit the first control step of each episode. Above 1 is slower than real time on average. | One separate episode per case. Episodes with no time after the first step contribute nothing. Missing timing leaves the value blank. |

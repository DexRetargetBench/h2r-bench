# Sharpa Wave mesh snapshot

Meshes of the Sharpa Wave hand, shared by every suite version. Source, license and the changes to the upstream models are in `ATTRIBUTION.md`, `LICENSE.sharpa` and `NOTICE.sharpa`.

The folder is add-only: released suite versions pin each file they use by SHA-256 in their robot model's `manifest.yaml` (`shared_files_sha256`), so a changed mesh gets a new file name and the old file stays.

The robot models live in `suites/<version>/robot/<arm>_sharpa_wave/` and reference these meshes by relative path. Their MJCF defines the physics; the URDFs are for kinematics. Bench physics settings are applied when a robot package is prepared, without editing this snapshot. See [robots](../../../docs/robots.md) and [suite versions](../../../docs/suites/README.md).

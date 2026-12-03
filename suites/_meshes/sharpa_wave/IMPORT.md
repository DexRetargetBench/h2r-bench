# h2r_bench asset snapshot

This folder holds the Sharpa Wave hand's meshes and source records, shared by every
suite version. It is add-only: a changed mesh is added under a new file name and the
old file stays, because released versions pin each file they use by SHA-256 in their
robot model's `manifest.yaml` (`shared_files_sha256`).

Each robot model lives in a suite version, `suites/<version>/robot/<arm>_<hand>/`,
with its own `manifest.yaml`, one bimanual MJCF and the bimanual and per-hand URDFs;
`vw_xyz_sharpa_wave` is the six-scalar-joint virtual wrist of this delivery (`vw`:
virtual wrist; `xyz`: the serial order of its rotation axes). Left-only, right-only
and bimanual robot packages are all derived from the bimanual MJCF by `prepare-robot`;
the right-only MJCF of the original delivery was removed.
Base profiles, USD models and method code are not included. Model files were renamed
and their mesh references rebased to `../../../_meshes/sharpa_wave/meshes/`; the
remaining copied files are unchanged.

`ATTRIBUTION.md`, `provenance.lock` and available license/notice files retain the
source records. Their source inventory digests, profile lists and counts refer
to the upstream bundle, not this subset. Source checksum inventories were not
present in the imported checkout; delivery checksums are in the model manifests.

URDFs retain source format semantics; MJCF is authoritative for physical inertia,
actuators, passive dynamics, gravity compensation and contact. Nominal bench
physics is applied to newly prepared robot packages without editing this snapshot.

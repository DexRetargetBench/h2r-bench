# Candidate sequences

Sequences that were considered for a suite version but are not in its `included` lists, with their settings and the object files only they use. `v0.1/` mirrors `suites/v0.1/preprocess/`; its `sequences.yaml` files keep the full category lists (`included`, `poor_human_data_quality`, `excluded`). Released versions do not change, so a candidate enters the benchmark by moving into the next version directory when that version is created.

This directory is not a suite version (its name starts with `_`) and no command reads it.

"""The Dexify clip list (HF sanbens/Dexify) as a selection of source windows.

Dexify releases retargeted clips with a 60 Hz human reference but no source frame ranges. The bench uses the
release only as a list: `match.py` finds each clip's window in the source dataset, and `segment_list.py`
authors the segment list of a suite version from it, with Dexify's supports and masses. The tasks themselves
are rebuilt from the source datasets by the common pipeline; no Dexify array enters a demo.
"""

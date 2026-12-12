"""Dexify's clip list (HF sanbens/Dexify) as a selection of source windows.

Dexify releases retargeted clips with a 60 Hz human reference but no source frame ranges. The bench uses the
release only as a list: `sources.py` maps a clip to its source sequence, `match.py` finds the clip's window in it,
and `segment_list.py` writes a suite version's segment lists with Dexify's support disks and masses. The demos are
rebuilt from the source datasets by the common pipeline; no Dexify array enters a demo.
"""

"""English display text for immutable bundles containing legacy Chinese notes."""

import re


LEGACY_NOTES = {
    "场景先验由 benchmark 指定；ArtiGrasp 惯性不是 ARCTIC 实测值。":
        "Scene priors are specified by the benchmark; ArtiGrasp inertials are not ARCTIC measurements.",
    "沿用完整记录的有限支撑面；顶面取源第 0 帧两部件最低点，固定此静态支撑假设。":
        "Retain the finite support for the full sequence. Fix its top at the lowest vertex of both parts in source frame 0, assuming static support.",
    "沿用完整记录的有限支撑面；顶面取第 0 帧两部件最低点。":
        "Retain the finite support for the full sequence. Set its top to the lowest vertex of both parts in source frame 0.",
    "完整记录桌面 XY 沿用已有设定；顶面取第 0 帧两部件最低点。":
        "Retain the existing table XY settings for the full sequence. Set its top to the lowest vertex of both parts in source frame 0.",
    "将旧实验的被动铰链先验固定为完整记录的共同物理条件，不表示测得的阻尼或摩擦。":
        "Use the legacy passive hinge priors as shared physics for the full sequence; damping and friction are assumptions, not measurements.",
    "沿用有限支撑面而非无限地板；顶面取第 0 帧两部件最低点。":
        "Retain a finite support without an infinite floor. Set its top to the lowest vertex of both parts in source frame 0.",
}

_HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]")


def english_display(value):
    """Translate reviewed legacy notes without changing the saved artifact.

    Reject unknown Chinese text rather than hiding it or displaying escape codes.
    New user-facing notes must be authored in English.
    """
    if isinstance(value, str):
        text = LEGACY_NOTES.get(value, value)
        if _HAN.search(text):
            raise ValueError("Viser panel text requires a reviewed English translation.")
        return text
    if isinstance(value, dict):
        return {english_display(key): english_display(item) for key, item in value.items()}
    if isinstance(value, list):
        return [english_display(item) for item in value]
    return value

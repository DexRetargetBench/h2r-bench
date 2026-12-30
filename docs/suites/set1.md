# Set 1: 50 diverse and challenging tasks

Fifty human demonstrations, ten from each of five datasets, selected to be diverse and challenging yet physically
feasible. The [leaderboard](../evaluation/leaderboard.md) uses version `v0.4`. How versions work is in
[suite versions](README.md).

## Content

Versions up to `v0.4` use `vw_free_sharpa_wave`. [`set1-v0.5`](../../suites/set1-v0.5/suite/default.yaml)
pairs each demonstration with both Sharpa Wave and Wuji Hand 2.2 Glove on [free-floating wrists](../robots.md),
giving 50 tasks per robot. Results of different robots are not compared.

The default suite (`suite/default.yaml`) holds the `included` sequences of
`suites/<version>/preprocess/<dataset>/sequences.yaml`:

| Dataset | Demonstrations | Kind of interaction |
| --- | --- | --- |
| ARCTIC | 10 | Two hands, one object with two parts on a hinge |
| OakInk2 | 10 | Subtasks of everyday multi-object tasks |
| HOT3D | 10 | Moving and turning one everyday object |
| TACO | 10 | Two hands, a tool and a target object |
| DexterHand | 10 | Left hand only: flipping and rotating simple shapes in the hand |

The example suite (`suite=examples`) is one TACO sequence and needs only TACO and MANO.

## Versions

| Version | Released | `suite_id` | Changes |
| --- | --- | --- | --- |
| `set1-v0.5` | 2026-12-30, tag `suite/set1-v0.5` | `b811011429d6a113559260c9c819c959de66a8e6d3610a68fd47d3882e241fa8` | Second robot `vw_free_wuji_hand2_2`, 100 tasks in total; Newton iteration limit 100 instead of 20; table heights of the ARCTIC phone and four HOT3D sequences (keyboard, mustard bottle, vegetable model, juice carton) adjusted by up to 3.9 mm |
| `v0.4` | 2026-12-07, tag `suite/v0.4`; leaderboard | `069350517d35ebd8b951ccd6208c2d1b7d50494222e3fc004338dbaca2e21c07` | MuJoCo default contact friction `[1.0, 0.005, 0.0001]` for objects, table, supports and robot (`condim: 4`, so rolling friction does not act); ARCTIC waffle iron `s04-waffleiron_use_02` instead of `s09-waffleiron_use_02`; ARCTIC phone hinge friction loss 0.1 Nm instead of 0.025; ids are the same on every machine |
| `v0.2` | 2026-12-06, tag `suite/v0.2` | `197443ec8a2dd6e60f90636c328e353254f37d50a1caf470bc9094ce22fa6e36` | Finger targets clipped to the joint ranges of the robot model (`actuator_ctrl_limited: true`) |
| `v0.1` | 2026-12-04, tag `suite/v0.1` | `fcb932dd0360a96bb3ac9256dcf93695a87962e2f7c705a501b0921c7041044f` | First release; finger targets beyond the joint ranges executed as given |

Every version has new robot and task packages, so results of two versions are not comparable.

## Required data

| Data | Access | Root variable | How to download |
| --- | --- | --- | --- |
| ARCTIC | Registration | `H2R_ARCTIC_ROOT` | [arctic.md](../datasets/arctic.md#download) |
| ArtiGrasp physics assets (for ARCTIC) | Public Git repository | `H2R_ARTIGRASP_ROOT` | [arctic.md](../datasets/arctic.md#download) |
| OakInk2 | One-command download | `H2R_OAKINK2_ROOT` | [oakink2.md](../datasets/oakink2.md#download) |
| HOT3D | Registration | `H2R_HOT3D_ROOT` | [hot3d.md](../datasets/hot3d.md#download) |
| TACO | One-command download | `H2R_TACO_ROOT` | [taco.md](../datasets/taco.md#download) |
| DexterHand | One-command download | `H2R_DEXTERHAND_ROOT` | [dexterhand.md](../datasets/dexterhand.md#download) |
| MANO hand model | Registration | `H2R_MANO_ROOT` | [preprocess.md](../preprocess.md#setup) |

## Build

```bash
uv run --extra data h2r-bench download-data              # TACO, OakInk2, DexterHand
h2r-bench prepare-suite suite_version=v0.4                # after setting the roots above
h2r-bench check-suite runs/suites/<YYMMDD-HHMM>-h2r_suite_v0.4   # compare with suites/v0.4/release.json
```

The suite is not hosted: ARCTIC and HOT3D cannot be redistributed. Build from the version's tag in the locked
environment; `check-suite` tells whether you hold the released tasks. The ids of `v0.1` and `v0.2` cover the bytes
of the built files, which differ between processors, so for them `check-suite` may report different tasks on your
machine although they are the same.

`set1-v0.5` uses the same data roots. Build both robots, or only one under its own suite name:

```bash
h2r-bench prepare-suite suite_version=set1-v0.5
h2r-bench prepare-suite suite_version=set1-v0.5 'suite.robots=[vw_free_wuji_hand2_2]' suite.name=h2r_suite_set1-v0.5_wuji
```

Without the registration datasets ARCTIC and HOT3D, drop them and give the subset its own name, so that it is not
mistaken for the official suite:

```bash
h2r-bench prepare-suite suite_version=v0.4 '~suite.datasets.arctic' '~suite.datasets.hot3d' \
    suite.name=h2r_suite_v0.4_no_arctic_hot3d
```

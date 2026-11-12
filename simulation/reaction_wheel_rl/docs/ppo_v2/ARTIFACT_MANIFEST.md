# PPO v2 artifact manifest

Back to the [START HERE README](../../../../README.md). Hashes were recorded on 2026-11-12 from the archived files.
Paths are relative to `simulation/reaction_wheel_rl/`. `runs/` and `results/` are ignored by Git; only the files
in section 1 are part of this branch.

The PPO v2 work is stored in three places:

| Place | Contents |
|---|---|
| **This branch** (`feature/ppo-v2-development`) | source code, configurations, tests, documentation and the PPO v1 baseline models |
| **[Model Release `ppo-v2-synthetic-seed2`](https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/releases/tag/ppo-v2-synthetic-seed2)** | the software-integration package: the selected seed 2 model with Python and C inference |
| **[Evidence Release `ppo-v2-evidence-v1`](https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/releases/tag/ppo-v2-evidence-v1)** | the evidence archive: the five selected models, training and selection records, and the #79 and #80 results |

## Summary

| Artifact group | In this branch | Model Release | Evidence Release | Kept outside GitHub only |
|---|---|---|---|---|
| Source code, configurations, tests, documentation | yes | no | no | - |
| PPO v1 baseline checkpoints and training records (`runs/ppo/main_rewardB/`, 38 files) | yes | no | `best.zip` and `run.json` of each seed | - |
| PPO v2 seed 2 selected checkpoint | no | **yes** | **yes** | - |
| PPO v2 seed 2 NumPy/C exports, test vectors, interface specification | no | **yes** | no | - |
| PPO v2 seeds 0, 1, 3, 4 selected checkpoints, and `best.zip` / `final.zip` of all seeds | no | no | **yes** | - |
| PPO v2 selection records, training logs and plots (`runs/ppo/v2_main/`) | no | no | **yes** | - |
| PPO v2 intermediate checkpoints (`runs/ppo/v2_main/seed_<k>/checkpoints/`, 150 files, 23 MB) | no | no | no | yes |
| #79 frozen selection reference, per-candidate results and development comparison (`results/retrain_v2/`) | no | no | **yes** (the pilot run is excluded) | pilot run |
| #80 freeze record, run log, held-out results, output checksums and re-analysis (`results/compare_v80*`) | no | no | **yes** | - |
| Physics regression references from the #28 Simulink model (6 CSV files) | no | no | no | yes |
| PPO v2.1 experiment (pilot and main runs, rejected candidate) | no | no | no | yes (separate work, not part of PPO v2) |

## 1. Included in this branch

- All source code, configurations, tests and documentation listed in the [directory map](../../../../README.md#directory-map).
- Frozen configurations, unchanged (their hashes are recorded in the freeze records):

| File | SHA-256 | Frozen by |
|---|---|---|
| `configs/compare_v80.toml` | `ab5f638a23ef321d56b8a8035e22039d0d901999872e0c65b2062dde87912346` | #80 freeze record (`config_sha256`, identical) |
| `configs/retrain_v2.toml` | `e5c6783cf2038913fa7428a9d6d9ba005e8ffc9bd6f1157e1e6195afff4e0dbb` | #79: its `[selection]` table hash `217ec51d943da2ce` is stored in the selection reference |
| `configs/selection_frozen.toml` | `eda4daf3b46ce159ffbd7f12a6e7624fe16bcfd53b8e1da4283fcdde5e23a7d4` | #52 PPO v1 selection rule |
| `configs/train_ppo_v2.toml` | `3b3417dbc03047d2e0170301236413d894f60a30f9a80635e3ed73096b6872c4` | #80 freeze record (code and configuration hashes) |

- PPO v1 baseline checkpoints (with `run.json`, `validation.csv`, exports and plots in the same folders):

| Path (under `simulation/reaction_wheel_rl/`) | Bytes | SHA-256 | Content |
|---|---|---|---|
| `runs/ppo/main_rewardB/seed_0/best.zip` | 149,519 | `315d7153b6b57e9e9cb983be7c56a02f99c311faf38404c8120836a88de3c67c` | PPO v1 baseline, chosen by `selection_frozen.toml` |
| `runs/ppo/main_rewardB/seed_1/best.zip` | 149,535 | `b419bd2d711884adaf6aa519a571f6bff8c71a312d20f906fee0984ca92cdf38` | PPO v1 baseline, chosen by `selection_frozen.toml` |
| `runs/ppo/main_rewardB/seed_2/best.zip` | 149,532 | `570b6151f19324ee9268288add4130f87cc574e175dca7ac81dc505320da94ea` | PPO v1 baseline, chosen by `selection_frozen.toml` |
| `runs/ppo/main_rewardB/seed_3/best.zip` | 149,535 | `90556566e7233b89cbaf4239016632d6d0e7ceb22fd365d10b7ba83eac22dc1b` | PPO v1 baseline, chosen by `selection_frozen.toml` |
| `runs/ppo/main_rewardB/seed_4/best.zip` | 149,535 | `617a5209e3df86deb37e377ac888c1f44c93ed0beaf74407fee9f109633de7d9` | PPO v1 baseline, chosen by `selection_frozen.toml` |

## 2. Model Release (software-integration package)

[Release `ppo-v2-synthetic-seed2`](https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/releases/tag/ppo-v2-synthetic-seed2),
asset `PPO_v2_seed2_software_integration_handoff_2026-11-12_r2.zip` (217,228 bytes, SHA-256
`f392e154c86063e63bed77aa05546411f0f0de8113924e0acb52334cf94a90d1`). It contains the PPO v2 seed 2 selected
checkpoint (SHA-256 `318b65e492324f3395c2fabade0ee9a6cc7a90f071ec163be2c29efe4b891e23`), its NumPy and C exports,
100 test vectors, a parity report, the interface specification and the seed 2 selection record.

## 3. Evidence Release (training and evaluation evidence)

[Release `ppo-v2-evidence-v1`](https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/releases/tag/ppo-v2-evidence-v1),
tag at commit `858b9fc` of this branch, published 2026-11-12. Assets:

| Asset | Bytes | SHA-256 |
|---|---|---|
| `PPO_v2_Training_and_Evaluation_Evidence_v1.zip` | 17,285,604 | `daa05a59cb98dcea932f71b5654e1af94e5e232b1846e007e0aef3a89e2b866e` |
| `PPO_v2_Training_and_Evaluation_Evidence_v1.zip.sha256` | 113 | `6891288daaa566f0a4c25b20368653afe79a1b7ce9809e0f50efc1174c402d2e` |

The archive holds 91 evidence files (46.9 MB uncompressed), each an exact byte copy of the original, plus a
README, a manifest with the original path and SHA-256 of every file, `SHA256SUMS.txt`, verification scripts and
`place_into_branch.py`, which copies the files to their original paths in a checkout of this branch without
overwriting anything. It contains:

- the five PPO v2 runs: `selected.zip`, `best.zip`, `final.zip`, `run.json`, training logs and plots;
- the selection reference, the five selection records and the per-episode results of all 31 candidates per seed;
- the #79 development comparison (13,600 episodes, summary, report);
- the #80 freeze record, run log, nine output checksums, episode CSVs, summary, report, secondary results and the
  later re-analysis (a verification that simulated nothing);
- the PPO v1 baseline `best.zip` and `run.json` of each seed;
- the 19 reproducibility fingerprints with the script that computes them.

Not included: the 150 intermediate checkpoints (their per-episode selection results are in the archive), the #79
pilot run, the six #28 Simulink CSV files and the PPO v2.1 experiment. These stay archived outside GitHub.

## 4. PPO v2 evidence files (published in the evidence Release)

The original paths and hashes of the main evidence files. They are unchanged in the evidence archive.

PPO v2 selected checkpoints:

| Path (under `simulation/reaction_wheel_rl/`) | Bytes | SHA-256 | Content |
|---|---|---|---|
| `runs/ppo/v2_main/seed_0/selected.zip` | 151,403 | `f1921f81d5c5eae8fe41d005918c343a7a6919ae1a6fddeb62d2de6488c9005c` | PPO v2 selected checkpoint |
| `runs/ppo/v2_main/seed_1/selected.zip` | 151,396 | `f72f0724a187f7b93eefddd6e44eb8e0c42dffd316b218b1158bfd8c18b279cc` | PPO v2 selected checkpoint |
| `runs/ppo/v2_main/seed_2/selected.zip` | 151,402 | `318b65e492324f3395c2fabade0ee9a6cc7a90f071ec163be2c29efe4b891e23` | PPO v2 selected checkpoint (also inside the model Release package) |
| `runs/ppo/v2_main/seed_3/selected.zip` | 151,407 | `fba7842ff6ce3183bfa9ccf6e03e47c02618c1f8244a0c2e4e51d1725fb1d331` | PPO v2 selected checkpoint |
| `runs/ppo/v2_main/seed_4/selected.zip` | 151,406 | `c9c3dd33409f0c63192f375ef628e7310f168673dd57a331d8781129d9f12691` | PPO v2 selected checkpoint |

Selection records:

| Path (under `simulation/reaction_wheel_rl/`) | Bytes | SHA-256 | Content |
|---|---|---|---|
| `runs/ppo/v2_main/seed_0/selection.json` | 120,404 | `80a7585e2f72769e3d55391edd49408e8f579e6d4962872d7ebefaa4552f0253` | selection record: every candidate, every gate value |
| `runs/ppo/v2_main/seed_1/selection.json` | 120,193 | `ac39d69f9cfacd60ed8f36fc1ef21c9113ea77fc6a81d481b99ebe56da3973d3` | selection record: every candidate, every gate value |
| `runs/ppo/v2_main/seed_2/selection.json` | 120,254 | `e0a7eb04f4df4446e4efeb3b0bdc88f2f1901408aea36bf98e9c3738d9ca824d` | selection record: every candidate, every gate value |
| `runs/ppo/v2_main/seed_3/selection.json` | 120,432 | `65b2d29c1733c1a8a08b6b0ef9e7760bf0ed9d5c68060bf14750038704c56a82` | selection record: every candidate, every gate value |
| `runs/ppo/v2_main/seed_4/selection.json` | 120,253 | `19e4d57f675fbee2d325aa6db4adc533279079aa0423b9f30adddf162acf78f6` | selection record: every candidate, every gate value |

Frozen evaluation evidence:

| Path (under `simulation/reaction_wheel_rl/`) | Bytes | SHA-256 | Content |
|---|---|---|---|
| `results/retrain_v2/selection_reference.json` | 3,414 | `70296ca5df0665bd76a8f53109d5f9c72e067df1b5bd157cbf9812aafec42d3b` | frozen tuned-LQR reference for the selection gates (created once, before training) |
| `results/retrain_v2/comparison/v2_main/summary.json` | 53,740 | `2f4ef1bd1acb558d91d74cf8834e0866416f0dea944d40ccfe9d2517d21253bc` | #79 development comparison summary |
| `results/retrain_v2/comparison/v2_main/episodes.csv` | 3,039,335 | `b6db87ee83a42334439f4989e1c7458d8709863a6939df86e6f442d81397537a` | #79 development comparison, every episode |
| `results/compare_v80_freeze.json` | 7,029 | `9a79a8e7aacd2b465118696850d2424b445c0fe1dcb2264898d90db1c525a193` | #80 freeze record (hashes of config, policies, code, versions) |
| `results/compare_v80_outputs_sha256_at_completion.txt` | 933 | `5d211f8d4638bda2365271321a22e9151525b89131ce100643fe9b96ba42f8bc` | #80 output checksums recorded at completion |
| `results/compare_v80_runlog.jsonl` | 817 | `76d333aba64da6637b993e2c7502b466cb223fc7314cda45e86ca42f024813ae` | #80 run log (one start, one end) |
| `results/compare_v80/summary.json` | 3,542,501 | `18232bb12a00d7fd64b63c76eb77f7211e92938c269376bf0f5380fa0a7b5114` | #80 held-out results, all statistics |
| `results/compare_v80/report.md` | 29,531 | `bd2dc438275ff3bdc81096204faca6236c1272a35258f8306d4400210196fdc9` | #80 held-out report |

## 5. What each reproduction step needs

| Step | Needs | Possible with |
|---|---|---|
| Run the tests and demos | this branch | this branch (10 environment tests skip without the evidence files and 6 physics tests without the #28 CSV files) |
| Train new PPO v1 / v2 policies | this branch | this branch; produces **new** runs, not byte-identical to the archived checkpoints |
| Re-check the archived #79 selection | the selection records, per-candidate results and `selection_reference.json` | this branch + evidence Release (re-scoring the saved results); re-simulating the candidates needs the 150 intermediate checkpoints, which are not published |
| Re-check the #79 development comparison | `results/retrain_v2/comparison/v2_main/` | this branch + evidence Release (recomputed from the saved episodes); it was run once and is not meant to be re-run |
| Check the frozen #80 held-out result | `results/compare_v80_freeze.json`, `results/compare_v80/`, the output checksums, the five v1 and five v2 checkpoints | this branch + evidence Release, after `place_into_branch.py --apply`; then `scripts/eval_controllers_v80.py --check-freeze` (needs the library versions pinned in `requirements.txt`) |
| Run the physics regression against #28 | the 6 Simulink CSV files in `visualization/data/simulink/` | not possible yet (not published) |
| Use the trained PPO v2 model | the model Release package | model Release (download) |

## 6. Do not regenerate or alter without approval

- `results/compare_v80*`: the #80 held-out evaluation was run once (2026-11-11). Running `--freeze` or `--run` again
  would create a second, unregistered result; the held-out seeds (4,000,000-4,500,000) are used up.
- `results/retrain_v2/selection_reference.json` and the five `selected.zip`: the frozen #79 selection; the
  reference is never recomputed (`scripts/select_checkpoint.py` refuses to overwrite it).
- `configs/compare_v80.toml`, `configs/retrain_v2.toml`, `configs/selection_frozen.toml`, `configs/train_ppo_v2.toml`
  and the `rwrl/` and `rwp/` source files recorded in the #80 freeze: any change breaks `--check-freeze`.

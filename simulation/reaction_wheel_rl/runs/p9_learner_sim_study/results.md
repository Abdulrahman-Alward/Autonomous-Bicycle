| Start | Robot | Trials | PPO updates | A/B outcomes | Final incumbent | Mean balance s (start -> final, 40 x 60 s) | Full 60 s (start -> final) |
|---|---|---|---|---|---|---|---|
| v0 | 0 | 60 | 4 | rollback, inconclusive, promote | v0004 | 5.8 -> 5.7 | 0.00 -> 0.00 |
| v0 | 1 | 60 | 5 | inconclusive, inconclusive, inconclusive | v0000 | 5.7 -> 5.7 | 0.00 -> 0.00 |
| v0 | 2 | 60 | 6 | inconclusive, inconclusive, rollback, inconclusive | v0000 | 8.4 -> 8.4 | 0.00 -> 0.00 |
| v1_seed11 | 0 | 60 | 6 | inconclusive, inconclusive, inconclusive, promote, inconclusive | v0005 | 10.8 -> 11.8 | 0.00 -> 0.00 |
| v1_seed11 | 1 | 60 | 6 | inconclusive, inconclusive, inconclusive, inconclusive | v0000 | 8.4 -> 8.4 | 0.00 -> 0.00 |
| v1_seed11 | 2 | 60 | 8 | rollback, inconclusive, inconclusive, promote, rollback, rollback | v0005 | 26.7 -> 33.9 | 0.03 -> 0.05 |

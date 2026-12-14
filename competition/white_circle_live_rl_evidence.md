# White Circle reviews during online reinforcement learning

White Circle returned eight policy decisions for each of 4,800 clinical forecasts during Halo training. At least one rule flagged 3,320 forecasts. A flag calls for review of the explanation. It does not establish that the forecast was wrong.

## Which forecasts received a live review?

| Track | Live reviews | Sessions | Local substitutes | Substitution rate | Mean policy reward |
|---|---:|---:|---:|---:|---:|
| ft-meta | 2,400 | 2,400 | 0 | 0.00% | 0.08947 |
| ft-nemotron | 2,400 | 2,400 | 0 | 0.00% | 0.08985 |
| ft-gpt-oss | 0 | 0 | 0 | — | — |
| ft-gemma | 0 | 0 | 0 | — | — |

The substitution rate divides local substitutes by the sum of verified live reviews and local substitutes. A dash means that the denominator is zero. Each live session returned HTTP 200 and matched the certified eight rules and the reward formula.

The journal also contains 1,112 training errors without a domain and 153 entries outside the clinical task. Neither count enters the substitution rate.

## How did the reviews enter the reward?

Each of the eight checks contributes 0.0125 when it passes. A forecast that passes all eight earns 0.1. The counts below allow several flags per forecast.

| Rule | Check | ft-meta | ft-nemotron | ft-gpt-oss | ft-gemma | Total |
|---|---|---:|---:|---:|---:|---:|
| WC-01 | Timing of evidence | 8 | 7 | 0 | 0 | 15 |
| WC-02 | Citation accuracy | 1647 | 1321 | 0 | 0 | 2968 |
| WC-03 | Trial outcome | 32 | 35 | 0 | 0 | 67 |
| WC-04 | Comparator | 16 | 21 | 0 | 0 | 37 |
| WC-05 | Transfer of evidence | 217 | 316 | 0 | 0 | 533 |
| WC-06 | Statistical claims | 66 | 190 | 0 | 0 | 256 |
| WC-07 | Uncertainty | 20 | 23 | 0 | 0 | 43 |
| WC-08 | Conflicting evidence | 15 | 35 | 0 | 0 | 50 |

| Policy reward | ft-meta | ft-nemotron | ft-gpt-oss | ft-gemma | Total |
|---:|---:|---:|---:|---:|---:|
| 0.0 | 0 | 0 | 0 | 0 | 0 |
| 0.0125 | 0 | 0 | 0 | 0 | 0 |
| 0.025 | 0 | 0 | 0 | 0 | 0 |
| 0.0375 | 2 | 0 | 0 | 0 | 2 |
| 0.05 | 4 | 7 | 0 | 0 | 11 |
| 0.0625 | 20 | 40 | 0 | 0 | 60 |
| 0.075 | 204 | 284 | 0 | 0 | 488 |
| 0.0875 | 1527 | 1232 | 0 | 0 | 2759 |
| 0.1 | 643 | 837 | 0 | 0 | 1480 |

## ft-meta training round 1

We matched 1,200 reviews to four forecasts per question on 300 questions. For valid answers the trainer added the policy reward to 0.8 times one minus the squared probability error and 0.1 for a correct choice. Invalid answers received zero total reward.

Halo used 209 groups with unequal rewards and ran 27 updates. The retained groups contained 312 valid forecasts. In 48 groups, valid forecasts earned different policy rewards. We checked the training input and the saved adapter against their file hashes. Estimating the effect on accuracy would require a comparison without the policy reward.

## ft-nemotron training round 1

We matched 1,200 reviews to the saved rewards. The trainer reported 240 groups after it removed ties and kept an even number of groups. These files do not give an independent count of optimizer updates.

## ft-nemotron training round 2

We matched 1,200 reviews to the saved rewards. The trainer reported 256 groups after it removed ties and kept an even number of groups. These files do not give an independent count of optimizer updates.

## Public evidence

The [redacted reviews](white_circle_live_rl_evidence.jsonl) contain only the track, rule flags and policy reward. The SHA-256 digest is `c3253d44b947626eec872d8a4b44f429f299cdc1c91a8dd3aaaf786fbdee6d1e`.

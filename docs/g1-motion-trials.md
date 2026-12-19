# G1 movement after gaze release

These Isaac Sim trials used synthetic gaze and measured the simulated pelvis. **Forward** ended
with tracking loss. The other actions ended when the gaze moved off the button. Each run contributed
one observation per direction. The differences describe these runs and cannot establish causation
or predict headset performance.

Of four ordinary attempts, three completed. The validator stopped
`gaze-move-20261219T041957Z-0ba76a8c` after Back reached 5.47 cm of lateral
deviation against a 5 cm limit. All three early-damping attempts completed.
The following table contains the six complete runs. See [the trial notes](g1-motion.md#measured-results)
for the failed check and interpretation. Camera, pivot and simulation-clock
checks are separate.

## Early stop damping

Each cell shows the **median [minimum, maximum]**. The last column subtracts the off median
from the on median before rounding. Speed differences use percentage points (pp).

| Action | Measurement | Off (n = 3) | On (n = 3) | On − off |
| --- | --- | ---: | ---: | ---: |
| Forward | Peak after (cm) | 43.99 [43.88, 46.35] | 42.53 [42.38, 43.01] | -1.46 |
| Forward | Net after (cm) | 39.99 [38.64, 42.41] | 41.99 [41.95, 42.52] | +2.01 |
| Forward | Held (cm) | 50.59 [50.17, 50.61] | 48.30 [47.63, 48.88] | -2.29 |
| Forward | Speed (%) | 27.30 [27.06, 27.42] | 26.18 [25.69, 26.36] | -1.12 pp |
| Backward | Peak after (cm) | 71.34 [70.97, 75.68] | 63.76 [63.13, 64.46] | -7.57 |
| Backward | Net after (cm) | 70.27 [70.26, 74.61] | 63.32 [62.98, 64.26] | -6.95 |
| Backward | Held (cm) | 178.93 [175.54, 180.21] | 176.15 [175.42, 177.41] | -2.77 |
| Backward | Speed (%) | 67.35 [66.08, 67.97] | 66.31 [66.03, 66.92] | -1.04 pp |
| Turn left | Peak after (deg) | 4.89 [3.27, 5.30] | 4.80 [2.27, 6.71] | -0.09 |
| Turn left | Net after (deg) | 2.88 [2.51, 4.17] | 4.79 [2.01, 6.55] | +1.90 |
| Turn left | Held (deg) | 37.24 [34.70, 39.73] | 30.25 [26.40, 32.19] | -7.00 |
| Turn left | Speed (%) | 52.85 [49.00, 56.10] | 42.71 [37.28, 45.46] | -10.14 pp |
| Turn right | Peak after (deg) | 6.36 [5.61, 6.96] | 6.72 [6.31, 6.79] | +0.37 |
| Turn right | Net after (deg) | 6.09 [4.62, 6.80] | 6.52 [6.10, 6.66] | +0.43 |
| Turn right | Held (deg) | 37.00 [36.77, 39.10] | 35.77 [35.68, 36.10] | -1.23 |
| Turn right | Speed (%) | 52.24 [51.92, 55.49] | 50.76 [50.38, 51.22] | -1.49 pp |

- **Peak after** measures the largest sampled absolute change in progress from the last held pose.
- **Net after** measures the signed change from that pose to the final observation. Negative values indicate retreat.
- **Held** measures progress in the requested direction from activation to the last held pose.
- **Speed** compares mean progress per second during the hold with the requested speed.

Walking uses centimeters along the starting heading. Turns use degrees in the requested direction.
A smaller peak can accompany slower movement during the hold. Compare both within the same action.

## Matched conditions

The requested hold was 1 s and the initial backward hold was 2.5 s.
For **each action separately**, the longest and shortest measured holds across all runs differ by
at most 50 ms. The same rule applies separately to the post-release observation windows.
The analysis excludes runs with in-motion camera captures, repeated IDs or identical full traces.

- The command ramp used bounded wall time. The gaze selection clock used simulation time.
- The speed scale was 3× with 0 s of dwell.
  Effective requests were 1.8 m/s forward, 1.05 m/s backward
  and 1.2 rad/s for turns.
- Heading hold was on with gain 9, a 0.05 s filter
  and a 0.4 rad/s correction limit.
- Command attack and release times were 0.9 s and 0.06 s.
  Logs from before the early damping option count as off.

<details>
<summary>Individual measurements for all 6 runs</summary>

Hold and observation times use simulation seconds. The action unit applies to peak, net and held progress.

| Run ID | Damping | Action | Hold (s) | After (s) | Peak after | Net after | Held | Speed (%) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gaze-move-20261219T040651Z-e4279816` | Off | Forward (cm) | 1.030 | 5.030 | 43.99 | 39.99 | 50.61 | 27.30 |
| `gaze-move-20261219T040651Z-e4279816` | Off | Backward (cm) | 2.530 | 5.030 | 75.68 | 74.61 | 178.93 | 67.35 |
| `gaze-move-20261219T040651Z-e4279816` | Off | Turn left (deg) | 1.025 | 5.035 | 5.30 | 4.17 | 37.24 | 52.85 |
| `gaze-move-20261219T040651Z-e4279816` | Off | Turn right (deg) | 1.030 | 5.035 | 5.61 | 4.62 | 36.77 | 51.92 |
| `gaze-move-20261219T041822Z-3667aecf` | Off | Forward (cm) | 1.025 | 5.035 | 46.35 | 42.41 | 50.59 | 27.42 |
| `gaze-move-20261219T041822Z-3667aecf` | Off | Backward (cm) | 2.525 | 5.035 | 70.97 | 70.27 | 180.21 | 67.97 |
| `gaze-move-20261219T041822Z-3667aecf` | Off | Turn left (deg) | 1.030 | 5.035 | 3.27 | 2.51 | 39.73 | 56.10 |
| `gaze-move-20261219T041822Z-3667aecf` | Off | Turn right (deg) | 1.030 | 5.030 | 6.36 | 6.09 | 37.00 | 52.24 |
| `gaze-move-20261219T042600Z-2122b5d4` | Off | Forward (cm) | 1.030 | 5.035 | 43.88 | 38.64 | 50.17 | 27.06 |
| `gaze-move-20261219T042600Z-2122b5d4` | Off | Backward (cm) | 2.530 | 5.035 | 71.34 | 70.26 | 175.54 | 66.08 |
| `gaze-move-20261219T042600Z-2122b5d4` | Off | Turn left (deg) | 1.030 | 5.030 | 4.89 | 2.88 | 34.70 | 49.00 |
| `gaze-move-20261219T042600Z-2122b5d4` | Off | Turn right (deg) | 1.025 | 5.035 | 6.96 | 6.80 | 39.10 | 55.49 |
| `gaze-move-20261219T041147Z-84591f77` | On | Forward (cm) | 1.030 | 5.035 | 42.53 | 41.99 | 48.88 | 26.36 |
| `gaze-move-20261219T041147Z-84591f77` | On | Backward (cm) | 2.530 | 5.035 | 63.13 | 62.98 | 175.42 | 66.03 |
| `gaze-move-20261219T041147Z-84591f77` | On | Turn left (deg) | 1.030 | 5.030 | 4.80 | 4.79 | 30.25 | 42.71 |
| `gaze-move-20261219T041147Z-84591f77` | On | Turn right (deg) | 1.025 | 5.035 | 6.72 | 6.52 | 35.77 | 50.76 |
| `gaze-move-20261219T041654Z-7a8f7c00` | On | Forward (cm) | 1.025 | 5.035 | 43.01 | 42.52 | 48.30 | 26.18 |
| `gaze-move-20261219T041654Z-7a8f7c00` | On | Backward (cm) | 2.525 | 5.035 | 63.76 | 63.32 | 177.41 | 66.92 |
| `gaze-move-20261219T041654Z-7a8f7c00` | On | Turn left (deg) | 1.030 | 5.035 | 6.71 | 6.55 | 26.40 | 37.28 |
| `gaze-move-20261219T041654Z-7a8f7c00` | On | Turn right (deg) | 1.030 | 5.030 | 6.31 | 6.10 | 35.68 | 50.38 |
| `gaze-move-20261219T042110Z-445cfc03` | On | Forward (cm) | 1.030 | 5.035 | 42.38 | 41.95 | 47.63 | 25.69 |
| `gaze-move-20261219T042110Z-445cfc03` | On | Backward (cm) | 2.530 | 5.035 | 64.46 | 64.26 | 176.15 | 66.31 |
| `gaze-move-20261219T042110Z-445cfc03` | On | Turn left (deg) | 1.030 | 5.030 | 2.27 | 2.01 | 32.19 | 45.46 |
| `gaze-move-20261219T042110Z-445cfc03` | On | Turn right (deg) | 1.025 | 5.035 | 6.79 | 6.66 | 36.10 | 51.22 |

</details>

# Re-measurements of 2026-12-03 (after the repository clean-up)

The benchmark CLI (`wall_mcore.bench`) and the training loop were restructured on 2026-12-03 (Megatron-LM-style
package layout, eager mode through Megatron-Core's forward-backward schedule). These are the runs that checked the
step times against the paper, with the same protocol as the paper (warm-up 8, 30 timed steps, 2 profiled steps):

* `check_*.json` — first runs of the morning, after a night of idle time and a system sleep: every 256 px
  configuration came out ≈13 % above the paper (e.g. `check_mce_B4` 133.8 ms vs 118.0 ms, `check_mcg_B4`
  119.3 ms vs 105.5 ms) with the same kernel count per step. The 448 px / micro-batch 8 / fp8 point was not
  affected.
* `recheck_*.json` — the same configurations after ~40 min of continuous GPU load: within ≈2 % of the paper
  (`recheck_mcf_B4` 112.4 vs 112.9 ms, `recheck_mcf_B4a4` 319.6 vs 317.7 ms, `recheck_mc_muon_B4` 416.7 vs
  412.5 ms, `recheck_mce_B4a4` 318.6 vs 323.6 ms), except the manual graph, which is bimodal.
* `ab3_*` — the pre-refactor package (`ab3_old_*`) and the current one (`ab3_new_*`) run alternately under the
  same environment, manual graph, micro-batch 4: 115.9 / 115.7, 105.5 / 105.0, 108.2 / 116.6 ms. Both codes
  show the same two levels, so the difference is machine state, not code: `nvidia-smi` sampled next to the runs
  showed the GPU memory clock at 14 GHz for the ≈105 ms runs and at 11 GHz for the ≈116 ms runs.

Nothing here changes a number of the paper; `analysis/` does not read this directory.

| file | phase A median (ms) | min (ms) |
|---|---:|---:|
| `ab3_new_graph_1.json` | 115.7 | 113.9 |
| `ab3_new_graph_2.json` | 105.0 | 103.0 |
| `ab3_new_graph_3.json` | 116.6 | 113.2 |
| `ab3_old_graph_1.json` | 115.9 | 113.7 |
| `ab3_old_graph_2.json` | 105.5 | 102.6 |
| `ab3_old_graph_3.json` | 108.2 | 102.8 |
| `check_mc_muon_B4.json` | 457.1 | 444.8 |
| `check_mce_B4.json` | 133.8 | 126.2 |
| `check_mce_B4_t214.json` | 138.1 | 126.5 |
| `check_mce_B4a4.json` | 366.1 | 346.3 |
| `check_mcf8_448_B8.json` | 273.6 | 265.0 |
| `check_mcf_B4.json` | 128.0 | 124.4 |
| `check_mcf_B4a4.json` | 337.4 | 324.3 |
| `check_mcg_B4.json` | 119.3 | 115.7 |
| `recheck_mc_muon_B4.json` | 416.7 | 409.6 |
| `recheck_mce_B4.json` | 120.5 | 115.0 |
| `recheck_mce_B4_t214.json` | 121.5 | 116.1 |
| `recheck_mce_B4a4.json` | 318.6 | 307.1 |
| `recheck_mcf8_448_B8.json` | 264.0 | 257.4 |
| `recheck_mcf_B4.json` | 112.4 | 110.5 |
| `recheck_mcf_B4a4.json` | 319.6 | 308.8 |
| `recheck_mcg_B4.json` | 115.9 | 113.8 |

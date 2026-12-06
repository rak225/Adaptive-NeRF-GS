# Adaptive NeRF–GS — Experimental Results

Presentation reference | V2 completed experiments and V3 progress | December 2026

## Key findings

- Distributed V2 training achieved 2.61–2.74× speedup on four GPUs across four scenes, with very little change in GS PSNR.
- Disabling periodic opacity reset eliminated the severe temporary 15k reconstruction artifact; final quality changed very little.
- Increasing Gaussian capacity and growth budget improved GS perceptual quality substantially. Lowering the gradient threshold alone did not increase final population.
- Uniform and adaptive sampling produced similar GS results. V2 independent GS outperformed the 30k integrated variants on structural and perceptual metrics; unequal growth budgets confound the comparison.
- Extended 50k training improved V2 reconstruction, but required more compute. V3 introduces shared features and joint losses; full-scale results are not yet available.

## 1. Implementation and experimental setup

V2 combines a hash-encoded NeRF with a Gaussian Splatting branch. GS supplies residual/coverage feedback for ray sampling; NeRF proposes surface points for Gaussian insertion. Uniform uses uniform NeRF ray sampling; adaptive uses a mixture of 40% prioritized and 60% uniform rays. The GS-only control uses the same custom V2 Gaussian implementation without NeRF. V2 is a custom hybrid inspired by NeRF–GS, not an exact reproduction of the paper.

| GPUs | Work distribution |
|---|---|
| 1 | GS and NeRF executed sequentially on one GPU |
| 2 | Rank 0: GS; rank 1: NeRF |
| 4 | Rank 0: GS; ranks 1–3: NeRF with gradient synchronization |

Experiments use NERSC Perlmutter A100 GPUs, Mip-NeRF 360 scenes (Bicycle, Garden, Kitchen, Room), 30k iterations unless noted, and a fixed global NeRF ray budget of 4,096. PSNR and SSIM are higher-is-better; LPIPS is lower-is-better. Training-only time excludes evaluation/checkpoint overhead; training GPU-hours = GPU count × training hours, not official allocation charges or measured utilization.

## 2. Multi-GPU scalability

![Training time and speedup](figures/scalability.png)

**Adaptive V2, original 30k configuration.**

| Scene | 1 GPU (min) | 2 GPUs (min) | 4 GPUs (min) | 4-GPU speedup | 4-GPU efficiency |
|---|---:|---:|---:|---:|---:|
| Bicycle | 65.85 | 46.87 | 24.77 | 2.66× | 66.5% |
| Garden | 67.20 | 47.41 | 25.75 | 2.61× | 65.2% |
| Kitchen | 56.63 | 45.99 | 20.69 | 2.74× | 68.4% |
| Room | 56.27 | 45.80 | 21.00 | 2.68× | 67.0% |

Four GPUs reduce elapsed training time by about 62–64%, but increase aggregate GPU-hours compared with one GPU. Scaling is sublinear: GS remains on one GPU and communication/synchronization and unequal branch workloads may limit speedup. These are plausible bottlenecks, not separately profiled costs.

### GPU utilization and memory

Six completed 5M-capacity Bicycle experiments were monitored using `nvidia-smi` approximately every five seconds. The four-GPU jobs expose four device indices; the GS-only job exposes one. Statistics below include the entire recorded monitoring window (startup, optimization, evaluation and checkpointing), not only training iterations. Utilization is the arithmetic mean of regularly spaced GPU activity samples, not SM occupancy, FLOP efficiency or parallel efficiency. Memory peaks are observed sampled maxima.

![GPU resource comparison](figures/gpu_resource_comparison.png)

| Run | GPUs | Samples/GPU | Mean GPU activity | Highest device memory (GiB) | Mean combined GPU power (W) |
|---|---:|---:|---:|---:|---:|
| Adaptive 1e-4 | 4 | 596 | 91.6% | 8.95 | 686.4 |
| Adaptive 5e-5 | 4 | 585 | 92.2% | 8.95 | 715.6 |
| Adaptive 2.5e-5 | 4 | 582 | 93.2% | 8.95 | 698.7 |
| Uniform 30k | 4 | 582 | 93.1% | 8.95 | 698.3 |
| GS only 30k | 1 | 451 | 89.4% | 7.85 | 233.4 |
| Adaptive 50k | 4 | 949 | 93.9% | 8.95 | 719.6 |

![Adaptive 50k utilization timeline](figures/gpu_50k_timeline.png)

The upper panel shows a trailing 12-sample (~1 minute) rolling mean; the lower panel shows sampled memory without smoothing. Device numbers are the `nvidia-smi` indices, not independently verified rank identities.

| Adaptive 50k device | Mean GPU activity | Peak sampled memory (GiB) | Mean power (W) |
|---|---:|---:|---:|
| GPU 0 | 92.0% | 8.95 | 214.7 |
| GPU 1 | 94.0% | 4.02 | 181.2 |
| GPU 2 | 94.2% | 3.65 | 162.0 |
| GPU 3 | 95.6% | 3.58 | 161.6 |

All four-GPU runs show high average sampled activity (about 92–94% across devices). GPU 0 consistently has the largest memory footprint (~8.95 GiB, 11.2% of the 80 GiB available). This is consistent with the expected GS/NeRF workload asymmetry, but the telemetry alone does not establish device-to-rank mapping or isolate communication overhead. High activity does not imply linear speedup: synchronization, unequal work, memory access and kernel efficiency can still limit throughput. The GS-only run averages 89.4% activity on one GPU.

The original Garden four-GPU Slurm accounting record (job 62528951) reported `gres/gpuutil=396` and `gres/gpumem=14846M`. The normalized utilization counter (396/4 = 99%) is a high-water accounting statistic, not a sustained utilization average, and is not mixed with the sampled means. No time-series telemetry was supplied for the original cross-scene scaling runs or the 5M adaptive 30k baseline.

**Presentation takeaway:** the monitored four-GPU V2 optimization runs maintained high sampled GPU activity while using a modest fraction of device memory. This supports effective device engagement, but does not establish that communication or load imbalance is absent.

## 3. Reconstruction across scenes

Final held-out metrics, original adaptive V2 (4 GPUs) versus teammate's independent 3DGS (1 GPU).

| Scene | Views | V2 GS PSNR | SSIM | LPIPS | V2 NeRF PSNR | SSIM | LPIPS | Teammate GS PSNR | SSIM | LPIPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicycle | 25 | 23.80 | 0.612 | 0.433 | 20.72 | 0.358 | 0.692 | 25.26 | 0.766 | 0.209 |
| Garden | 24 | 25.53 | 0.757 | 0.251 | 22.19 | 0.453 | 0.520 | 27.49 | 0.868 | 0.106 |
| Kitchen | 35 | 31.13 | 0.933 | 0.062 | 24.50 | 0.658 | 0.343 | 32.07 | 0.948 | 0.067 |
| Room | 39 | 31.88 | 0.933 | 0.090 | 27.39 | 0.790 | 0.288 | 32.39 | 0.944 | 0.112 |

V2 GS achieves particularly high PSNR on Kitchen and Room. The teammate's GS has higher PSNR and SSIM on every scene; V2 has lower LPIPS on Kitchen and Room. These are cross-implementation comparisons, not controlled ablations; matching view counts alone does not establish identical view IDs, preprocessing or metric implementation. GS PSNR across GPU counts varies by at most about 0.17 dB per scene in the adaptive runs.

## 4. Opacity reset ablation

![Opacity reset quality curves](figures/bicycle_quality_fixed_views.png)

![15k qualitative comparison](figures/bicycle_visual_15000.png)

At 15k iterations, evaluation occurs immediately after a scheduled opacity reset. V2 caps previously higher opacities at 0.1, producing a translucent bicycle and ghosting. The plotted training loss is recorded before the reset, so it need not show the same spike.

| Iteration | Configuration | GS PSNR | SSIM | LPIPS |
|---|---|---:|---:|---:|
| 15,000 | Reset | 14.540 | 0.3652 | 0.6223 |
| 15,000 | No reset | 23.367 | 0.5704 | 0.4958 |
| 30,000 | Reset | 23.842 | 0.5934 | 0.4628 |
| 30,000 | No reset | 23.852 | 0.5947 | 0.4610 |

At 15k, disabling reset improves PSNR by 8.83 dB and prevents the visual artifact. At 30k the difference is only 0.01 dB. The original run recovers after reset; disabling it mainly improves intermediate stability. Values are from four fixed common test views.

## 5. Gaussian density and computational cost

![Density sweep](figures/bicycle_density_comparison.png)

![Training-only time](figures/density_training_only.png)

| Capacity | Growth budget/event | Final active Gaussians | Training (min) | GS PSNR ~ | SSIM ~ | LPIPS ~ |
|---|---:|---:|---:|---:|---:|---:|
| 1M | 2,048 | 406,530 | 25.40 | 23.85 | 0.595 | 0.461 |
| 1.5M | 4,096 | 735,557 | 26.82 | 23.95 | 0.616 | 0.425 |
| 3M | 8,192 | 1,315,335 | 30.84 | 24.27 | 0.648 | 0.375 |
| 5M | 16,384 | 2,434,522 | 37.83 | 24.39 | 0.684 | 0.311 |

Quality values are approximate readings from the fixed-view density figure. Counts and training times are recorded log values. Final population grew 5.99× while training time grew 1.49×. GS PSNR improved about 0.54 dB, SSIM about 15%, and LPIPS fell about 32.5%. NeRF quality did not improve monotonically. Capacity and growth budget changed together, so this is not an isolated capacity experiment. The supplied older timing plot (36–48 min) uses a different timing basis; it is excluded in favor of consistent training-only times.

## 6. Gradient threshold sweep

![Gradient threshold](figures/01_gradient_sweep.png)

All runs use 5M capacity, 16,384 total growth budget and no opacity reset. Lowering the threshold from 2e-4 to 2.5e-5 (8×) has only a small effect on reconstruction and does not increase the final Gaussian population. The three lower-threshold runs each generated exactly 2,949,120 conventional additions, indicating that conventional growth reached its reserved budget. The threshold is therefore not the binding constraint for conventional densification in these runs. The lowest thresholds also slightly reduce NeRF quality. See the exact final metrics table below.

## 7. Adaptive versus uniform sampling

![Adaptive versus uniform](figures/02_adaptive_vs_uniform.png)

At 5M capacity, both strategies follow nearly identical GS convergence curves. Uniform achieves slightly better final NeRF PSNR, SSIM and LPIPS on all 25 test views; GS differences are negligible (0.013 dB PSNR). There is no demonstrated quality or runtime advantage for adaptive sampling in this configuration. One seed per configuration is insufficient for statistical claims.

## 8. NeRF assistance versus independent GS

![NeRF assistance](figures/03_nerf_assistance.png)

The independent V2 GS control achieves higher final SSIM and lower LPIPS than either integrated 30k run. However, this comparison does not isolate the value of NeRF guidance: V2 reserves 25% of the growth budget whenever positive NeRF candidates exist, and unused reserved slots are not returned to conventional GS.

| Method | NeRF additions | Conventional additions | Pruned | Final active |
|---|---:|---:|---:|---:|
| Adaptive | 229,085 | 2,944,799 | 793,637 | 2,434,522 |
| Uniform | 264,314 | 2,944,782 | 826,287 | 2,437,084 |
| GS only | 0 | 3,923,060 | 914,843 | 3,062,492 |

Only about 23.3% of the nominal 983,040 reserved NeRF slots were used in the adaptive baseline (240 × 4,096). GS-only finished with 25.8% more active Gaussians. NeRF accounted for 7.22% of actual adaptive additions, not 25%. This is a concrete implementation limitation; it does not establish that NeRF assistance is intrinsically ineffective.

## 9. Extended optimization: 30k versus 50k

![Extended training](figures/04_extended_training.png)

Both runs stop growth at 25k. The 50k run starts independently, not from the 30k checkpoint. On all 25 held-out views, GS PSNR rises from 24.587 to 24.932 dB, SSIM from 0.7062 to 0.7325, and LPIPS falls from 0.2859 to 0.2442 (~14.6%). The 50k run also improves NeRF metrics. Additional refinement helps even after growth ends, but the curves show diminishing returns. Training time rises from 37.83 to 65.13 min (~72%). Within the 50k run, the fixed-view curves improve modestly after 30k; differences between independent schedules at 30k should not be attributed solely to extra iterations.

## 10. Exact final optimization results and cost

![Representation and training cost](figures/05_compute_cost.png)

All metrics below are from the full 25-view final evaluation, not the fixed-view curves. All runs use 5M capacity and no opacity reset.

| Configuration | GS PSNR | SSIM | LPIPS | NeRF PSNR | SSIM | LPIPS |
|---|---:|---:|---:|---:|---:|---:|
| Adaptive 2e-4 | 24.587 | 0.7062 | 0.2859 | 20.779 | 0.3606 | 0.6865 |
| Adaptive 1e-4 | 24.624 | 0.7073 | 0.2844 | 20.663 | 0.3553 | 0.6904 |
| Adaptive 5e-5 | 24.650 | 0.7079 | 0.2840 | 20.651 | 0.3548 | 0.6976 |
| Adaptive 2.5e-5 | 24.642 | 0.7079 | 0.2839 | 20.584 | 0.3521 | 0.6971 |
| Uniform 30k | 24.600 | 0.7067 | 0.2861 | 20.872 | 0.3683 | 0.6830 |
| V2 GS only | 24.661 | 0.7195 | 0.2609 | — | — | — |
| Adaptive 50k | 24.932 | 0.7325 | 0.2442 | 21.050 | 0.3768 | 0.6637 |

| Configuration | GPUs | Active Gaussians | Training min | Training GPU-h |
|---|---:|---:|---:|---:|
| Adaptive 2e-4 | 4 | 2,434,522 | 37.83 | 2.522 |
| Adaptive 1e-4 | 4 | 2,426,754 | 38.58 | 2.572 |
| Adaptive 5e-5 | 4 | 2,422,063 | 38.43 | 2.562 |
| Adaptive 2.5e-5 | 4 | 2,409,074 | 38.21 | 2.547 |
| Uniform 30k | 4 | 2,437,084 | 38.14 | 2.542 |
| V2 GS only | 1 | 3,062,492 | 35.19 | 0.587 |
| Adaptive 50k | 4 | 2,474,301 | 65.13 | 4.342 |

The 50k integrated model achieves the best GS quality among these custom V2 runs, but still does not exceed the teammate's reported Bicycle 3DGS metrics (25.257 dB / 0.7657 / 0.2087). Independent V2 GS uses only one GPU, so its training GPU-hours are much lower than integrated runs; it does not produce a NeRF model.

## 11. V3 architecture and current status

V3 introduces independent NeRF pretraining, edge-biased NeRF-derived Gaussian initialization, a shared 16-level hash grid, neural Gaussian attribute decoding, residual feature and position vectors, joint RGB/opacity losses and supplementary NeRF densification (up to 200 points per event). These changes address missing mechanisms in V2. V3 is closer to the published methodology but still contains independent implementation choices and is not a verified reproduction.

The smoke test and intermediate validation completed on one GPU. The latter used 2,000 pretraining steps, 50,000 initial Gaussians and 1,000 joint iterations. It finished with 67,984 Gaussians, 8.58 min pretraining and 4.90 min joint training. Final two-view PSNR was 15.02 dB (GS) and 16.23 dB (NeRF). These are functionality checks, not comparable full-scale quality results. A full-size Bicycle experiment was prepared with one million initial Gaussians, 30k pretraining steps and 30k joint iterations; outcome pending. Distributed V3 is not implemented yet.

## Suggested presentation sequence

1. Motivation and V2 parallel architecture.
2. Scalability figure, GPU resource comparison and cross-scene quality table.
3. Opacity reset qualitative comparison (strong visual finding).
4. Density sweep and training-cost tradeoff.
5. NeRF assistance comparison and unused growth-budget explanation; mention gradient and adaptive sweeps briefly.
6. Extended training results and V3 architectural response.

## Data notes

Current supplied sources: `optimization_summary.csv`, `fixed_view_curves.csv`, `evaluation_curves(1).csv`, `training_curves(1).csv` and supplied figures. Earlier project exports `run_summary.csv` and `summary.csv` support the scalability and teammate cross-scene tables. Density counts/times and growth totals are from the previously supplied terminal logs. The earlier run summary lacks the final Garden uniform 2-GPU NeRF evaluation; it is not used here. A previously supplied Slurm accounting sample (Garden, job 62528951) supports the GPU utilization subsection. The supplied `ngs_gpu_stats.zip` provides six V2 Bicycle monitoring traces and Slurm accounting; derived summaries are included under `data/`. No full-scale V3 results or original cross-scene time-series telemetry are included. All findings are descriptive, not statistical significance claims.

# MGRAF: multi-granularity reliability-aware fusion for in-bed pose estimation

Code for the paper *Multi-granularity reliability-aware fusion for robust in-bed human pose estimation under sensor
degradation and cross-modal inconsistency* (R. Chekhmestruk, submitted to Signal, Image and Video Processing).
RGB, depth and thermal images are fused with joint-level learned weights and an inference-time cross-modal
consistency factor, evaluated on the SLP dataset under sensor degradation and frame substitution.

Per joint *j* and modality *m*, the fusion weight is

```
w_mj(p) ∝ a_m · q_m(p)^α · c_mj^β · exp(γ · g_mj(p))
```

- `a_m`: sensor availability.
- `q_m`: analytic image-quality map.
- `g_mj`: learned per-joint gate.
- `c_mj`: cross-modal consistency, computed from the three unimodal keypoint predictions at inference time,
  without retraining.

The final method, MGRAF (`jf_b1f` in the code), aggregates the consistency over the joints of a frame (median).
In the paper, `jf` is called the base network.

## Data

The SLP dataset (Simultaneously-collected multimodal Lying Pose) is distributed by the Augmented Cognition Lab,
Northeastern University, for non-commercial research. Request access on the
[official SLP page](https://ostadabbas.sites.northeastern.edu/slp-dataset-for-multimodal-in-bed-pose-estimation-3/).
The dataset is not included in this repository.

Expected layout:

```
data/SLP/danaLab/00001/{RGB,IR,depthRaw}/{uncover,cover1,cover2}/...
data/SLP/danaLab/00001/joints_gt_RGB.mat, align_PTr_{RGB,IR,depth}.npy
data/SLP/simLab/...
```

On first use, a preprocessing cache of warped frames is built in `data/SLP_cache` (one set of `.npy` files per
participant).

## Environment

Python 3.13, PyTorch 2.11 with CUDA 12.8 (tested on a single RTX 3060, 12 GB).

```bash
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Quick check without the dataset

`make_fake_slp.py` writes a tiny random dataset with the SLP layout. It only tests that the pipeline runs end to
end; the numbers it produces are meaningless.

```bash
python make_fake_slp.py --root _fake --n 9
python train_eval.py --root _fake --out _fake/results --configs jf --folds 3 --epochs 1 --max-iters 3 \
    --n-subj 9 --input 320x256 --cache _fake/SLP_cache --no-pretrained --workers 0
python sivp_suite.py --root _fake --cache _fake/SLP_cache --models _fake/results --out _fake/results \
    --configs jf --conditions clean,rgb_stale --set uni_mode=heads,beta=1,cons_agg=frame --tag _b1f --workers 0
```

## Reproducing the paper

```bash
bash scripts/reproduce.sh
```

The script lists every training run, degradation suite and analysis in order. It takes several days on one
RTX 3060. All steps are resumable: rerunning the script continues from the last finished epoch and skips
existing result files.

Protocol:
- 3 participant-grouped folds over the 102 danaLab participants; folds are fixed by a seed.
- Fold 0 is exploratory (n = 34); folds 1–2 are confirmatory (n = 68).
- The unit of statistical analysis is the participant: Wilcoxon signed-rank test, Holm correction,
  bootstrap 95% bounds.
- simLab (7 participants) is used only as a descriptive transfer check.

## Files

| File | Purpose |
|---|---|
| `slp_data.py` | SLP loader, registration to the depth frame, preprocessing cache |
| `models.py` | backbone, quality maps, all fusion configurations, `JointFusionNet` with the consistency factor |
| `train_eval.py` | participant-grouped cross-validation: training and frame-level predictions |
| `sivp_suite.py` | test-time degradation suite: clean frames, 21 corruption types and additional substitution scenarios, all three sensors |
| `sivp_analyze.py` | participant-level statistics and summary tables |
| `sivp_seeds.py` | spread over three training seeds |
| `sivp_timing.py` | latency and GPU memory of the inference-time variants |
| `make_fake_slp.py` | synthetic data for a software check only |
| `scripts/reproduce.sh` | full reproduction |
| `figures/` | Figs. 1-3 of the paper and the selection of the example frames (`examples.json`) |
| `paper_results/` | analysis tables and per-participant results behind every number in the paper |

## Configurations

Trained configurations (names as in `models.CONFIGS`):

| Name | Description |
|---|---|
| `rgb`, `depth`, `thermal` | single-modality baselines |
| `early_concat`, `late_average`, `learned_attn` | standard fusion baselines |
| `gated`, `gated_no_q`, `gated_no_drop` | spatial reliability-gated fusion and its ablations (without quality maps / without modality dropout) |
| `attn_mask_drop` | learned spatial gate with a hard availability mask and modality dropout, no quality maps |
| `quality_only` | weights from the analytic quality maps only |
| `jf_shared` | joint-fusion network with weights shared across joints |
| `jf` | joint-level fusion (per-joint weights), the control network |

Inference-time variants of the trained `jf` (passed to `sivp_suite.py --set`, no retraining):

| Tag | Attributes | Description |
|---|---|---|
| `_b1f` | `uni_mode=heads,beta=1,cons_agg=frame` | **final method**: frame-level (median) consistency |
| `_b1` | `uni_mode=heads,beta=1` | per-joint consistency |
| `_hard` | `uni_mode=heads,beta=1,cons_agg=frame,cons_hard=5` | hard exclusion of a modality with S > 5 cm |
| `_b1mean`, `_b1trim`, `_b1max` | `cons_agg=mean / trimmed / max` | aggregation ablations |
| `_med` | `uni_mode=heads,beta=0,fuse_out=median` | coordinate-wise median of the unimodal keypoints |
| `_peak` | `uni_mode=heads,beta=1,rel_mode=peak` | heatmap-peak confidence weighting |

`models.py` also contains configurations that were explored but are not part of the reported results:
counterfactual supervision (`jf_cf*`, `jf_shared_cf`), earlier consistency variants (`jf_uni`, `*_consistency`),
consistency active during training (`jf_cons`, `qc_cons`, `jf_cons_noq`) and two-sensor gated fusion (`gated_rgb_d`,
`gated_rgb_t`, `gated_d_t`).

## Outputs

| Location | Content |
|---|---|
| `results/fast`, `results/sivp`, `results/seeds/s<seed>` | checkpoints `model_<cfg>_fold<k>.pt`, predictions `pred_<cfg>_fold<k>.csv`, suites `suite_<cfg><tag>_fold<k>.csv` |
| `results/sivp/analysis_<set>.md` | summary tables and paired tests (`set` = explore, confirm or all) |
| `results/seeds/analysis_seeds.md` | spread over training seeds |
| `results/sivp/timing_variants.csv` | latency and GPU memory |

`sivp_analyze.py` reads `results/sivp` and `results/fast` by default. Other locations can be set with the
`SIVP_RESULTS` and `SIVP_RESULTS_FAST` environment variables.

## Figures

```bash
python figures/make_fig_overview.py --out Fig1.pdf
python figures/make_fig_conditions.py --table paper_results/analysis_confirm_participants.csv --out Fig3.pdf
python figures/select_examples.py --results results/sivp --out figures/examples.json
python figures/make_fig_qual.py --root data --cache data/SLP_cache --models results/sivp --out Fig2.pdf
```

Fig. 3 needs only `paper_results/`. Fig. 2 needs the SLP data, the trained `jf` checkpoints and a GPU.

## Results of the paper

`paper_results/` contains the outputs of `sivp_analyze.py` (`analysis_<set>.md` and
`analysis_<set>_participants.csv` for `set` = explore, confirm and all), `sivp_seeds.py` (`analysis_seeds.md`) and
`sivp_timing.py` (`timing_variants.csv`). Each participant table has one row per configuration and participant;
the columns `c:<condition>` are per-condition errors in cm. The paper reports the confirmatory set (folds 1-2,
68 participants). No images, frames or model weights are included.

## License

The code is released under the MIT License (see `LICENSE`). The SLP dataset is not covered by this license: it is
available only for non-commercial purposes under the terms of its authors.

## Citation

If you use this code, please cite the paper (reference to be added after publication) and the SLP dataset:

```
Liu S., Huang X., Fu N., Li C., Su Z., Ostadabbas S. Simultaneously-collected multimodal lying pose dataset:
enabling in-bed human pose monitoring. IEEE TPAMI 45(1), 1106-1118 (2023). doi:10.1109/TPAMI.2022.3155712
```

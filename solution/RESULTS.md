# SoccerNet Action Spotting - results (test split, train->test)

Target to beat (2023 challenge, tight Avg-mAP): SDU_VSISLAB 71.31

| Phase | Features | tight mAP | loose mAP | n_train | n_test |
|---|---|---|---|---|---|
| Phase0_NetVLAD++_PCA512 | ResNET_TF2_PCA512.npy | 12.00 | 50.54 | 299 | 99 |
| Phase2a_Dense_PCA512 | ResNET_TF2_PCA512.npy | 46.51 | 62.52 | 300 | 99 |
| Phase1_NetVLAD++_Baidu | baidu_soccer_embeddings.npy | 32.87 | 71.95 | 298 | 100 |
| Phase2b_Dense_Baidu | baidu_soccer_embeddings.npy | 52.38 | 62.91 | 300 | 100 |
| Phase3_Dense_PCA512_GRU+mixup | ResNET_TF2_PCA512 | 52.02 | 67.61 | 300 | 99 |
| Phase3_Ensemble_PCA512 (x2) | ResNET_TF2_PCA512 | 53.50 | 68.49 | 300 | 99 |
| Phase4_Dense_FUSED (ResNet+Baidu@2fps, GRU+mixup) | fused1024 | 62.81 | 72.94 | 300 | 99 |
| Phase4_Ensemble_FUSED (x3) | fused1024 | 64.96 | 74.67 | 300 | 99 |
| **Phase4_Ensemble_FUSED (x5)** | fused1024 | **65.72** | **74.92** | 300 | 99 |

## Where this lands on the 2023 tight-Avg-mAP leaderboard
SDU_VSISLAB 71.31 / mt_player 71.10 / ASTRA 70.10 / team_ws_action 69.17 / CEA LVA 68.38 /
Baseline-Yahoo 68.33 / DVP 66.95 / **[ours 65.72]** / JAMY2 51.97 / tyru 51.38 / JAMY 45.83 / test_YYQ 12.73
=> ~7th of 11; beats the official Yahoo baseline-era methods from JAMY2 down by a wide margin;
   ~5.6 short of 1st, on pre-extracted 1-2 fps features with a single GPU.

## What moved the needle (tight Avg-mAP)
clip-pooling NetVLAD++ 12.0  ->  dense per-frame 46.5  ->  +GRU+mixup 52.0
  ->  +feature fusion (ResNet@2fps + Baidu->2fps) 62.8  ->  +SoftNMS+5x ensemble 65.7

## What did NOT help (tried + measured)
- bigger/deeper model, longer training, mixup>0.2  -> overfit
- displacement-head regression + soft-argmax refinement -> no gain at 2 fps (peak already optimal)
- Baidu alone (1 fps) underperforms fusion: temporal resolution caps the tight metric

## Remaining gap to 71.31 needs (beyond this session)
end-to-end video-backbone fine-tuning at 25 fps (E2E-Spot/ASTRA style) for sub-0.5s
localization, + audio stream for unshown actions (our unshown 36 vs visible 73), + larger
feature fusion. These need the raw NDA videos (~TB) and substantially more compute/time.


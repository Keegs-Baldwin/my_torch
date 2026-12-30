# Model Performance Benchmarks

This document tracks model versions, hyperparameters, and evaluation accuracy across all three Epitech Moulinette evaluation suites:
- **01 - Check/Nothing**: Binary accuracy (`Check` vs `Nothing`)
- **02 - Full**: 3-class accuracy (`Nothing`, `Check`, `Checkmate`)
- **03 - Full + Color**: 5-class accuracy (`Nothing`, `Check White`, `Check Black`, `Checkmate White`, `Checkmate Black`)

## Results Table

| Version | Date | Architecture | Params | Loss | LR | Epochs | Batch | 01 Check/Nothing | 02 Full (3-Class) | 03 Full+Color (5-Class) | Time (ms) | Notes |
| :--- | :---: | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `v0_oct26_initial` | 2026-10-26 | `769 -> 128 -> 3` | 98947 | CategoricalCrossEntropy | 0.05 | 50 | 1 | **61.00%** | **31.87%** | **5.07%** | 73 ms | Initial 3-class network (untrained, commit c66eed6) |
| `v1_nov03_untrained_3class` | 2026-11-03 | `769 -> 128 -> 3` | 98947 | CategoricalCrossEntropy | 0.05 | 50 | 1 | **62.33%** | **32.80%** | **4.60%** | 75 ms | Untrained 3-class baseline (commit 07e5267) |
| `v2_nov03_trained_30k_3class` | 2026-11-03 | `769 -> 128 -> 3` | 98947 | CategoricalCrossEntropy | 0.05 | 50 | 1 | **78.40%** | **62.27%** | **23.20%** | 73 ms | Trained on 30k boards, 3-class online SGD (commit 07e5267) |
| `v3_nov04_untrained_5class` | 2026-11-04 | `769 -> 128 -> 128 -> 5` | 115717 | CategoricalCrossEntropy | 0.05 | 50 | 32 | **65.93%** | **34.20%** | **18.67%** | 81 ms | Untrained 5-class 2-hidden-layer baseline (commit ba09149) |
| `v4_nov04_minibatch_5class` | 2026-11-04 | `769 -> 128 -> 128 -> 5` | 115717 | CategoricalCrossEntropy | 0.05 | 50 | 32 | **74.20%** | **54.93%** | **54.93%** | 81 ms | Trained on 6k boards, 5-class mini-batch SGD (commit ba09149) |
| `v5_current_no_change` | 2026-11-04 | `769 -> 128 -> 128 -> 5` | 115717 | CategoricalCrossEntropy | 0.05 | 50 | 32 | **74.00%** | **55.33%** | **55.33%** | 82 ms | Default 5-class config (lr=0.05, epochs=50, batch=32, no changes) |
| `v6_test1` | 2026-11-04 | `769 -> 128 -> 64 -> 5` | 107141 | CategoricalCrossEntropy | 0.03 | 30 | 16 | **73.33%** | **54.80%** | **54.80%** | 80 ms | Testing new hyperparameters |
| `v7_decay_test` | 2026-11-06 | `769 -> 128 -> 64 -> 5` | 107141 | CategoricalCrossEntropy | 0.03 | 30 | 16 | **73.40%** | **56.00%** | **56.00%** | 80 ms | learning rate decay |
| `v8_momentum_test` | 2026-11-07 | `769 -> 128 -> 64 -> 5` | 107141 | CategoricalCrossEntropy | 0.03 | 30 | 16 | **70.40%** | **54.20%** | **54.00%** | 81 ms | added momentum to the config, momentum = 0.9 |
| `v9_momentum_small_lr_test` | 2026-11-07 | `769 -> 128 -> 64 -> 5` | 107141 | CategoricalCrossEntropy | 0.003 | 30 | 16 | **73.13%** | **56.40%** | **56.40%** | 80 ms | added momentum to the config, momentum = 0.9, lr from 0.03 to 0.003 |
| `v10_adam_test` | 2026-11-07 | `769 -> 128 -> 64 -> 5` | 107141 | CategoricalCrossEntropy | 0.001 | 30 | 16 | **72.00%** | **53.80%** | **53.47%** | 82 ms | adam test |
| `v10_adam_low_epoch_test` | 2026-11-07 | `769 -> 128 -> 64 -> 5` | 107141 | CategoricalCrossEntropy | 0.001 | 10 | 16 | **73.80%** | **56.93%** | **56.80%** | 81 ms | adam test low epoch |
| `v11_big_data` | 2026-11-07 | `769 -> 128 -> 64 -> 5` | 107141 | CategoricalCrossEntropy | 0.001 | 10 | 16 | **88.91%** | **79.23%** | **79.23%** | 1640 ms | Adam, 465k train / 30k test boards |
| `v12_early_stop_big_data` | 2026-11-07 | `769 -> 128 -> 64 -> 5` | 107141 | CategoricalCrossEntropy | 0.001 | 30 | 16 | **88.67%** | **79.12%** | **79.12%** | 1652 ms | Adam + early stopping (patience=3), 465k train / 30k 
    test |
| `v13_tuned` | 2026-11-08 | `769 -> 512 -> 5` | 396805 | CategoricalCrossEntropy | 0.0027 | 30 | 32 | **91.47%** | **82.79%** | **82.79%** | 592 ms | Random search winner: 769-512-5 Sigmoid, Adam lr=0.00268, batch 32 |
| `v14_t18` | 2026-11-08 | `769 -> 768 -> 5` | 595205 | CategoricalCrossEntropy | 0.0007 | 50 | 128 | **91.64%** | **83.22%** | **83.22%** | 1184 ms | tuner finalist trial 18 |
| `v14_t40` | 2026-11-08 | `769 -> 768 -> 5` | 595205 | CategoricalCrossEntropy | 0.0005 | 50 | 128 | **91.44%** | **82.81%** | **82.81%** | 1144 ms | tuner finalist trial 40 |
| `v14_t39` | 2026-11-08 | `769 -> 768 -> 5` | 595205 | CategoricalCrossEntropy | 0.0022 | 45 | 64 | **92.32%** | **84.14%** | **84.14%** | 973 ms | tuner finalist trial 39 |

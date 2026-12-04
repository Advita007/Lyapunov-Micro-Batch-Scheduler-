# Task 1: Honest GPU Timing & Multi-GPU Pipeline Basics

## Step 2 Timing Comparison

* **Wrong (`time.time()` without synchronize):** `9.3226 ms`
* **With `torch.cuda.synchronize()`:** `27.7188 ms`
* **Right (`torch.cuda.Event`):** `26.5573 +/- 0.2897 ms`

---

## Step 10 Top 5 Profiler Operations

```text
-------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------
                                                   Name    Self CPU %      Self CPU   CPU total %     CPU total  CPU time avg     Self CUDA   Self CUDA %    CUDA total  CUDA time avg    # of Calls
-------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------
                                               aten::mm         2.25%       2.843ms         3.35%       4.228ms      39.519us      65.502ms        52.76%      65.502ms     612.169us           107
autograd::engine::evaluate_function: AddmmBackward0         0.51%     645.427us         4.42%       5.591ms     155.319us       0.000us         0.00%      45.307ms       1.259ms            36
                                         AddmmBackward0         0.37%     471.142us         2.92%       3.690ms     102.499us       0.000us         0.00%      43.907ms       1.220ms            36
                                           aten::linear         0.25%     321.138us         9.15%       1.560ms     240.834us       0.000us         0.00%      33.019ms     687.896us            48
                              volta_sgemm_128x64_tn         0.00%       0.000us         0.00%       0.000us       0.000us      31.945ms        25.73%      31.945ms     665.517us            48
-------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------
Self CPU time total: 126.406ms
Self CUDA time total: 124.158ms
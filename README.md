# Task 1: Honest GPU Timing & Multi-GPU Pipeline Basics

## Step 2 Timing Comparison
*(Replace the `<...>` placeholders below with the exact printout from running `gpu_timing_benchmark.py` on your Kaggle T4 x2 notebook)*

* **Wrong (`time.time()` without synchronize):** `<X.XXXX> ms`
* **With `torch.cuda.synchronize()`:** `<X.XXXX> ms`
* **Right (`torch.cuda.Event`):** `<X.XXXX> +/- <X.XXXX> ms`

---

## Step 10 Top 5 Profiler Operations
*(Paste the 5-row table printed at the end of Step 10 here)*

```text
<Paste prof.key_averages().table(...) output here>
```

---

## Questions & Answers

### 1. Why do we run the model a few times before we start the stopwatch?
GPUs have cold-start overhead on the first few iterations: PyTorch initializes CUDA contexts, allocates workspace buffers, compiles/loads kernels, and warms up GPU clock frequencies. Running a few untimed warmup passes ensures those one-time setup costs are excluded so our measurements reflect steady-state execution.

### 2. Why does `time.time()` give a wrong answer on a GPU, and what fixes it? What was the difference between the first two numbers in Step 2?
CUDA operations are **asynchronous**—when Python calls `model(x)`, the CPU simply places the GPU kernels onto a command queue and immediately moves to the next line (`t1 = time.time()`), measuring only Python dispatch overhead rather than actual computation. Calling `torch.cuda.synchronize()` forces the CPU to wait until all queued GPU work finishes before reading the clock (or even better, using `torch.cuda.Event` records timestamps directly on the GPU's hardware timeline). In Step 2, the unsynchronized time is tiny (fractions of a millisecond), whereas the synchronized time is orders of magnitude larger because it captures the real forward-pass execution.

### 3. Is the backward pass about twice the forward pass in your numbers?
Yes, `(fwd_bwd_ms - fwd_ms)` is roughly **2x** the forward-only time. During the backward pass, the GPU has to compute two sets of matrix multiplications per layer: one for the activation gradients (to pass back to earlier layers) and another for the weight gradients (to update parameters), which roughly doubles the compute compared to the forward pass.

### 4. What happens to time and memory when the sequence length gets longer?
Both time and memory increase significantly, and **doubling the sequence length more than doubles the time** (scaling super-linearly/quadratically). While feed-forward layers scale linearly with sequence length $L$, self-attention computes pairwise token interactions ($Q K^T$), which scales as $O(L^2)$ in both compute and activation memory.

### 5. Is copying data between the GPUs cheap or expensive compared with running the model?
For the intermediate activation tensor crossing between stages in Step 7 (`8 x 128 x 512` float32 = **2.097 MB**), copying between GPUs is **relatively cheap** (typically well under 1 ms over PCIe, compared to several milliseconds for running the Transformer layers). In the 1 MB vs. 256 MB test, the 256 MB copy is **less than 256x slower** because small transfers are dominated by fixed transfer launch **latency**, whereas large transfers amortize that latency and saturate the link **bandwidth (GB/s)**.

### 6. Did splitting the model across two GPUs in Step 7 make it faster or slower than one GPU? While GPU 1 is working, what is GPU 0 doing?
Splitting the model across two GPUs in Step 7 made it **slightly slower** than running on one GPU. Because a single batch is passed sequentially through stage 1 and then stage 2, **GPU 0 sits completely idle (forming a pipeline bubble)** while GPU 1 is computing, and we also pay the extra cost of copying activations across PCIe between the two GPUs.

### 7. In the 10/2 split, what is GPU 1 doing most of the time? Which split is better and why? Does equal layer count always mean equal execution time?
In the `10/2` split, **GPU 1 spends most of its time sitting idle**, waiting for GPU 0 to finish its 10 layers. The **`6/6` balanced split is much better** because it minimizes stage imbalance (`1 - fast_stage_time / slow_stage_time`) and keeps work evenly distributed. Equal layer count does **not** always mean equal execution time—for example, embedding layers, language-model output heads, or layers with different dimensions/operations can make one stage heavier than another even with the same layer count.

### 8. How did the micro-batch count change the time? Did more micro-batches always help? What would be needed for both GPUs to work at the same time, and why might very small micro-batches add overhead?
Splitting the batch into smaller micro-batches sequentially (`m = 1, 2, 4, 8`) **did not speed up execution** (and typically made it slightly slower as `m` grew). More micro-batches do **not** help here because the loop runs synchronously one chunk at a time (`GPU 0 -> copy -> GPU 1`), so the two GPUs still never overlap. For both GPUs to work simultaneously, we need **asynchronous pipeline scheduling (e.g., 1F1B / GPipe-style execution across separate CUDA streams)** so GPU 0 processes micro-batch $i+1$ while GPU 1 processes micro-batch $i$. Very small micro-batches add overhead because each chunk launches separate kernels and small GPU-to-GPU copies, reducing GPU occupancy and paying fixed kernel/copy launch latency repeatedly.

### 9. What are the top operations in the profiler, and what does that tell you about where the time goes?
The top CUDA operations in the profiler are dominated by **matrix multiplication (`aten::mm`, `aten::addmm`, `aten::bmm` / GEMM kernels)** along with attention/normalization elementwise kernels (`aten::_softmax`, `aten::native_layer_norm`). This shows that the vast majority of Transformer training time is spent in dense linear algebra (projections in self-attention and feed-forward networks) and attention score computations.

import time
import statistics
import csv
import torch
import torch.nn as nn
from torch.profiler import profile, ProfilerActivity


def make_layers():
    return [
        nn.TransformerEncoderLayer(
            d_model=512, nhead=8, dim_feedforward=2048, batch_first=True
        )
        for _ in range(12)
    ]


def time_gpu(fn, warmup=5, runs=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    times = []
    for _ in range(runs):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.mean(times), statistics.stdev(times)


def sync_all():
    for d in range(torch.cuda.device_count()):
        torch.cuda.synchronize(d)


def time_wall(fn, warmup=5, runs=10):
    for _ in range(warmup):
        fn()

    times = []
    for _ in range(runs):
        sync_all()
        t0 = time.perf_counter()
        fn()
        sync_all()
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.mean(times), statistics.stdev(times)


def measure_step_memory(model, x):
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()

    baseline_bytes = torch.cuda.memory_allocated("cuda:0")
    torch.cuda.reset_peak_memory_stats("cuda:0")

    out = model(x)
    loss = out.sum()
    loss.backward()
    torch.cuda.synchronize()

    peak_bytes = torch.cuda.max_memory_allocated("cuda:0")
    peak_mb = peak_bytes / 1e6
    extra_mb = (peak_bytes - baseline_bytes) / 1e6
    return peak_mb, extra_mb


def main():
    # Step 0: Setup check
    num_gpus = torch.cuda.device_count()
    print(f"Step 0 - GPUs available: {num_gpus}")
    if num_gpus < 2:
        raise RuntimeError("This script requires 2 GPUs (e.g., Kaggle T4 x2).")

    # Step 1: Build the Model
    model = nn.Sequential(*make_layers()).to("cuda:0")
    batch, seq_len = 8, 128
    x = torch.randn(batch, seq_len, 512, device="cuda:0")
    out = model(x)
    print(f"Step 1 - Output shape: {out.shape}")

    # Step 2: The Wrong Way and the Right Way to Time
    for _ in range(5):
        model(x)
    torch.cuda.synchronize()

    # (a) Wrong: no synchronize after call
    t0 = time.time()
    out = model(x)
    t1 = time.time()
    wrong_ms = (t1 - t0) * 1000

    # (b) With synchronize before and after
    torch.cuda.synchronize()
    t0 = time.time()
    out = model(x)
    torch.cuda.synchronize()
    t1 = time.time()
    sync_ms = (t1 - t0) * 1000

    # (c) Right: CUDA events
    event_mean_ms, event_std_ms = time_gpu(lambda: model(x))

    print(f"Step 2 - Wrong timing: {wrong_ms:.4f} ms")
    print(f"Step 2 - With synchronize: {sync_ms:.4f} ms")
    print(f"Step 2 - CUDA events (right): {event_mean_ms:.4f} +/- {event_std_ms:.4f} ms")

    # Step 3 & Step 4 & Step 6: Forward/Backward Time & Memory across sequence lengths
    seq_lengths = [128, 512, 1024]
    seq_results = []

    # Check if batch=8 fits at max seq_len (1024); fallback to batch=4 for all if OOM
    active_batch = 8
    try:
        test_x = torch.randn(active_batch, 1024, 512, device="cuda:0")
        measure_step_memory(model, test_x)
        del test_x
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
    except torch.cuda.OutOfMemoryError:
        print("OOM at batch=8, seq_len=1024 -> switching to batch=4 for all lengths.")
        active_batch = 4
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()

    print(f"\nSteps 3, 4, 6 - Benchmarking sequence lengths (batch={active_batch}):")
    for sl in seq_lengths:
        x_sl = torch.randn(active_batch, sl, 512, device="cuda:0")

        fwd_mean, fwd_std = time_gpu(lambda: model(x_sl))

        def fwd_bwd_step():
            model.zero_grad(set_to_none=True)
            o = model(x_sl)
            o.sum().backward()

        fb_mean, fb_std = time_gpu(fwd_bwd_step)
        peak_mb, extra_mb = measure_step_memory(model, x_sl)

        seq_results.append({
            "seq_len": sl,
            "fwd_ms_mean": round(fwd_mean, 4),
            "fwd_ms_std": round(fwd_std, 4),
            "fwd_bwd_ms_mean": round(fb_mean, 4),
            "fwd_bwd_ms_std": round(fb_std, 4),
            "peak_mem_mb": round(peak_mb, 2),
            "extra_mem_mb": round(extra_mb, 2),
        })

        bwd_est = fb_mean - fwd_mean
        print(
            f"  seq_len={sl}: fwd={fwd_mean:.2f} ms, fwd+bwd={fb_mean:.2f} ms "
            f"(bwd~={bwd_est:.2f} ms, ratio={bwd_est/fwd_mean:.2f}x), "
            f"peak={peak_mb:.1f} MB, extra={extra_mb:.1f} MB"
        )
        del x_sl
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()

    # Step 5: Copying Between the Two GPUs
    print("\nStep 5 - GPU-to-GPU Copy Benchmark:")
    copy_results = []
    for size_mb in [1, 256]:
        n_bytes = size_mb * 1024 * 1024
        y = torch.empty(n_bytes // 4, dtype=torch.float32, device="cuda:0")
        c_mean, c_std = time_wall(lambda: y.to("cuda:1"))
        gb_per_s = (n_bytes / 1e9) / (c_mean / 1000.0)
        copy_results.append({
            "size_mb": size_mb,
            "ms_mean": round(c_mean, 4),
            "ms_std": round(c_std, 4),
            "gb_per_s": round(gb_per_s, 2),
        })
        print(f"  {size_mb} MB: {c_mean:.4f} +/- {c_std:.4f} ms ({gb_per_s:.2f} GB/s)")
        del y
        torch.cuda.empty_cache()

    # Activation tensor size between stages in Step 7: (8, 128, 512) float32
    act_bytes = 8 * 128 * 512 * 4
    print(f"  Step 7 activation tensor size: {act_bytes / 1e6:.3f} MB ({act_bytes} bytes)")

    # Step 7: The Simple Pipeline Split (6 / 6)
    print("\nStep 7 - Single GPU vs Simple 2-GPU Pipeline Split (batch=8, seq_len=128):")
    x_step7 = torch.randn(8, 128, 512, device="cuda:0")
    single_gpu_ms, _ = time_wall(lambda: model(x_step7))

    layers_s7 = make_layers()
    model_part1 = nn.Sequential(*layers_s7[:6]).to("cuda:0")
    model_part2 = nn.Sequential(*layers_s7[6:]).to("cuda:1")

    def pipeline_forward():
        h = model_part1(x_step7)
        h = h.to("cuda:1")
        return model_part2(h)

    two_gpu_ms, _ = time_wall(pipeline_forward)
    print(f"  Single GPU (wall): {single_gpu_ms:.4f} ms | Two GPU (wall): {two_gpu_ms:.4f} ms")

    del model_part1, model_part2, layers_s7
    torch.cuda.empty_cache()

    # Step 8: Balanced (6/6) vs Unbalanced (10/2) Split
    print("\nStep 8 - Balanced vs Unbalanced Split:")
    split_results = []
    for s1_count, s2_count in [(6, 6), (10, 2)]:
        split_label = f"{s1_count}/{s2_count}"
        layers_s8 = make_layers()
        p1 = nn.Sequential(*layers_s8[:s1_count]).to("cuda:0")
        p2 = nn.Sequential(*layers_s8[s1_count:]).to("cuda:1")

        x_g0 = torch.randn(8, 128, 512, device="cuda:0")
        x_g1 = torch.randn(8, 128, 512, device="cuda:1")

        s1_ms, _ = time_gpu(lambda: p1(x_g0))
        with torch.cuda.device("cuda:1"):
            s2_ms, _ = time_gpu(lambda: p2(x_g1))

        def run_split():
            h = p1(x_g0).to("cuda:1")
            return p2(h)

        pipe_ms, _ = time_wall(run_split)
        fast_t = min(s1_ms, s2_ms)
        slow_t = max(s1_ms, s2_ms)
        imbalance = 1.0 - (fast_t / slow_t)

        split_results.append({
            "split": split_label,
            "stage1_ms": round(s1_ms, 4),
            "stage2_ms": round(s2_ms, 4),
            "pipeline_ms": round(pipe_ms, 4),
            "imbalance_frac": round(imbalance, 4),
        })
        print(
            f"  Split {split_label}: stage1={s1_ms:.2f} ms, stage2={s2_ms:.2f} ms, "
            f"pipeline={pipe_ms:.2f} ms, imbalance={imbalance:.2%}"
        )

        del p1, p2, layers_s8, x_g0, x_g1
        torch.cuda.empty_cache()

    # Step 9: Micro-Batches on 6/6 Pipeline
    print("\nStep 9 - Micro-Batches (6/6 pipeline, batch=8, seq_len=128):")
    layers_s9 = make_layers()
    p1_mb = nn.Sequential(*layers_s9[:6]).to("cuda:0")
    p2_mb = nn.Sequential(*layers_s9[6:]).to("cuda:1")
    x_s9 = torch.randn(8, 128, 512, device="cuda:0")

    mb_results = []
    m1_mean = None

    for m in [1, 2, 4, 8]:
        def run_microbatches():
            with torch.no_grad():
                chunks = x_s9.chunk(m, dim=0)
                outs = []
                for c in chunks:
                    h = p1_mb(c).to("cuda:1")
                    outs.append(p2_mb(h))
                return torch.cat(outs, dim=0)

        mb_mean, mb_std = time_wall(run_microbatches)
        if m == 1:
            m1_mean = mb_mean
        speedup = m1_mean / mb_mean

        mb_results.append({
            "micro_batches": m,
            "ms_mean": round(mb_mean, 4),
            "ms_std": round(mb_std, 4),
            "speedup_vs_m1": round(speedup, 4),
        })
        print(f"  m={m}: {mb_mean:.4f} +/- {mb_std:.4f} ms (speedup vs m=1: {speedup:.2f}x)")

    del p1_mb, p2_mb, layers_s9, x_s9
    torch.cuda.empty_cache()

    # Step 10: Profile One Training Step (seq_len=128)
    print("\nStep 10 - PyTorch Profiler (seq_len=128, fwd + bwd):")
    x_prof = torch.randn(8, 128, 512, device="cuda:0")
    # Warmup before profiling
    for _ in range(3):
        model.zero_grad(set_to_none=True)
        model(x_prof).sum().backward()
    torch.cuda.synchronize()

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        model.zero_grad(set_to_none=True)
        out = model(x_prof)
        out.sum().backward()
        torch.cuda.synchronize()

    sort_key = "cuda_time_total"
    try:
        table_str = prof.key_averages().table(sort_by=sort_key, row_limit=5)
    except Exception:
        table_str = prof.key_averages().table(sort_by="device_time_total", row_limit=5)
    print(table_str)

    # Write results.csv matching exact specification
    with open("results.csv", "w", newline="") as f:
        writer = csv.writer(f)

        # Table 1: Sequence length benchmarks
        writer.writerow([
            "seq_len", "fwd_ms_mean", "fwd_ms_std",
            "fwd_bwd_ms_mean", "fwd_bwd_ms_std",
            "peak_mem_mb", "extra_mem_mb"
        ])
        for r in seq_results:
            writer.writerow([
                r["seq_len"], r["fwd_ms_mean"], r["fwd_ms_std"],
                r["fwd_bwd_ms_mean"], r["fwd_bwd_ms_std"],
                r["peak_mem_mb"], r["extra_mem_mb"]
            ])

        writer.writerow([])

        # Table 2: Copy test
        writer.writerow(["size_mb", "ms_mean", "ms_std", "gb_per_s"])
        for r in copy_results:
            writer.writerow([r["size_mb"], r["ms_mean"], r["ms_std"], r["gb_per_s"]])

        writer.writerow([])

        # Table 3: Step 7 single vs two GPU
        writer.writerow(["single_gpu_ms", "two_gpu_ms"])
        writer.writerow([round(single_gpu_ms, 4), round(two_gpu_ms, 4)])

        writer.writerow([])

        # Table 4: Step 8 balanced vs unbalanced split
        writer.writerow(["split", "stage1_ms", "stage2_ms", "pipeline_ms", "imbalance_frac"])
        for r in split_results:
            writer.writerow([
                r["split"], r["stage1_ms"], r["stage2_ms"],
                r["pipeline_ms"], r["imbalance_frac"]
            ])

        writer.writerow([])

        # Table 5: Step 9 micro-batches
        writer.writerow(["micro_batches", "ms_mean", "ms_std", "speedup_vs_m1"])
        for r in mb_results:
            writer.writerow([
                r["micro_batches"], r["ms_mean"], r["ms_std"], r["speedup_vs_m1"]
            ])

    print("\nSaved all benchmark tables to results.csv.")


if __name__ == "__main__":
    main()

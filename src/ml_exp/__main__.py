"""Quick non-W&B speed comparison of ParallelRNN_Leaky_Tanh vs. SeqRNN_Leaky_Tanh."""

import time

import torch

from .data import Dataset
from .experiments.pararnn_vs_seqrnn import MODELS, model_loss, warmup_model
from .experiments.pararnn_vs_seqrnn import main as pararnn_vs_seqrnn_main
from .experiments.transformer_vs_rnn import (
    format_duration,
    sample_batch,
    set_seed,
    synchronize,
)

CONFIG = {
    "state_size": 512,
    "hidden_size": 256,
    "vocab_embedding_size": 192,
    "layer_count": 12,
    "batch_size": 32,
    "block_size": 256,
    "learning_rate": 1e-4,
    "dropout": 0.2,
    "weight_decay": 0.01,
    "seed": 1337,
    "warmup_steps": 5,
    "epochs": 5000,
    "log_interval": 100,
    "data_source": "./data/data.txt",
    "train_fraction": 0.9,
}


def benchmark_model(name, model_cls, dataset, device, config):
    set_seed(config["seed"])
    generator = torch.Generator().manual_seed(config["seed"])
    tokens_per_step = config["batch_size"] * config["block_size"]
    epochs = config["epochs"]
    warmup_steps = config["warmup_steps"]

    if device.type == "cuda":
        torch.cuda.empty_cache()

    model = model_cls(
        config["state_size"],
        dataset.vocab_size,
        layer_count=config["layer_count"],
        hidden_size=config["hidden_size"],
        vocab_embedding_size=config["vocab_embedding_size"],
        dropout_p=config["dropout"],
    ).to(device)

    param_count = model.count_parameters()["total"]
    print(
        f"\n=== {name} ({model_cls.__name__}) | params={param_count:,} | "
        f"batch={config['batch_size']} block={config['block_size']} | "
        f"warmup={warmup_steps} epochs={epochs:,} on {device} ==="
    )

    warmup_seconds = warmup_model(model, dataset, config, device)
    if warmup_steps > 0:
        print(
            f"[{name}] warmup finished ({warmup_steps} steps in {warmup_seconds:.2f}s)"
        )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    model.train()

    synchronize(device)
    start = time.perf_counter()
    last_loss = float("nan")

    for step in range(1, epochs + 1):
        x, y = sample_batch(
            dataset, "train", config, generator, device, tokens_per_step
        )
        optimizer.zero_grad(set_to_none=True)
        loss = model_loss(model, x, y)
        loss.backward()
        optimizer.step()

        if step % config["log_interval"] == 0 or step == epochs:
            synchronize(device)
            elapsed = time.perf_counter() - start
            eta = elapsed / step * (epochs - step)
            ms_per_step = 1000.0 * elapsed / step
            tok_per_sec = (step * tokens_per_step) / elapsed
            last_loss = loss.item()
            print(
                f"[{name}] {step:>5d}/{epochs} | "
                f"loss {last_loss:.4f} | "
                f"elapsed {format_duration(elapsed)} ({elapsed:.2f}s) | "
                f"{ms_per_step:.2f} ms/step | "
                f"{tok_per_sec:,.0f} tok/s | "
                f"ETA {format_duration(eta)}"
            )

    synchronize(device)
    total_seconds = time.perf_counter() - start
    peak_gpu_mib = (
        torch.cuda.max_memory_allocated(device) / (1024**2)
        if device.type == "cuda"
        else None
    )
    return {
        "name": name,
        "total_seconds": total_seconds,
        "ms_per_step": 1000.0 * total_seconds / epochs,
        "tok_per_sec": (epochs * tokens_per_step) / total_seconds,
        "final_loss": last_loss,
        "peak_gpu_mib": peak_gpu_mib,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = Dataset(
        CONFIG["data_source"], train=CONFIG["train_fraction"], device="cpu"
    )

    results = {}
    for name, model_cls in MODELS.items():
        results[name] = benchmark_model(name, model_cls, dataset, device, CONFIG)

    print("\n=== Summary ===")
    for name, r in results.items():
        gpu_str = (
            f" | peak_gpu={r['peak_gpu_mib']:.1f} MiB"
            if r["peak_gpu_mib"] is not None
            else ""
        )
        print(
            f"{name:>8s}: {r['total_seconds']:.2f}s ({format_duration(r['total_seconds'])}) | "
            f"{r['ms_per_step']:.2f} ms/step | "
            f"{r['tok_per_sec']:,.0f} tok/s | "
            f"loss={r['final_loss']:.4f}{gpu_str}"
        )
    speedup = results["seqrnn"]["total_seconds"] / results["pararnn"]["total_seconds"]
    print(f"Speedup (seqrnn / pararnn): {speedup:.2f}x")


if __name__ == "__main__":
    # main()
    pararnn_vs_seqrnn_main()

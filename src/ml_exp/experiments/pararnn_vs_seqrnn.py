"""Parallel vs. sequential leaky-tanh RNN sweep and training functions."""

import json
import math
import platform
import time
from datetime import datetime
from pathlib import Path

import torch

import wandb

from ..data import Dataset
from ..pararnn_impl.pararnn import ParallelRNN_Leaky_Tanh, SeqRNN_Leaky_Tanh
from .transformer_vs_rnn import (
    format_duration,
    memory_usage,
    sample_batch,
    set_seed,
    synchronize,
    validation_prompts,
)

MODELS = {
    "pararnn": ParallelRNN_Leaky_Tanh,
    "seqrnn": SeqRNN_Leaky_Tanh,
}

DEFAULT_CONFIG = {
    "arch": "pararnn",
    "state_size": 128,
    "hidden_size": 128,
    "vocab_embedding_size": 128,
    "layer_count": 6,
    "batch_size": 16,
    "block_size": 128,
    "learning_rate": 1e-4,
    "dropout": 0.1,
    "weight_decay": 0.01,
    "seed": 1337,
    # Untimed steps before training to warm up CUDA/ROCm kernels and PyTorch's
    # caching memory allocator without mutating initial weights or RNG state.
    "warmup_steps": 5,
    "compile_pararnn": True,
    # Tokens = optimizer_steps * batch_size * block_size.
    # Reference budget: 10,000 * 16 * 48 = 7,680,000 predicted tokens.
    "training_tokens": 10_000 * 16 * 48,
    "eval_every_tokens": 200 * 16 * 48,
    "eval_tokens_per_split": 16 * 16 * 48,
    # New tokens per validation prompt; excluded from the training-token budget.
    "pretrain_generation_tokens": 100,
    "posttrain_generation_tokens": 1000,
    "memory_log_interval": 10,
    "train_fraction": 0.9,
    "data_source": "./data/data.txt",
    "device": "auto",
    "output_dir": "./data/training_log",
}

EVAL_SEED_OFFSET = 100_000
GENERATION_SEED_OFFSET = 200_000
WARMUP_SEED_OFFSET = 300_000


def build_model(config, vocab_size):
    """Instantiate the parallel or sequential leaky-tanh RNN with matched shapes."""
    arch = config["arch"]
    if arch not in MODELS:
        raise ValueError(f"arch must be one of {tuple(MODELS)}, got {arch!r}")

    model = MODELS[arch](
        config["state_size"],
        vocab_size,
        layer_count=config["layer_count"],
        hidden_size=config["hidden_size"],
        vocab_embedding_size=config["vocab_embedding_size"],
        dropout_p=config["dropout"],
    )
    actual = model.count_parameters()["total"]
    return model, {
        "parameter_count": actual,
        "state_size": config["state_size"],
        "hidden_size": config["hidden_size"],
        "vocab_embedding_size": config["vocab_embedding_size"],
        "layer_count": config["layer_count"],
        "dropout": config["dropout"],
    }


def model_loss(model, x, y):
    # Independent random windows: reset state every batch in train AND eval.
    state = model.newstate(x.size(0), device=x.device)
    _, _, loss = model(x, state, y)
    return loss


def warmup_model(model, dataset, config, device):
    """Warm up PyTorch's caching allocator and kernels without mutating weights."""
    warmup_steps = config.get("warmup_steps", 0)
    if warmup_steps <= 0:
        return 0.0

    was_training = model.training
    cuda_devices = (
        [device.index if device.index is not None else torch.cuda.current_device()]
        if device.type == "cuda"
        else []
    )
    # Keep the weight snapshot on CPU so it does not inflate GPU memory usage.
    initial_state = {
        key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()
    }
    warmup_optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    warmup_generator = torch.Generator().manual_seed(
        config["seed"] + WARMUP_SEED_OFFSET
    )
    tokens_per_step = config["batch_size"] * config["block_size"]

    model.train()
    synchronize(device)
    start = time.perf_counter()
    try:
        with torch.random.fork_rng(devices=cuda_devices):
            for _ in range(warmup_steps):
                x, y = sample_batch(
                    dataset, "train", config, warmup_generator, device, tokens_per_step
                )
                warmup_optimizer.zero_grad(set_to_none=True)
                loss = model_loss(model, x, y)
                loss.backward()
                warmup_optimizer.step()
        synchronize(device)
        warmup_seconds = time.perf_counter() - start
    finally:
        # Restore exact initial weights and clear grads without calling
        # empty_cache(), so freed blocks stay warm in PyTorch's allocator cache.
        model.load_state_dict(initial_state)
        model.zero_grad(set_to_none=True)
        model.train(was_training)
        del initial_state, warmup_optimizer

    return warmup_seconds


@torch.no_grad()
def generate_eval_outputs(model, dataset, prompts, max_new_tokens, seed):
    """Return continuations only; preserve model mode and training RNG states."""
    device = next(model.parameters()).device
    cuda_devices = (
        [device.index if device.index is not None else torch.cuda.current_device()]
        if device.type == "cuda"
        else []
    )
    was_training = model.training
    model.eval()
    outputs = []
    try:
        # Reuse each prompt's seed before/after training and restore the original
        # CPU/GPU RNG states, so generation cannot perturb training.
        with torch.random.fork_rng(devices=cuda_devices):
            for index, prompt in enumerate(prompts):
                # Prompt seeds do not depend on how many tokens the previous
                # prompt generated (100 before training versus 1,000 after).
                torch.random.default_generator.manual_seed(seed + index)
                if device.type == "cuda":
                    with torch.cuda.device(device):
                        torch.cuda.manual_seed(seed + index)
                idx = prompt.unsqueeze(0).to(device)
                state = model.newstate(1, device=device)
                continuation, _ = model.generate(idx, state, max_new_tokens)
                outputs.append(
                    {
                        "prompt": dataset.decode(prompt.tolist()),
                        "generation": dataset.decode(continuation[0].cpu().tolist()),
                        "new_tokens": continuation.size(1),
                    }
                )
    finally:
        model.train(was_training)
    return outputs


@torch.no_grad()
def estimate_loss(model, dataset, config, device):
    """Fixed token budgets per split; repeat identical evaluation samples."""
    was_training = model.training
    model.eval()
    synchronize(device)
    evaluation_start = time.perf_counter()
    metrics = {}
    try:
        for index, split in enumerate(("train", "val")):
            generator = torch.Generator().manual_seed(
                config["seed"] + EVAL_SEED_OFFSET + index
            )
            remaining = config["eval_tokens_per_split"]
            weighted_loss = forward_seconds = 0.0
            batches = 0
            while remaining:
                tokens = min(remaining, config["batch_size"] * config["block_size"])
                x, y = sample_batch(dataset, split, config, generator, device, tokens)
                # Exclude batch construction/transfers; include RNN zero-state
                # allocation and the forward/loss call. Synchronize GPU kernels
                # so latency measures completion, not just kernel submission.
                synchronize(device)
                forward_start = time.perf_counter()
                loss = model_loss(model, x, y)
                synchronize(device)
                forward_seconds += time.perf_counter() - forward_start
                weighted_loss += loss.item() * tokens
                remaining -= tokens
                batches += 1
            metrics[f"{split}_loss"] = weighted_loss / config["eval_tokens_per_split"]
            metrics[f"eval_latency/{split}_forward_ms_per_batch"] = (
                1000 * forward_seconds / batches
            )
            metrics[f"eval_latency/{split}_forward_us_per_token"] = (
                1e6 * forward_seconds / config["eval_tokens_per_split"]
            )
            metrics[f"eval_latency/{split}_batches"] = batches
    finally:
        model.train(was_training)
    metrics["eval_latency/total_seconds"] = time.perf_counter() - evaluation_start
    return metrics


def train(run):
    config = dict(run.config)
    for key in (
        "state_size",
        "hidden_size",
        "vocab_embedding_size",
        "layer_count",
        "batch_size",
        "block_size",
        "training_tokens",
        "eval_every_tokens",
        "eval_tokens_per_split",
        "memory_log_interval",
        "pretrain_generation_tokens",
        "posttrain_generation_tokens",
    ):
        if (
            isinstance(config[key], bool)
            or not isinstance(config[key], int)
            or config[key] < 1
        ):
            raise ValueError(f"{key} must be a positive integer")
    if isinstance(config["seed"], bool) or not isinstance(config["seed"], int):
        raise ValueError("seed must be an integer")
    warmup_steps = config.get("warmup_steps", 0)
    if (
        isinstance(warmup_steps, bool)
        or not isinstance(warmup_steps, int)
        or warmup_steps < 0
    ):
        raise ValueError("warmup_steps must be a nonnegative integer")
    compile_pararnn = config.get("compile_pararnn", True)
    if not isinstance(compile_pararnn, bool):
        raise ValueError("compile_pararnn must be a boolean")
    should_compile = config["arch"] == "pararnn" and compile_pararnn
    if not 0 <= config["dropout"] < 1 or not 0 < config["train_fraction"] < 1:
        raise ValueError("dropout must be in [0, 1) and train_fraction in (0, 1)")
    if config["learning_rate"] <= 0:
        raise ValueError("learning_rate must be positive")
    if config["weight_decay"] < 0:
        raise ValueError("weight_decay must be nonnegative")

    device_name = config["device"]
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("This experiment supports CPU and CUDA/ROCm devices")
    set_seed(config["seed"])

    # Keep the corpus on CPU for both architectures; only batches go to GPU.
    dataset = Dataset(
        config["data_source"], train=config["train_fraction"], device="cpu"
    )
    if min(len(dataset.train_data), len(dataset.val_data)) <= config["block_size"]:
        raise ValueError("Both dataset splits must contain more than block_size tokens")
    prompts = validation_prompts(dataset, config["block_size"])

    tokens_per_step = config["batch_size"] * config["block_size"]
    # PREDICTED TOKENS = steps * batch_size * block_size.
    # Inverse: steps = ceil(training_tokens / (batch_size * block_size)).
    # Mask the final batch's extra targets if the inverse is not an integer.
    step_count = (config["training_tokens"] + tokens_per_step - 1) // tokens_per_step
    model, metadata = build_model(config, dataset.vocab_size)
    metadata.update(
        {
            "resolved_device": str(device),
            "device_name": (
                torch.cuda.get_device_name(device)
                if device.type == "cuda"
                else platform.processor() or platform.machine()
            ),
            "dtype": "torch.float32",
            "optimizer": "AdamW",
            "compiled": should_compile,
            "vocab_size": dataset.vocab_size,
            "step_count": step_count,
            "tokens_per_step": tokens_per_step,
            "effective_corpus_epochs": config["training_tokens"]
            / len(dataset.train_data),
            "generation_prompts": [
                dataset.decode(prompt.tolist()) for prompt in prompts
            ],
        }
    )
    run.config.update(metadata)
    summary = dict(metadata)

    def update_summary(values):
        summary.update(values)
        run.summary.update(values)

    update_summary(metadata)
    run.define_metric("*", step_metric="tokens_seen")
    run.define_metric("memory/*", step_metric="elapsed_seconds", summary="max")
    run.define_metric(
        "eval_latency/*", step_metric="tokens_seen", summary="mean,max,last"
    )

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    run_directory = Path(config["output_dir"]) / (
        f"{timestamp}_{run.id}_{config['arch']}"
        f"_state-{config['state_size']}_hidden-{config['hidden_size']}"
        f"_block-{config['block_size']}_seed-{config['seed']}"
    )
    run_directory.mkdir(parents=True, exist_ok=False)
    (run_directory / "config.json").write_text(
        json.dumps(dict(run.config), indent=2) + "\n"
    )
    print(
        f"{config['arch']} state={config['state_size']} hidden={config['hidden_size']} "
        f"layers={config['layer_count']} block={config['block_size']} "
        f"parameters={metadata['parameter_count']:,} "
        f"steps={step_count:,} warmup={warmup_steps} compiled={should_compile} "
        f"tokens={config['training_tokens']:,} on {device}"
    )
    print(f"Saving metrics to {run_directory}")

    if device.type == "cuda":
        torch.cuda.empty_cache()
    model = model.to(device)
    if should_compile:
        model = torch.compile(model)
    warmup_seconds = warmup_model(model, dataset, config, device)
    update_summary({"warmup_seconds": warmup_seconds})
    if warmup_steps > 0:
        print(f"Warmup finished ({warmup_steps} steps in {warmup_seconds:.2f}s)")
    if device.type == "cuda":
        # Reset after warmup (without empty_cache) so peaks cover training & eval
        # on the already-warmed caching allocator.
        torch.cuda.reset_peak_memory_stats(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    generator = torch.Generator().manual_seed(config["seed"])
    best_train_loss = best_val_loss = float("inf")
    best_step = best_tokens = tokens_seen = 0
    completed_steps = 0
    training_seconds = evaluation_seconds = 0.0
    next_eval_tokens = config["eval_every_tokens"]
    synchronize(device)
    loop_start = time.perf_counter()
    metrics_path = run_directory / "metrics.jsonl"

    def log(metrics):
        record = {
            "tokens_seen": tokens_seen,
            "elapsed_seconds": time.perf_counter() - loop_start,
            **metrics,
            **memory_usage(device),
        }
        run.log(record)
        with metrics_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")
        # Explicit, discoverable maxima as well as W&B's memory/* max summaries.
        peaks = {}
        for name in ("cpu_peak_rss", "gpu_peak_allocated", "gpu_peak_reserved"):
            key = f"memory/{name}_mib"
            if key in record:
                peaks[f"max_{name}_mib"] = record[key]
        update_summary(peaks)

    def log_generations(stage, max_new_tokens):
        synchronize(device)
        start = time.perf_counter()
        outputs = generate_eval_outputs(
            model,
            dataset,
            prompts,
            max_new_tokens,
            seed=config["seed"] + GENERATION_SEED_OFFSET,
        )
        synchronize(device)
        seconds = time.perf_counter() - start
        total_new_tokens = sum(o["new_tokens"] for o in outputs)
        tokens_per_second = total_new_tokens / seconds if seconds > 0 else 0.0
        (run_directory / f"{stage}_generations.json").write_text(
            json.dumps(outputs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        run.log(
            {
                "tokens_seen": tokens_seen,
                f"{stage}_generations": wandb.Table(
                    columns=["prompt", "generation", "new_tokens"],
                    data=[
                        [o["prompt"], o["generation"], o["new_tokens"]] for o in outputs
                    ],
                ),
            }
        )
        update_summary(
            {
                f"{stage}_generation_seconds": seconds,
                f"{stage}_generation_tokens_per_second": tokens_per_second,
            }
        )
        log(
            {
                "training_step": completed_steps,
                f"generation/{stage}_seconds": seconds,
                f"generation/{stage}_tokens_per_second": tokens_per_second,
            }
        )
        print(
            f"{stage} generation: {total_new_tokens} tokens in {seconds:.2f}s "
            f"({tokens_per_second:.1f} tok/s)"
        )
        for output in outputs:
            print(
                f"{stage} prompt: {output['prompt']}\nGeneration: {output['generation']}"
            )

    log({"training_step": 0})
    log_generations("pretrain", config["pretrain_generation_tokens"])
    model.train()
    interval_loss_sum = torch.zeros((), device=device)
    interval_steps = interval_tokens = 0
    training_start = time.perf_counter()
    interval_start = time.perf_counter()
    try:
        for step in range(1, step_count + 1):
            batch_tokens = min(tokens_per_step, config["training_tokens"] - tokens_seen)
            x, y = sample_batch(
                dataset, "train", config, generator, device, batch_tokens
            )
            optimizer.zero_grad(set_to_none=True)
            loss = model_loss(model, x, y)
            loss.backward()
            optimizer.step()
            interval_loss_sum.add_(loss.detach() * batch_tokens)
            interval_steps += 1
            interval_tokens += batch_tokens
            tokens_seen += batch_tokens
            completed_steps = step
            should_evaluate = tokens_seen >= next_eval_tokens or step == step_count
            if step % config["memory_log_interval"] == 0 or should_evaluate:
                synchronize(device)
                interval_seconds = time.perf_counter() - interval_start
                training_seconds += interval_seconds
                metrics = {
                    "training_step": step,
                    "batch_train_loss": loss.item(),
                    "mean_training_loss": interval_loss_sum.item() / interval_tokens,
                    "milliseconds_per_step": 1000 * interval_seconds / interval_steps,
                    "training_tokens_per_second": interval_tokens / interval_seconds,
                    "training_seconds": training_seconds,
                }
                if should_evaluate:
                    optimizer.zero_grad(set_to_none=True)
                    losses = estimate_loss(model, dataset, config, device)
                    if not all(
                        math.isfinite(losses[key]) for key in ("train_loss", "val_loss")
                    ):
                        raise RuntimeError("Non-finite evaluation loss")
                    metrics.update(losses)
                    evaluation_seconds += losses["eval_latency/total_seconds"]
                    best_train_loss = min(best_train_loss, losses["train_loss"])
                    if losses["val_loss"] < best_val_loss:
                        best_val_loss = losses["val_loss"]
                        best_step, best_tokens = step, tokens_seen
                    update_summary(
                        {
                            "best_train_loss": best_train_loss,
                            "best_val_loss": best_val_loss,
                            "best_step": best_step,
                            "best_tokens_seen": best_tokens,
                            "last_train_loss": losses["train_loss"],
                            "last_val_loss": losses["val_loss"],
                            "final_train_loss": losses["train_loss"],
                            "final_val_loss": losses["val_loss"],
                        }
                    )
                    metrics.update(
                        best_train_loss=best_train_loss, best_val_loss=best_val_loss
                    )
                    next_eval_tokens = (
                        tokens_seen // config["eval_every_tokens"] + 1
                    ) * config["eval_every_tokens"]
                    elapsed = time.perf_counter() - training_start
                    eta = (
                        elapsed
                        / tokens_seen
                        * (config["training_tokens"] - tokens_seen)
                    )
                    metrics["eta_seconds"] = eta
                    print(
                        f"step {step}/{step_count}, tokens {tokens_seen:,}: "
                        f"train {losses['train_loss']:.4f}, val {losses['val_loss']:.4f}, "
                        f"train {metrics['training_tokens_per_second']:.0f} tok/s, "
                        f"eval {losses['eval_latency/total_seconds']:.3f}s, "
                        f"val forward {losses['eval_latency/val_forward_ms_per_batch']:.2f}ms/batch, "
                        f"ETA {format_duration(eta)}"
                    )
                metrics["wall_tokens_per_second"] = tokens_seen / (
                    time.perf_counter() - training_start
                )
                log(metrics)
                interval_loss_sum.zero_()
                interval_steps = interval_tokens = 0
                # Exclude evaluation and log overhead from training throughput.
                interval_start = time.perf_counter()
        log_generations("posttrain", config["posttrain_generation_tokens"])
    finally:
        log(
            {
                "training_step": completed_steps,
                "training_seconds": training_seconds,
                "evaluation_seconds": evaluation_seconds,
            }
        )
        update_summary(
            {
                "tokens_seen": tokens_seen,
                "completed_steps": completed_steps,
                "training_seconds": training_seconds,
                "evaluation_seconds": evaluation_seconds,
                "elapsed_seconds": time.perf_counter() - loop_start,
            }
        )
        (run_directory / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )


def main():
    # W&B's sweep agent supplies YAML parameter values through run.config.
    # Defaults also allow a standalone/offline run with python -m ml_exp.
    with wandb.init(
        project="ml-exp",
        group="pararnn-vs-seqrnn",
        job_type="train",
        config=DEFAULT_CONFIG,
    ) as run:
        train(run)


if __name__ == "__main__":
    main()

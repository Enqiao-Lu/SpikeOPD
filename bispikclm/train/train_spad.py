from __future__ import annotations

import argparse
import json
import math
import os
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 compatibility
    import tomli as tomllib

import torch
from torch import nn
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

from bispikclm.data.fineweb import build_fineweb_dataloader, repeat_batches
from bispikclm.distill.spad import (
    SpADConfig,
    SpADProjector,
    compute_multilevel_distillation,
)
from bispikclm.models import BiSpikConfig, BiSpikForCausalLM

PAPER_CONTRACT_VERSION = "aaai2027.2-eq1-rate-standard-mse"


@dataclass(slots=True)
class TrainingConfig:
    teacher_model: str = "facebook/opt-125m"
    output_dir: str = "output/bispikclm-opt125m-spad"
    learning_rate: float = 5e-4
    batch_size: int = 16
    gradient_accumulation_steps: int = 16
    max_steps: int = 4000
    scheduler_max_steps: int | None = None
    target_tokens: int | None = None
    warmup_ratio: float = 0.2
    gradient_clip: float = 0.7
    sequence_length: int = 2048
    time_steps: int = 4
    num_workers: int = 0
    checkpoint_interval: int = 1000
    precision: str = "bf16"


@dataclass(slots=True)
class DataConfig:
    dataset_name: str = "HuggingFaceFW/fineweb"
    dataset_config: str = "sample-10BT"
    split: str = "train"


@dataclass(slots=True)
class ExperimentConfig:
    model: BiSpikConfig
    distillation: SpADConfig
    training: TrainingConfig
    data: DataConfig


def _section(raw: dict[str, object], name: str) -> dict[str, object]:
    value = raw.get(name, {})
    if not isinstance(value, dict):
        raise TypeError(f"[{name}] must be a TOML table")
    return value


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    model = BiSpikConfig(**_section(raw, "model"))
    distillation = SpADConfig(**_section(raw, "distillation"))
    training = TrainingConfig(**_section(raw, "training"))
    data = DataConfig(**_section(raw, "data"))
    if (
        min(
            training.max_steps,
            training.batch_size,
            training.gradient_accumulation_steps,
            training.checkpoint_interval,
            training.sequence_length,
        )
        <= 0
    ):
        raise ValueError("training dimensions and checkpoint_interval must be positive")
    if model.num_steps != training.time_steps:
        raise ValueError("model.num_steps must equal training.time_steps")
    if model.teacher_model_id != training.teacher_model:
        raise ValueError("model.teacher_model_id must equal training.teacher_model")
    return ExperimentConfig(model=model, distillation=distillation, training=training, data=data)


def resolve_max_steps(train_config: TrainingConfig, world_size: int = 1) -> int:
    if train_config.target_tokens is None:
        return train_config.max_steps
    tokens_per_step = (
        train_config.batch_size
        * train_config.gradient_accumulation_steps
        * train_config.sequence_length
        * max(world_size, 1)
    )
    return max(1, math.ceil(train_config.target_tokens / tokens_per_step))


def resolve_scheduler_steps(train_config: TrainingConfig, world_size: int = 1) -> int:
    if train_config.scheduler_max_steps is not None:
        return max(1, train_config.scheduler_max_steps)
    return resolve_max_steps(train_config, world_size)


def load_teacher(model_name: str, device: torch.device) -> nn.Module:
    teacher = AutoModelForCausalLM.from_pretrained(model_name, attn_implementation="eager")
    return teacher.to(device).eval().requires_grad_(False)


def build_student_config_from_teacher_config(
    teacher_config,
    train_config: TrainingConfig,
    model_config: BiSpikConfig | None = None,
) -> BiSpikConfig:
    return replace(
        model_config or BiSpikConfig(),
        vocab_size=teacher_config.vocab_size,
        hidden_size=teacher_config.hidden_size,
        intermediate_size=teacher_config.ffn_dim,
        num_attention_heads=teacher_config.num_attention_heads,
        num_hidden_layers=teacher_config.num_hidden_layers,
        max_position_embeddings=max(
            teacher_config.max_position_embeddings, train_config.sequence_length
        ),
        pad_token_id=teacher_config.pad_token_id,
        bos_token_id=teacher_config.bos_token_id,
        eos_token_id=teacher_config.eos_token_id,
        num_steps=train_config.time_steps,
        teacher_model_id=train_config.teacher_model,
    )


def initialize_student_embeddings_from_teacher(student: BiSpikForCausalLM, teacher: nn.Module) -> None:
    decoder = teacher.model.decoder
    with torch.no_grad():
        tokens = decoder.embed_tokens.weight
        student.model.token_embedding.weight[:, : tokens.size(1)].copy_(tokens)
        offset = decoder.embed_positions.offset
        positions = decoder.embed_positions.weight[offset:]
        student.model.position_embeddings.weight[: positions.size(0)].copy_(positions)


def build_student_from_teacher(
    teacher: nn.Module,
    train_config: TrainingConfig,
    model_config: BiSpikConfig | None = None,
) -> tuple[BiSpikForCausalLM, SpADProjector, nn.Module]:
    teacher_config = teacher.config
    student_config = build_student_config_from_teacher_config(teacher_config, train_config, model_config)
    student = BiSpikForCausalLM(student_config)
    initialize_student_embeddings_from_teacher(student, teacher)
    # OPT-350M exposes its final hidden state after the frozen output projection.
    output_projection = teacher.model.decoder.project_out
    return (
        student,
        SpADProjector(student_config.hidden_size, teacher_config.hidden_size),
        (output_projection or nn.Identity()).requires_grad_(False),
    )


def clip_grad_norm_stable(
    parameters,
    max_norm: float,
    norm_type: float = 2.0,
) -> torch.Tensor:
    params = list(parameters)
    grads = [parameter.grad.detach() for parameter in params if parameter.grad is not None]
    if not grads:
        return torch.tensor(0.0)

    device = grads[0].device
    norm_type = float(norm_type)
    if norm_type == float("inf"):
        total_norm = torch.stack(
            [grad.abs().max().to(device=device, dtype=torch.float64) for grad in grads]
        ).max()
    else:
        total = torch.zeros((), device=device, dtype=torch.float64)
        for grad in grads:
            grad_norm = grad.to(dtype=torch.float64).norm(norm_type)
            total = total + grad_norm.pow(norm_type)
        total_norm = total.pow(1.0 / norm_type)

    clip_coef = torch.as_tensor(float(max_norm), device=device, dtype=torch.float64) / (
        total_norm + 1e-6
    )
    if torch.isfinite(clip_coef) and clip_coef < 1.0:
        for parameter in params:
            if parameter.grad is not None:
                scale = clip_coef.to(device=parameter.grad.device, dtype=parameter.grad.dtype)
                parameter.grad.detach().mul_(scale)
    return total_norm.to(device=device, dtype=torch.float32)


def _save_checkpoint(
    path: Path,
    student: nn.Module,
    embedding_projector: nn.Module,
    hidden_projector: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    step: int,
    config: ExperimentConfig,
) -> None:
    def unwrap(module: nn.Module) -> nn.Module:
        return module.module if hasattr(module, "module") else module

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "paper_contract_version": PAPER_CONTRACT_VERSION,
            "student": unwrap(student).state_dict(),
            "embedding_projector": unwrap(embedding_projector).state_dict(),
            "hidden_projector": unwrap(hidden_projector).state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "step": step,
            "config": asdict(config),
        },
        path,
    )


def train(config: ExperimentConfig) -> dict[str, float]:
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if distributed:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        torch.distributed.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    use_amp = device.type == "cuda" and config.training.precision in {"bf16", "fp16"}
    amp_dtype = torch.bfloat16 if config.training.precision == "bf16" else torch.float16
    teacher = load_teacher(config.training.teacher_model, device)
    student, embedding_projector, hidden_projector = build_student_from_teacher(
        teacher, config.training, config.model
    )
    config.model = student.config
    student = student.to(device)
    embedding_projector = embedding_projector.to(device)
    hidden_projector = hidden_projector.to(device)
    if distributed:
        student = torch.nn.parallel.DistributedDataParallel(
            student, device_ids=[local_rank] if device.type == "cuda" else None, broadcast_buffers=False
        )
    trainable_parameters = list(student.parameters())
    optimizer = torch.optim.Adam(trainable_parameters, lr=config.training.learning_rate)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    config.training.max_steps = resolve_max_steps(config.training, world_size)
    scheduler_steps = resolve_scheduler_steps(config.training, world_size)
    warmup_steps = max(1, int(scheduler_steps * config.training.warmup_ratio))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, max(scheduler_steps, 1))
    tokenizer = AutoTokenizer.from_pretrained(config.training.teacher_model, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dataloader = build_fineweb_dataloader(
        tokenizer,
        sequence_length=config.training.sequence_length,
        batch_size=config.training.batch_size,
        dataset_name=config.data.dataset_name,
        dataset_config=config.data.dataset_config,
        split=config.data.split,
        num_workers=config.training.num_workers,
        rank=torch.distributed.get_rank() if distributed else 0,
        world_size=world_size,
    )

    is_main = not distributed or torch.distributed.get_rank() == 0
    output_dir = Path(config.training.output_dir)
    accumulation = config.training.gradient_accumulation_steps
    batches = repeat_batches(dataloader)
    for step in range(1, config.training.max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss_totals = {}
        for micro_step in range(accumulation):
            batch = next(batches)
            batch = {name: value.to(device) for name, value in batch.items()}
            inputs = {"input_ids": batch["input_ids"], "attention_mask": batch["attention_mask"]}
            accumulate = distributed and micro_step + 1 < accumulation
            with student.no_sync() if accumulate else nullcontext():
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    with torch.no_grad():
                        targets = teacher(
                            **inputs, output_hidden_states=True, output_attentions=True, use_cache=False
                        )
                    outputs = student(**inputs, output_hidden_states=True, output_attentions=True)
                    losses = compute_multilevel_distillation(
                        outputs,
                        targets,
                        config.distillation,
                        labels=batch["labels"],
                        attention_mask=batch["attention_mask"],
                        embedding_projector=embedding_projector,
                        hidden_projector=hidden_projector,
                        spike_threshold=config.model.spike_threshold,
                        membrane_decay=config.model.membrane_decay,
                    )
                (losses["total_loss"] / accumulation).backward()
            for name, loss in losses.items():
                loss_totals[name] = loss_totals.get(name, 0.0) + loss.detach() / accumulation

        clip_grad_norm_stable(trainable_parameters, config.training.gradient_clip)
        optimizer.step()
        scheduler.step()
        if is_main and step % config.training.checkpoint_interval == 0:
            _save_checkpoint(
                output_dir / f"checkpoint-step-{step}.pt",
                student,
                embedding_projector,
                hidden_projector,
                optimizer,
                scheduler,
                step,
                config,
            )

    if is_main:
        _save_checkpoint(
            output_dir / "checkpoint-last.pt",
            student,
            embedding_projector,
            hidden_projector,
            optimizer,
            scheduler,
            step,
            config,
        )
    if distributed:
        torch.distributed.destroy_process_group()
    return {name: value.item() for name, value in loss_totals.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train BiSpikCLM with offline SpAD distillation.")
    parser.add_argument("--config", default="configs/bispikclm_opt125m_spad.toml")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    config = load_experiment_config(args.config)
    if args.dry_run:
        print(json.dumps(asdict(config), indent=2))
    else:
        print(train(config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

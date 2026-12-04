from __future__ import annotations

import argparse
import json
import os
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 compatibility
    import tomli as tomllib

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from bispikclm.data.fineweb import build_fineweb_dataloader, repeat_batches
from bispikclm.distill.spad import SpADConfig
from bispikclm.distill.spikeopd import (
    SPIKE_LAYERS,
    SpikeOPDConfig,
    compute_spikeopd_loss,
)
from bispikclm.models import BiSpikConfig, BiSpikForCausalLM
from bispikclm.train.train_spad import (
    PAPER_CONTRACT_VERSION,
    DataConfig,
    TrainingConfig,
)


@dataclass(slots=True)
class SpikeOPDTrainingConfig:
    teacher_model: str = "facebook/opt-125m"
    output_dir: str = "output/spikeopd-opt125m"
    learning_rate: float = 1.5e-6
    batch_size: int = 16
    max_steps: int = 500
    time_steps: int = 4
    num_workers: int = 0
    checkpoint_interval: int = 100
    precision: str = "bf16"


@dataclass(slots=True)
class SpikeOPDStageConfig(SpikeOPDConfig):
    prompt_length: int = 480
    rollout_length: int = 32
    rollout_temperature: float = 1.0
    sample_rollout: bool = True


@dataclass(slots=True)
class SpikeOPDExperimentConfig:
    model: BiSpikConfig
    training: SpikeOPDTrainingConfig
    data: DataConfig
    spikeopd: SpikeOPDStageConfig


def load_spikeopd_experiment_config(path: str | Path) -> SpikeOPDExperimentConfig:
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    sections = {"model", "training", "data", "spikeopd"}
    if raw.keys() != sections:
        raise ValueError(f"unexpected or missing config sections: {sorted(raw.keys() ^ sections)}")
    try:
        return SpikeOPDExperimentConfig(
            model=BiSpikConfig(**raw["model"]),
            training=SpikeOPDTrainingConfig(**raw["training"]),
            data=DataConfig(**raw["data"]),
            spikeopd=SpikeOPDStageConfig(**raw["spikeopd"]),
        )
    except TypeError as exc:
        raise ValueError(f"invalid SpikeOPD config: {exc}") from exc


def validate_paper_contract(config: SpikeOPDExperimentConfig) -> None:
    model, training, stage = config.model, config.training, config.spikeopd
    dimensions = {
        "facebook/opt-125m": (768, 3072, 12, 12),
        "facebook/opt-350m": (1024, 4096, 16, 24),
        "facebook/opt-1.3b": (2048, 8192, 32, 24),
    }
    shape = (
        model.hidden_size,
        model.intermediate_size,
        model.num_attention_heads,
        model.num_hidden_layers,
    )
    if (
        dimensions.get(training.teacher_model) != shape
        or model.teacher_model_id != training.teacher_model
    ):
        raise ValueError("student dimensions must match the OPT teacher")
    if model.vocab_size != 50272 or model.num_steps != 4 or training.time_steps != 4:
        raise ValueError("SpikeOPD requires the OPT vocabulary and four simulation steps")
    if (training.batch_size, training.max_steps, training.learning_rate) != (16, 500, 1.5e-6):
        raise ValueError("expected batch size 16, 500 updates and a learning rate of 1.5e-6")
    if stage != SpikeOPDStageConfig() or config.data != DataConfig():
        raise ValueError("use the FineWeb training split and the SpikeOPD rollout and loss settings")
    if stage.prompt_length + stage.rollout_length > model.max_position_embeddings:
        raise ValueError("prompt and continuation exceed the model context")
    if (
        training.checkpoint_interval < 1
        or training.num_workers < 0
        or training.precision not in {"bf16", "fp32"}
    ):
        raise ValueError("invalid checkpoint interval, worker count or precision")


@torch.no_grad()
def sample_student_rollout(
    student: nn.Module,
    input_ids: Tensor,
    attention_mask: Tensor,
    config: SpikeOPDStageConfig,
    *,
    generator: torch.Generator | None = None,
) -> dict[str, Tensor]:
    if min(config.prompt_length, config.rollout_length) <= 0:
        raise ValueError("prompt and rollout lengths must be positive")
    if not config.sample_rollout:
        raise ValueError("paper mode requires sampled rollouts")
    if config.rollout_temperature <= 0:
        raise ValueError("rollout_temperature must be positive")
    if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
        raise ValueError("input_ids and attention_mask must have equal [batch, sequence] shapes")
    if input_ids.shape[1] < config.prompt_length:
        raise ValueError("input batch is shorter than the required prompt_length")

    generated = input_ids[:, : config.prompt_length]
    generated_mask = attention_mask[:, : config.prompt_length]
    was_training = student.training
    student.eval()
    try:
        for _ in range(config.rollout_length):
            outputs = student(input_ids=generated, attention_mask=generated_mask)
            logits = outputs["logits"]
            if logits.shape[:2] != generated.shape:
                raise ValueError("active student logits do not align with the rollout prefix")
            probabilities = F.softmax(
                logits[:, -1, :].float() / config.rollout_temperature,
                dim=-1,
            )
            next_token = torch.multinomial(probabilities, num_samples=1, generator=generator)
            generated = torch.cat((generated, next_token), dim=1)
            generated_mask = torch.cat((generated_mask, torch.ones_like(next_token)), dim=1)
    finally:
        student.train(was_training)

    response_mask = torch.zeros_like(generated, dtype=torch.bool)
    response_mask[:, config.prompt_length :] = True
    return {
        "input_ids": generated.detach(),
        "attention_mask": generated_mask.detach(),
        "response_mask": response_mask,
    }


def freeze_scoring_model(model: nn.Module) -> nn.Module:
    model.zero_grad(set_to_none=True)
    return model.eval().requires_grad_(False)


def _validate_optimizer_scope(active_student: nn.Module, optimizer: torch.optim.Optimizer) -> None:
    expected = {id(parameter) for parameter in active_student.parameters() if parameter.requires_grad}
    actual = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
    if actual != expected:
        raise ValueError("optimizer must contain all and only active-student trainable parameters")


def spikeopd_update(
    active_student: nn.Module,
    teacher: nn.Module,
    reference: nn.Module,
    *,
    batch: Mapping[str, Tensor],
    config: SpikeOPDStageConfig,
    optimizer: torch.optim.Optimizer,
    generator: torch.Generator | None = None,
) -> dict[str, float]:
    freeze_scoring_model(teacher)
    freeze_scoring_model(reference)
    active_student.train()
    _validate_optimizer_scope(active_student, optimizer)
    trajectory = sample_student_rollout(
        active_student,
        batch["input_ids"],
        batch["attention_mask"],
        config,
        generator=generator,
    )

    optimizer.zero_grad(set_to_none=True)
    inputs = {"input_ids": trajectory["input_ids"], "attention_mask": trajectory["attention_mask"]}
    with torch.no_grad():
        teacher_outputs = teacher(**inputs)
        reference_outputs = reference(**inputs, return_spike_stats=True)
    student_outputs = active_student(**inputs, return_spike_stats=True)
    losses = compute_spikeopd_loss(
        student_outputs=student_outputs,
        teacher_outputs=teacher_outputs,
        reference_outputs=reference_outputs,
        response_mask=trajectory["response_mask"],
        config=config,
    )
    losses["total_loss"].backward()
    optimizer.step()
    return {
        name: float(value.detach().float().cpu())
        for name, value in losses.items()
        if name.endswith("loss")
    }


def load_stage1_student_checkpoint(
    student: nn.Module,
    checkpoint_path: str | Path,
    experiment_config: SpikeOPDExperimentConfig,
    *,
    expected_step: int = 4000,
) -> int:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Stage 1 checkpoint must be a mapping")
    contract_version = checkpoint.get("paper_contract_version")
    if contract_version != PAPER_CONTRACT_VERSION:
        raise ValueError(
            "Stage 1 checkpoint paper_contract_version must be "
            f"{PAPER_CONTRACT_VERSION!r}, got {contract_version!r}"
        )
    step = checkpoint.get("step")
    if type(step) is not int or step != expected_step:
        raise ValueError(f"Stage 2 requires the exact Stage 1 step {expected_step}, got {step}")
    saved_config = checkpoint.get("config")
    if not isinstance(saved_config, Mapping):
        raise ValueError("Stage 1 checkpoint is missing required config provenance")

    training = asdict(TrainingConfig(teacher_model=experiment_config.training.teacher_model))
    for field in ("output_dir", "checkpoint_interval"):
        training.pop(field)
    expected_sections = {
        "model": asdict(experiment_config.model),
        "training": training,
        "distillation": asdict(SpADConfig()),
        "data": asdict(experiment_config.data),
    }
    for section, expected in expected_sections.items():
        actual = saved_config.get(section)
        if not isinstance(actual, Mapping):
            raise ValueError(f"missing Stage 1 config.{section}")
        for key, value in expected.items():
            if actual.get(key) != value:
                raise ValueError(f"Stage 1 checkpoint provenance mismatch for config.{section}.{key}")

    state = checkpoint.get("student")
    if not isinstance(state, Mapping):
        raise ValueError("Stage 1 checkpoint is missing the student state")
    target = student.module if hasattr(student, "module") else student
    target.load_state_dict(state, strict=True)
    return step


def _load_teacher(model_name: str, device: torch.device) -> nn.Module:
    teacher = AutoModelForCausalLM.from_pretrained(model_name)
    teacher.config.use_cache = False
    return freeze_scoring_model(teacher.to(device))


def _save_stage2_checkpoint(
    path: Path,
    active_student: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    config: SpikeOPDExperimentConfig,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    target = active_student.module if hasattr(active_student, "module") else active_student
    torch.save(
        {
            "paper_contract_version": PAPER_CONTRACT_VERSION,
            "student": target.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "stage1_step": 4000,
            "spike_layers": SPIKE_LAYERS,
            "config": asdict(config),
        },
        path,
    )


def run_spikeopd_loop(
    config: SpikeOPDExperimentConfig,
    active_student: nn.Module,
    teacher: nn.Module,
    reference: nn.Module,
    optimizer: torch.optim.Optimizer,
    dataloader,
    *,
    device: torch.device,
) -> dict[str, float]:
    if config.training.max_steps <= 0:
        raise ValueError("max_steps must be positive")
    output_dir = Path(config.training.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    use_amp = device.type == "cuda" and config.training.precision == "bf16"
    batches = repeat_batches(dataloader)
    last_metrics: dict[str, float] = {}
    for step in range(1, config.training.max_steps + 1):
        batch = next(batches)
        batch = {key: batch[key].to(device) for key in ("input_ids", "attention_mask")}
        if batch["input_ids"].shape[0] != config.training.batch_size:
            raise ValueError("every Stage 2 update must use the configured complete batch")
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=use_amp, cache_enabled=False
        ):
            last_metrics = spikeopd_update(
                active_student,
                teacher,
                reference,
                batch=batch,
                config=config.spikeopd,
                optimizer=optimizer,
            )
        if step % config.training.checkpoint_interval == 0:
            _save_stage2_checkpoint(
                output_dir / f"checkpoint-step-{step}.pt", active_student, optimizer, step, config
            )
    _save_stage2_checkpoint(output_dir / "checkpoint-last.pt", active_student, optimizer, step, config)
    return last_metrics


def train_spikeopd(
    config: SpikeOPDExperimentConfig,
    stage1_checkpoint: str | Path,
) -> dict[str, float]:
    validate_paper_contract(config)
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("paper mode uses one global batch of 16; distributed launch is not configured")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    active_student = BiSpikForCausalLM(config.model)
    load_stage1_student_checkpoint(active_student, stage1_checkpoint, config)
    reference = freeze_scoring_model(deepcopy(active_student)).to(device)
    active_student = active_student.to(device)
    teacher = _load_teacher(config.training.teacher_model, device)
    optimizer = torch.optim.Adam(active_student.parameters(), lr=config.training.learning_rate)

    tokenizer = AutoTokenizer.from_pretrained(config.training.teacher_model, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dataloader = build_fineweb_dataloader(
        tokenizer,
        sequence_length=config.spikeopd.prompt_length,
        batch_size=config.training.batch_size,
        dataset_name=config.data.dataset_name,
        dataset_config=config.data.dataset_config,
        split=config.data.split,
        num_workers=config.training.num_workers,
        drop_last=True,
    )
    return run_spikeopd_loop(
        config,
        active_student,
        teacher,
        reference,
        optimizer,
        dataloader,
        device=device,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Paper-specified SpikeOPD core Stage 2 training")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume-from", type=Path, help="exact Stage 1 checkpoint-step-4000.pt")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--train", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_spikeopd_experiment_config(args.config)
    if args.dry_run:
        validate_paper_contract(config)
        print(json.dumps({**asdict(config), "spike_layers": SPIKE_LAYERS}, indent=2))
        return 0
    if args.resume_from is None:
        raise ValueError("--train requires --resume-from checkpoint-step-4000.pt")
    metrics = train_spikeopd(config, args.resume_from)
    print(json.dumps(metrics, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

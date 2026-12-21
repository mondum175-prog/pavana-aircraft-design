"""Local Qwen GRPO training backed by Hugging Face TRL."""

from dataclasses import asdict, dataclass
from functools import wraps
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import json
import math
import platform
import time
from urllib.parse import urlsplit

from ps.core import save


TRL_VERSION = "1.19.0"
PRODUCTION_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
SMOKE_MODEL = "Qwen/Qwen3-0.6B"
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
BACKENDS = ("transformers", "transformers-continuous", "vllm-colocate", "vllm-server")


@dataclass(frozen=True)
class TrainingOptions:
    model_name_or_path: str
    output_dir: Path
    backend: str = "transformers"
    attn_implementation: str = "sdpa"
    quantization: str = "none"
    bf16: bool = True
    gradient_checkpointing: bool = True
    learning_rate: float = 1e-5
    max_steps: int = 1
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    generation_batch_size: int | None = None
    num_generations: int = 4
    num_iterations: int = 1
    max_prompt_tokens: int = 1024
    max_completion_length: int = 128
    temperature: float = .8
    seed: int = 71
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.
    logging_steps: int = 1
    save_steps: int = 25
    eval_steps: int = 25
    vllm_server_base_url: str = "http://127.0.0.1:8000"
    vllm_gpu_memory_utilization: float = .3
    vllm_enable_sleep_mode: bool = False
    model_revision: str | None = None
    local_files_only: bool = True
    use_cpu: bool = False
    enable_thinking: bool = False
    mask_truncated_completions: bool = False
    padding_free_policy_scoring: bool = False
    resume_from_checkpoint: str | None = None
    verify_adapter_update: bool = False


def runtime_versions():
    versions = {}
    for package in ("torch", "transformers", "accelerate", "datasets", "trl", "peft",
                    "bitsandbytes", "flash-attn", "vllm"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def validate_options(options, versions):
    if options.backend not in BACKENDS or options.attn_implementation not in ("sdpa", "flash_attention_2"):
        raise ValueError("Choose a supported rollout backend and SDPA or FlashAttention 2")
    if options.quantization not in ("none", "bnb-4bit"):
        raise ValueError("Choose dense LoRA or bitsandbytes NF4 QLoRA")
    positive = (
        options.max_steps, options.per_device_train_batch_size, options.gradient_accumulation_steps,
        options.max_prompt_tokens, options.max_completion_length, options.num_iterations, options.lora_r,
        options.lora_alpha, options.logging_steps, options.save_steps, options.eval_steps,
    )
    if (any(type(value) is not int or value < 1 for value in positive)
            or type(options.num_generations) is not int or options.num_generations < 2
            or not math.isfinite(options.learning_rate) or options.learning_rate <= 0
            or not math.isfinite(options.temperature) or options.temperature <= 0
            or not 0 <= options.lora_dropout < 1):
        raise ValueError("GRPO requires positive budgets and at least two completions per prompt")
    if options.generation_batch_size is not None and (
        type(options.generation_batch_size) is not int or options.generation_batch_size <= 0
        or options.generation_batch_size % options.num_generations
    ):
        raise ValueError("Generation batches must be a positive multiple of completions per prompt")
    if versions["trl"] != TRL_VERSION:
        raise RuntimeError(f"This adapter expects TRL {TRL_VERSION}, found {versions['trl']}")
    from packaging.version import Version

    if options.backend == "transformers-continuous" and Version(versions["transformers"]) < Version("5.8"):
        raise RuntimeError("Transformers continuous batching requires Transformers 5.8 or newer")
    if options.attn_implementation == "flash_attention_2" and versions["flash-attn"] is None:
        raise RuntimeError("FlashAttention 2 must be installed for this setting. Use explicit SDPA on native Windows.")
    if options.padding_free_policy_scoring and (
        options.attn_implementation != "flash_attention_2" or not options.bf16 or options.use_cpu
    ):
        raise ValueError("Padding-free policy scoring requires CUDA bfloat16 and FlashAttention 2")
    if options.quantization == "bnb-4bit" and versions["bitsandbytes"] is None:
        raise RuntimeError("NF4 QLoRA requires a CUDA-capable bitsandbytes installation")
    if options.backend.startswith("vllm-"):
        if platform.system() != "Linux" or versions["vllm"] is None:
            raise RuntimeError("The official vLLM backend needs a compatible Linux or WSL vLLM environment")
        if not Version("0.23.0") <= Version(versions["vllm"]) < Version("0.35.0"):
            raise RuntimeError("TRL 1.19.0 supports vLLM >=0.23 and <0.35")
        if not 0 < options.vllm_gpu_memory_utilization < 1:
            raise ValueError("Set vLLM memory utilization strictly between zero and one")
    if options.backend == "vllm-server":
        server = urlsplit(options.vllm_server_base_url)
        if server.scheme not in ("http", "https") or server.hostname not in ("localhost", "127.0.0.1", "::1"):
            raise ValueError("Use a loopback vLLM training server for private PAVANA records")
    if options.use_cpu and (
        options.bf16 or options.quantization != "none" or options.backend != "transformers"
        or options.attn_implementation != "sdpa"
    ):
        raise ValueError("The CPU diagnostic supports float32, dense LoRA, SDPA and ordinary generation")


def grpo_config(config_class, options, *, has_eval):
    """Configure native GRPO batching without packing separate prompts into a row."""
    fields = config_class.__dataclass_fields__
    checkpointing = "gradient_checkpointing" if "gradient_checkpointing" in fields else "activation_checkpointing"
    values = {
        "output_dir": str(options.output_dir),
        "learning_rate": options.learning_rate,
        "max_steps": options.max_steps,
        "per_device_train_batch_size": options.per_device_train_batch_size,
        "per_device_eval_batch_size": options.num_generations,
        "gradient_accumulation_steps": options.gradient_accumulation_steps,
        "generation_batch_size": options.generation_batch_size,
        "num_generations": options.num_generations,
        "num_iterations": options.num_iterations,
        "max_completion_length": options.max_completion_length,
        "mask_truncated_completions": options.mask_truncated_completions,
        "temperature": options.temperature,
        "bf16": options.bf16,
        "fp16": False,
        checkpointing: options.gradient_checkpointing,
        f"{checkpointing}_kwargs": {"use_reentrant": False} if options.gradient_checkpointing else None,
        "use_cpu": options.use_cpu,
        "seed": options.seed,
        "data_seed": options.seed,
        "logging_steps": options.logging_steps,
        "logging_first_step": True,
        "save_strategy": "steps",
        "save_steps": options.save_steps,
        "save_total_limit": 2,
        "eval_strategy": "steps" if has_eval else "no",
        "eval_steps": options.eval_steps,
        "remove_unused_columns": False,
        "dataloader_num_workers": 0,
        "dataloader_pin_memory": not options.use_cpu,
        "report_to": [],
        "push_to_hub": False,
        "optim": "adamw_torch",
        "loss_type": "grpo",
        "use_vllm": options.backend.startswith("vllm-"),
        "use_transformers_continuous_batching": options.backend == "transformers-continuous",
        "chat_template_kwargs": {"enable_thinking": options.enable_thinking},
    }
    if options.backend.startswith("vllm-"):
        values.update(
            vllm_mode=options.backend.removeprefix("vllm-"),
            vllm_server_base_url=options.vllm_server_base_url,
            vllm_gpu_memory_utilization=options.vllm_gpu_memory_utilization,
            vllm_tensor_parallel_size=1,
            vllm_max_model_length=options.max_prompt_tokens + options.max_completion_length,
            vllm_enable_sleep_mode=options.vllm_enable_sleep_mode,
            vllm_importance_sampling_correction=True,
        )
    config = config_class(**values)
    if config.generation_batch_size % options.num_generations:
        raise ValueError("The effective generation batch must contain full prompt groups")
    return config


def verify_prompt_lengths(dataset, tokenizer, options):
    if "prompt" not in dataset.column_names or not len(dataset):
        raise ValueError("Training requires a nonempty Dataset with a conversational prompt column")
    longest = 0
    for index, prompt in enumerate(dataset["prompt"]):
        if (not isinstance(prompt, list) or not prompt or any(
            not isinstance(message, dict) or not isinstance(message.get("role"), str)
            or not isinstance(message.get("content"), str) for message in prompt
        )):
            raise ValueError(f"Dataset row {index} requires a list of role/content text messages")
        tokens = tokenizer.apply_chat_template(
            prompt, tokenize=True, add_generation_prompt=True, return_dict=False,
            enable_thinking=options.enable_thinking,
        )
        longest = max(longest, len(tokens))
        if len(tokens) > options.max_prompt_tokens:
            raise ValueError(f"Prompt {index} uses {len(tokens)} tokens, exceeding {options.max_prompt_tokens}")
    return longest


def train_grpo(*, train_dataset, reward_funcs, options, eval_dataset=None, sampler_factory=None,
               trainer_callbacks=(), rollout_observer=None):
    """Train a native LoRA adapter using on-policy completions and supplied local rewards."""
    versions = runtime_versions()
    validate_options(options, versions)
    import torch
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    rewards = reward_funcs if isinstance(reward_funcs, (list, tuple)) else (reward_funcs,)
    if not rewards or not all(callable(reward) for reward in rewards):
        raise ValueError("Provide one or more local callable reward functions")
    if not options.use_cpu and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Select the explicit float32 CPU diagnostic if appropriate.")
    if options.bf16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("The selected CUDA device cannot execute bfloat16 training")
    config = grpo_config(GRPOConfig, options, has_eval=eval_dataset is not None)
    model_source = options.model_name_or_path
    revision = options.model_revision
    if Path(model_source).is_dir():
        model_source = str(Path(model_source).resolve())
    elif options.backend == "vllm-colocate":
        # TRL passes model.name_or_path to vLLM. Point both loaders at the
        # same snapshot, including tokenizer files and model configuration.
        from huggingface_hub import snapshot_download

        model_source = snapshot_download(
            model_source, revision=revision, local_files_only=options.local_files_only,
        )
        revision = None
    tokenizer = AutoTokenizer.from_pretrained(
        model_source, local_files_only=options.local_files_only,
        trust_remote_code=False, padding_side="left", revision=revision,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_length = verify_prompt_lengths(train_dataset, tokenizer, options)
    eval_length = verify_prompt_lengths(eval_dataset, tokenizer, options) if eval_dataset is not None else 0
    dtype = torch.bfloat16 if options.bf16 else torch.float32
    model_kwargs = {"dtype": dtype, "attn_implementation": options.attn_implementation,
                    "trust_remote_code": False, "local_files_only": options.local_files_only,
                    "revision": revision}
    if options.quantization == "bnb-4bit":
        model_kwargs.update(
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            ),
            device_map={"": torch.cuda.current_device()},
        )
    model = AutoModelForCausalLM.from_pretrained(model_source, **model_kwargs)
    if options.padding_free_policy_scoring and model.config.model_type != "qwen3":
        raise ValueError("Padding-free policy scoring currently supports text-only Qwen3")
    if model.config.model_type == "qwen3":
        # Generic fast tokenizers can return BERT-style type IDs that Qwen3 cannot consume.
        tokenizer.model_input_names = ["input_ids", "attention_mask"]
    suffixes = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
    if not set(LORA_TARGETS) <= suffixes:
        raise ValueError(f"The chosen model is missing Qwen LoRA projections {set(LORA_TARGETS) - suffixes}")
    if options.quantization == "bnb-4bit":
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=options.gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    lora = LoraConfig(
        task_type="CAUSAL_LM", r=options.lora_r, lora_alpha=options.lora_alpha,
        lora_dropout=options.lora_dropout, target_modules=list(LORA_TARGETS), bias="none",
    )

    rollouts_path = Path(options.output_dir) / "rollout_metrics.jsonl"
    rollout_totals = {"events": 0, "completion_tokens": 0, "seconds": 0.}
    sync_totals = {"calls": 0, "seconds": 0.}
    policy_scoring = {
        "requested": options.padding_free_policy_scoring,
        "packed_calls": 0,
        "padded_calls": 0,
        "padding_tokens_removed": 0,
    }

    class AdapterCheck(TrainerCallback):
        def __init__(self):
            self.initial = {}
            self.max_grad_norm = 0.
            self.max_delta = None

        @staticmethod
        def matrices(model):
            return {name: param for name, param in model.named_parameters()
                    if param.requires_grad and ".lora_B." in name}

        def on_train_begin(self, args, state, control, **kwargs):
            self.initial = {name: param.detach().cpu().clone()
                            for name, param in self.matrices(kwargs["model"]).items()}
            if not self.initial:
                raise RuntimeError("No trainable LoRA B projections found for the adapter audit")

        def on_pre_optimizer_step(self, args, state, control, **kwargs):
            if self.max_grad_norm > 0:
                return
            norms = [param.grad.detach().float().norm() for param in self.matrices(kwargs["model"]).values()
                     if param.grad is not None]
            if norms:
                self.max_grad_norm = torch.stack(norms).max().item()
                if not math.isfinite(self.max_grad_norm):
                    raise RuntimeError("Nonfinite LoRA B gradient recorded before the optimizer")

        def on_train_end(self, args, state, control, **kwargs):
            self.max_delta = max((param.detach().cpu() - self.initial[name]).abs().max().item()
                                 for name, param in self.matrices(kwargs["model"]).items())
            self.initial.clear()

    class PAVANAGRPOTrainer(GRPOTrainer):
        def _get_train_sampler(self, dataset=None):
            if sampler_factory is None:
                return super()._get_train_sampler(dataset)
            return sampler_factory(self, self.train_dataset if dataset is None else dataset)

        def _get_per_token_logps_and_entropies(
            self, model, input_ids, attention_mask, logits_to_keep, batch_size=None,
            compute_entropy=False, compute_aux_loss=False, sampling_mask=None, **model_kwargs,
        ):
            if (options.padding_free_policy_scoring and not compute_aux_loss
                    and not any(value is not None for value in model_kwargs.values())
                    and getattr(model.config, "model_type", None) == "qwen3"
                    and getattr(model.config, "_attn_implementation", None) == "flash_attention_2"):
                from .packing import score_packed_policy

                packed = score_packed_policy(
                    model, input_ids, attention_mask, logits_to_keep, autocast=self.accelerator.autocast,
                    batch_size=batch_size, compute_entropy=compute_entropy, sampling_mask=sampling_mask,
                )
                if packed is not None:
                    scores, removed = packed
                    policy_scoring["packed_calls"] += 1
                    policy_scoring["padding_tokens_removed"] += removed
                    return scores
            policy_scoring["padded_calls"] += 1
            return super()._get_per_token_logps_and_entropies(
                model, input_ids, attention_mask, logits_to_keep, batch_size=batch_size,
                compute_entropy=compute_entropy, compute_aux_loss=compute_aux_loss,
                sampling_mask=sampling_mask, **model_kwargs,
            )

        def _generate(self, prompts):
            # In pinned TRL 1.19.0 the first three values are prompt IDs,
            # completion IDs, and an optional generated-token mask.
            started = time.perf_counter()
            sync_seconds_before = sync_totals["seconds"]
            sync_calls_before = sync_totals["calls"]
            generated = super()._generate(prompts)
            elapsed = time.perf_counter() - started
            sync_seconds = sync_totals["seconds"] - sync_seconds_before
            rollout_seconds = max(0., elapsed - sync_seconds)
            if self.accelerator.is_main_process:
                prompt_ids, completion_ids, masks = generated[:3]
                lengths = [len(ids) for ids in completion_ids] if masks is None else [sum(mask) for mask in masks]
                tokens = sum(lengths)
                event = {
                    "phase": "train" if self.model.training else "eval",
                    "optimizer_step_before_rollout": self.state.global_step,
                    "rank": self.accelerator.process_index,
                    "world_size": self.accelerator.num_processes,
                    "prompt_tokens": sum(map(len, prompt_ids)),
                    "completion_tokens": tokens,
                    "completion_count": len(lengths),
                    "seconds_including_backend_sync": elapsed,
                    "vllm_weight_sync_calls": sync_totals["calls"] - sync_calls_before,
                    "vllm_weight_sync_seconds": sync_seconds,
                    "seconds_excluding_backend_sync": rollout_seconds,
                    "completion_tokens_per_second": tokens / elapsed if elapsed else None,
                    "completion_tokens_per_second_excluding_backend_sync": (
                        tokens / rollout_seconds if rollout_seconds else None
                    ),
                }
                with rollouts_path.open("a", encoding="utf-8") as log:
                    log.write(json.dumps(event, allow_nan=False) + "\n")
                rollout_totals["events"] += 1
                rollout_totals["completion_tokens"] += tokens
                rollout_totals["seconds"] += elapsed
                if rollout_observer is not None:
                    rollout_observer(event)
            return generated

    check = AdapterCheck() if options.verify_adapter_update else None
    callbacks = list(trainer_callbacks)
    if check is not None:
        callbacks.append(check)
    trainer = PAVANAGRPOTrainer(
        model=model, processing_class=tokenizer, peft_config=lora, args=config,
        reward_funcs=list(rewards), train_dataset=train_dataset, eval_dataset=eval_dataset,
        callbacks=callbacks,
    )
    if config.use_vllm:
        sync_weights = trainer.vllm_generation.sync_weights

        @wraps(sync_weights)
        def measure_weight_sync(*args, **kwargs):
            started = time.perf_counter()
            result = sync_weights(*args, **kwargs)
            sync_totals["seconds"] += time.perf_counter() - started
            sync_totals["calls"] += 1
            return result

        trainer.vllm_generation.sync_weights = measure_weight_sync

    rollouts_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    train_result = trainer.train(resume_from_checkpoint=options.resume_from_checkpoint)
    adapter = Path(options.output_dir) / "final_adapter"
    trainer.save_model(str(adapter))
    if not trainer.is_world_process_zero():
        return None
    if trainer.state.global_step < 1 or not (adapter / "adapter_config.json").is_file():
        raise RuntimeError("GRPO did not save a trained PEFT adapter")
    details = asdict(options)
    details["output_dir"] = str(options.output_dir)
    adapter_updated = check is None or (
        check.max_grad_norm > 0 and check.max_delta is not None and math.isfinite(check.max_delta) and check.max_delta > 0
    )
    sampling_metrics = []
    if config.use_vllm:
        for logged in trainer.state.log_history:
            metrics = {
                name: float(value) if math.isfinite(value) else None for name, value in logged.items()
                if name.startswith(("sampling/", "eval_sampling/")) and isinstance(value, (float, int))
            }
            if metrics:
                sampling_metrics.append({"step": logged.get("step"), **metrics})
    report = {
        "status": "trained" if adapter_updated else "no_verified_adapter_update",
        "options": details,
        "resolved_model_source": model_source,
        "runtime": {"platform": platform.system(), "versions": versions, "cuda": torch.version.cuda},
        "device": torch.cuda.get_device_name() if not options.use_cpu else "CPU",
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if not options.use_cpu else None,
        "sequence_layout": (
            "FlashAttention 2 variable-length policy scoring with isolated sequences"
            if policy_scoring["packed_calls"] else "One independent prompt and completion per padded training row"
        ),
        "policy_scoring": {"scope": "rank zero, this invocation", **policy_scoring},
        "rollout_weight_sync": "TRL vLLM policy synchronization" if config.use_vllm else "Current trainer policy in process",
        "vllm_weight_sync": {"scope": "rank zero, this invocation", **sync_totals} if config.use_vllm else None,
        "vllm_importance_sampling_correction": config.vllm_importance_sampling_correction if config.use_vllm else None,
        "vllm_policy_rollout_metrics": sampling_metrics,
        "rollouts": {"scope": "rank zero, this invocation", "path": str(rollouts_path.resolve()),
                     **rollout_totals},
        "generation_batch_size": config.generation_batch_size,
        "steps_per_generation": config.steps_per_generation,
        "max_observed_prompt_tokens": {"train": train_length, "eval": eval_length},
        "lora_target_modules": list(LORA_TARGETS),
        "optimizer_steps": trainer.state.global_step,
        "adapter_path": str(adapter.resolve()),
        "elapsed_seconds": time.perf_counter() - started,
        "metrics": train_result.metrics,
    }
    if check is not None:
        report["adapter_update_check"] = {"lora_b_gradient_norm": check.max_grad_norm,
                                          "lora_b_max_abs_delta": check.max_delta,
                                          "confirmed": adapter_updated}
    save(Path(options.output_dir) / "training_summary.json", report)
    return report

from datasets import load_dataset
import argparse
import os
from pathlib import Path  # NEW
from huggingface_hub import HfApi
import numpy as np
import torch
from transformers import EvalPrediction
from metrics import make_json_compute_metrics
import yaml
import json

_PROMPTS: dict[str, object] | None = None


def _get_prompt_question() -> str:
    """Load `prompts.yml` once per process and return the question prompt."""
    global _PROMPTS
    if _PROMPTS is None:
        with open("prompts.yml", "r", encoding="utf-8") as f:
            # `safe_load` is faster + safer than the full loader.
            _PROMPTS = yaml.safe_load(f)
    if not isinstance(_PROMPTS, dict) or "question_synthdoc" not in _PROMPTS:
        raise KeyError("`prompts.yml` must contain a top-level key: `question_synthdoc`.")
    question = _PROMPTS["question_synthdoc"]
    if not isinstance(question, str):
        raise TypeError("`prompts.yml` key `question_synthdoc` must be a string.")
    return question


def build_text(example):

    # adapt this to the actual column names of your dataset
    question = _get_prompt_question()

    answer = example["ground_truth"]
    answer = json.loads(answer)["gt_parse"]["text_sequence"]
    question = f"User: {question}\nAssistant:"
    example["question"] = question
    example["labels"] = f"{question}\n{answer}"
    return example



def preprocess_logits_for_metrics(logits, labels):
    """
    Runs on GPU before results are moved to CPU.
    We convert logits -> predicted token ids here so we never
    store full [batch, seq_len, vocab] logits in memory.
    """
    if isinstance(logits, tuple):
        logits = logits[0]  # in case model returns (logits, past_key_values, ...)
    preds = torch.argmax(logits, dim=-1)
    preds = preds[:, -labels.shape[1]:]
    return preds  # Trainer will move this to CPU and pass to compute_metrics


def compute_metrics(eval_pred: EvalPrediction):
    # Now eval_pred contains (preds, labels), NOT logits
    preds, labels = eval_pred

    # mask out ignored labels
    mask = labels != -100
    correct = (preds == labels) & mask

    accuracy = correct.sum() / mask.sum()
    return {"token_accuracy": float(accuracy)}


# 2) Your original training code
import torch

from transformers import (
    SiglipVisionModel,
    AutoProcessor,
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
)

from dataset_utils import DataCollatorVLM
from model_utils import (
    SiglipQwenForCausalLM,
    SiglipQwenConfig,
    SiglipQwenTrainer,
    apply_lora_to_causal_lm,
)


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments for training.

    Returns:
        Parsed argparse namespace.
    """
    parser = argparse.ArgumentParser(description="Train pointer VLM (SigLIP + Qwen).")
    parser.add_argument(
        "--use-lora",
        action="store_true",
        help="Enable PEFT/LoRA fine-tuning on the Qwen LLM backbone.",
    )
    parser.add_argument(
        "--lora-mlp",
        action="store_true",
        help="If set, also apply LoRA to MLP/feed-forward projections (in addition to attention).",
    )
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank (r).")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha.")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout.")
    return parser.parse_args()


def run_training(args: argparse.Namespace):
    print("Loading dataset...")
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if hf_token is None:
        raise EnvironmentError(
            "Missing Hugging Face token. Set `HF_TOKEN` (recommended) or `HUGGINGFACE_TOKEN`."
        )

    # train_ds = load_dataset("Metric-AI/icdar_sroie", split="train")
    # eval_ds = load_dataset("Metric-AI/icdar_sroie", split="validation")

    train_ds = load_dataset("naver-clova-ix/synthdog-en", split="train")
    eval_ds = load_dataset("naver-clova-ix/synthdog-en", split="validation")

    # Dataset mapping can be surprisingly expensive; use multiple processes.
    # Note: `build_text` is pure (deterministic), so caching is safe.
    num_proc = max(1, min(8, (os.cpu_count() or 1)))
    train_ds = train_ds.map(build_text, num_proc=num_proc, desc="Building training prompts")
    eval_ds = eval_ds.map(build_text, num_proc=num_proc, desc="Building eval prompts")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    if device == "cuda":
        # You requested bf16 (not TF32). Keep TF32 disabled.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        # Prefer FlashAttention-backed SDPA kernels when possible.
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        # Keep math enabled as a fallback for shapes that can't use Flash kernels.
        torch.backends.cuda.enable_math_sdp(True)

    # SigLIP vision encoder
    vision_model_id = "google/siglip-so400m-patch14-384"
    vision_processor = AutoProcessor.from_pretrained(vision_model_id)

    # Qwen LLM
    llm_id = "Qwen/Qwen3-1.7B"
    tokenizer = AutoTokenizer.from_pretrained(llm_id, use_fast=True)

    question_tokenided = tokenizer(train_ds[0]["question"], return_tensors="pt")
    question_token_count = question_tokenided.input_ids.shape[1]
    tokenizer.padding_side = "right"

    # if you added a new BOS token
    tokenizer.add_special_tokens({"bos_token": "<|my_bos|>"})

    vision_dim = 1152
    llm_dim = 2048
    print(f"Vision dim: {vision_dim}, LLM dim: {llm_dim}")

    config = SiglipQwenConfig(
        vision_model_name=vision_model_id,
        llm_model_name=llm_id,
        vision_dim=vision_dim,
        llm_dim=llm_dim,
        tokenizer_name_or_path=getattr(tokenizer, "name_or_path", llm_id),
        vocab_size=len(tokenizer),
    )

    data_collator = DataCollatorVLM(
        tokenizer=tokenizer,
        vision_processor=vision_processor,
        max_length=512,
    )

    # vlm_model = SiglipQwenForCausalLM(
    #     config=config,
    # ).to(device)
    vlm_model = SiglipQwenForCausalLM.from_pretrained(
        "Vigen1/siglip-qwen-vlm-spark-2b",
        config=config,
        subfolder="last-checkpoint",
        trust_remote_code=True,
    ).to(device)

    # Optional: LoRA on the Qwen backbone (attention-only by default, plus MLP if --lora-mlp).
    if getattr(args, "use_lora", False):
        vlm_model.llm = apply_lora_to_causal_lm(
            vlm_model.llm,
            include_mlp=getattr(args, "lora_mlp", False),
            r=int(getattr(args, "lora_r", 16)),
            lora_alpha=int(getattr(args, "lora_alpha", 32)),
            lora_dropout=float(getattr(args, "lora_dropout", 0.05)),
        )

    # Initialize Weights & Biases (wandb) for HuggingFace Trainer logging
    import wandb

    wandb.init(
        project="siglip-qwen-vlm-spark-2b",
        name="pointer_train_run",
        config={
            "vision_model_id": vision_model_id,
            "llm_id": llm_id,
            "learning_rate": 1e-4,
            "batch_size": 16,
            "epochs": 3,
            "gradient_accumulation_steps": 4,
            "max_length": 512,
            "use_lora": bool(getattr(args, "use_lora", False)),
            "lora_mlp": bool(getattr(args, "lora_mlp", False)),
            "lora_r": int(getattr(args, "lora_r", 16)),
            "lora_alpha": int(getattr(args, "lora_alpha", 32)),
            "lora_dropout": float(getattr(args, "lora_dropout", 0.05)),
        },
        reinit=True,
    )

    # NEW: make Trainer outputs go into the volume as well
    trainer_output_dir = "Vigen1/siglip-qwen-vlm-spark-trainer_checkpoints"

    training_args = TrainingArguments(
        output_dir=str(trainer_output_dir),
        num_train_epochs=1,
        per_device_train_batch_size=6,
        per_device_eval_batch_size=6,
        gradient_accumulation_steps=4,
        learning_rate=5e-5,
        weight_decay=0.01,
        warmup_ratio=0.01,
        logging_steps=3,
        eval_strategy="steps",
        eval_steps=200,
        save_strategy="steps",
        save_total_limit=20,
        report_to=["wandb"],
        save_steps=250,
        bf16=torch.cuda.is_bf16_supported(),
        remove_unused_columns=False,  # disable KV cache for training to save memory
        push_to_hub=True,
        hub_model_id="Vigen1/siglip-qwen-vlm-spark-2b",  # repo name on HF
        hub_strategy="checkpoint",  # or "end", "checkpoint", "all_checkpoints"
        hub_token=hf_token,
    )

    trainer = SiglipQwenTrainer(
        model=vlm_model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=data_collator,
        compute_metrics=compute_metrics,#make_json_compute_metrics(tokenizer, question_token_count),
        preprocess_logits_for_metrics=preprocess_logits_for_metrics
    )

    trainer.train()
    save_dir = "Vigen1/siglip-qwen-vlm-spark-2b-final"
    vlm_model.save_pretrained(save_dir)  # writes config.json + projector.bin

    api = HfApi(token=hf_token)
    api.create_repo("Vigen1/siglip-qwen-vlm-spark-2b-final", exist_ok=True)
    api.upload_folder(
        folder_path=save_dir,
        repo_id="Vigen1/siglip-qwen-vlm-spark-2b-final",
        repo_type="model",
    )

    print("Training complete")


if __name__ == "__main__":
    run_training(_parse_args())

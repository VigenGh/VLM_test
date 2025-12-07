# train_vlm_modal.py

import modal
from datasets import load_dataset
import os
from pathlib import Path  # NEW
from huggingface_hub import HfApi
import numpy as np
import torch
from transformers import EvalPrediction
import numpy as np
from pointer_app.metrics import make_json_compute_metrics


def build_text(example):
    # adapt this to the actual column names of your dataset
    question = """You are an AI that extracts data from receipt images. Return **only** a JSON object with this exact structure:

{
"company": "",
"date": "",
"address": "",
"total": ""
}

Descriptions:

* "company": store or business name on the receipt.
* "date": transaction date exactly as printed.
* "address": full store address as printed.
* "total": final amount paid (grand total).

Rules:

* If something is missing or unreadable, use an empty string "".
* Do not guess or add extra fields or text.
* Output must be valid JSON using double quotes.
"""

    answer = example["ground_truth"]
    question = f"User: {question}\nAssistant:"
    example["question"] = question
    example["labels"] = f"{question}\n{answer}"
    return example


# 1) Define image with all dependencies
image = (
    modal.Image.debian_slim()
    .pip_install(
        "torch",              # or a specific wheel if needed
        "transformers",
        "accelerate",
        "datasets",
        "sentencepiece",
        "huggingface_hub",
        "wandb",
        "pillow",
        # add other libs your dataset_utils/model_utils need
    )
)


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

app = modal.App("siglip-qwen-vlm-train", image=image)

# NEW: define a Modal volume + mount point inside the container
RESULTS_DIR = Path("/results")  # everything we want to keep goes under here
results_volume = modal.Volume.from_name(
    "siglip-qwen-results",      # you can change this name if you like
    create_if_missing=True,
)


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

from pointer_app.dataset_utils import DataCollatorVLM
from pointer_app.model_utils import (
    SiglipQwenForCausalLM,
    ImageProjector,
    SiglipQwenConfig,
    SiglipQwenTrainer,
)


def run_training():
    print("Loading dataset...")

    train_ds = load_dataset("Metric-AI/icdar_sroie", split="train")
    eval_ds = load_dataset("Metric-AI/icdar_sroie", split="validation")
    train_ds = train_ds.map(build_text)
    eval_ds = eval_ds.map(build_text)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    # SigLIP vision encoder
    vision_model_id = "google/siglip-so400m-patch14-384"
    vision_model = SiglipVisionModel.from_pretrained(vision_model_id)
    vision_processor = AutoProcessor.from_pretrained(vision_model_id)
    vision_model.to(device)

    # Qwen LLM
    llm_id = "Qwen/Qwen3-0.6B"
    tokenizer = AutoTokenizer.from_pretrained(llm_id, use_fast=True)
    llm = AutoModelForCausalLM.from_pretrained(
        llm_id,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )

    tokenizer.padding_side = "right"

    # if you added a new BOS token
    tokenizer.add_special_tokens({"bos_token": "<|my_bos|>"})
    llm.resize_token_embeddings(len(tokenizer))

    vision_dim = vision_model.config.hidden_size
    llm_dim = llm.config.hidden_size
    print(f"Vision dim: {vision_dim}, LLM dim: {llm_dim}")

    config = SiglipQwenConfig(
        vision_model_name=vision_model_id,
        llm_model_name=llm_id,
        vision_dim=vision_dim,
        llm_dim=llm_dim,
    )

    data_collator = DataCollatorVLM(
        tokenizer=tokenizer,
        vision_processor=vision_processor,
        max_length=512,
    )

    vlm_model = SiglipQwenForCausalLM(
        config=config,
    ).to(device)
    # vlm_model = SiglipQwenForCausalLM.from_pretrained(
    #     "Vigen1/siglip-qwen-vlm",
    #     config=config
    # ).to(device)

    # Initialize Weights & Biases (wandb) for HuggingFace Trainer logging
    import wandb

    wandb.init(
        project="siglip-qwen-vlm",
        name="pointer_train_run",
        config={
            "vision_model_id": vision_model_id,
            "llm_id": llm_id,
            "learning_rate": 1e-4,
            "batch_size": 16,
            "epochs": 3,
            "gradient_accumulation_steps": 4,
            "max_length": 512,
        },
        reinit=True,
    )

    # NEW: make Trainer outputs go into the volume as well
    trainer_output_dir = RESULTS_DIR / "trainer_checkpoints"

    training_args = TrainingArguments(
        output_dir=str(trainer_output_dir),
        num_train_epochs=15,
        per_device_train_batch_size=6,
        per_device_eval_batch_size=6,
        gradient_accumulation_steps=4,
        learning_rate=1e-4,
        weight_decay=0.01,
        warmup_ratio=0.03,
        logging_steps=3,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_total_limit=2,
        report_to=["wandb"],
        save_steps=50,
        bf16=torch.cuda.is_bf16_supported(),
        remove_unused_columns=False,
        push_to_hub=True,
        hub_model_id="Vigen1/siglip-qwen-vlm",  # repo name on HF
        hub_strategy="every_save",  # or "end", "checkpoint", "all_checkpoints"
        hub_token=os.getenv("HF_TOKEN"),
    )

    trainer = SiglipQwenTrainer(
        model=vlm_model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=data_collator,
        compute_metrics=make_json_compute_metrics(tokenizer),
        preprocess_logits_for_metrics=preprocess_logits_for_metrics
    )

    trainer.train()

    # NEW: final model saved into the volume
    save_dir = RESULTS_DIR / "siglip-qwen-vlm-final"
    save_dir.mkdir(parents=True, exist_ok=True)
    vlm_model.save_pretrained(save_dir)  # writes config.json + projector.bin

    api = HfApi(token=os.getenv("HF_TOKEN"))
    api.create_repo("Vigen1/siglip-qwen-vlm", exist_ok=True)
    api.upload_folder(
        folder_path=str(save_dir),
        repo_id="Vigen1/siglip-qwen-vlm",
        repo_type="model",
    )

    # NEW: persist all writes under /results into the Modal Volume
    results_volume.commit()
    print(f"Saved final model to {save_dir} (inside Modal volume 'siglip-qwen-results').")


# 3) Modal GPU function that calls your training
@app.function(
    image=image,
    gpu="A100",          # or "L4" / "T4" depending on what you want
    timeout=60 * 60 * 1,  # 1 hour; change if needed
    secrets=[
        modal.Secret.from_name("wandb-api-key"),
        modal.Secret.from_name("hf_token"),
    ],
    volumes={str(RESULTS_DIR): results_volume},  # NEW: mount the volume
)
def train_vlm_remote():
    run_training()


# 4) Local entry that triggers the remote run
@app.local_entrypoint()
def main():
    train_vlm_remote.remote()

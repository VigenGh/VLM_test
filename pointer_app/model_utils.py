import os
import torch
import torch.nn as nn

from typing import Literal, Sequence

from transformers import (
    PretrainedConfig,
    PreTrainedModel,
    SiglipVisionModel,
    AutoModelForCausalLM,
    AutoTokenizer,
)

from huggingface_hub import hf_hub_download
from transformers import Trainer


AttnImplementation = Literal["sdpa", "flash_attention_2", "eager"]


def _resolve_attn_implementation() -> AttnImplementation:
    """Resolve attention implementation from env with safe fallback.

    Returns:
        Attention implementation string understood by `transformers` model loaders.
    """
    raw = os.getenv("VIGEN_ATTN_IMPL", "sdpa").strip().lower()
    if raw in {"sdpa", "flash_attention_2", "eager"}:
        chosen: AttnImplementation = raw  # type: ignore[assignment]
    else:
        chosen = "sdpa"

    # If user asked for FlashAttention2 but it's not installed, fall back to SDPA.
    if chosen == "flash_attention_2":
        try:
            import flash_attn  # noqa: F401  # pyright: ignore[reportMissingImports]
        except Exception:
            print(
                "[model_utils] VIGEN_ATTN_IMPL=flash_attention_2 but `flash_attn` "
                "is not available; falling back to SDPA."
            )
            chosen = "sdpa"

    return chosen


def apply_lora_to_causal_lm(
    llm: PreTrainedModel,
    *,
    include_mlp: bool,
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: Sequence[str] | None = None,
) -> PreTrainedModel:
    """Wrap a causal LM with PEFT LoRA adapters.

    This is intended for decoder-style LMs (e.g., Qwen/Llama/Mistral) where:
    - attention projections commonly use: q_proj, k_proj, v_proj, o_proj
    - MLP projections commonly use: gate_proj, up_proj, down_proj

    The function validates the requested `target_modules` against the actual
    module names present in the model to avoid silent misconfiguration.

    Args:
        llm: Base causal language model (e.g., `AutoModelForCausalLM`).
        include_mlp: If True, also target MLP/feed-forward projections.
        r: LoRA rank.
        lora_alpha: LoRA scaling factor.
        lora_dropout: LoRA dropout probability.
        target_modules: Optional explicit list of module name suffixes to target.
            If provided, `include_mlp` is ignored.

    Returns:
        The LoRA-wrapped model (a PEFT `PeftModel`), typed as `PreTrainedModel`.

    Raises:
        ModuleNotFoundError: If `peft` is not installed.
        ValueError: If none of the requested target modules exist in `llm`.
    """
    try:
        from peft import (  # pyright: ignore[reportMissingImports]
            LoraConfig,
            TaskType,
            get_peft_model,
        )
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "LoRA requested but `peft` is not installed. "
            "Install it with: `pip install peft` (or add it to your environment)."
        ) from e

    requested: list[str]
    if target_modules is not None:
        requested = list(target_modules)
    else:
        requested = ["q_proj", "k_proj", "v_proj", "o_proj"]
        if include_mlp:
            requested += ["gate_proj", "up_proj", "down_proj"]

    # PEFT matches by module name suffix; validate we actually have these.
    module_names = [name for name, _ in llm.named_modules()]
    present = [
        t
        for t in requested
        if any(name == t or name.endswith(f".{t}") for name in module_names)
    ]
    if not present:
        # Give a small, actionable hint without dumping huge lists.
        sample_suffixes = sorted({n.split(".")[-1] for n in module_names})[:50]
        raise ValueError(
            "None of the requested LoRA target modules were found in the LLM. "
            f"Requested={requested}. "
            f"Sample module name suffixes in this model={sample_suffixes}. "
            "Pass an explicit `target_modules=[...]` list that matches your model."
        )

    peft_config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=present,
    )
    lora_llm = get_peft_model(llm, peft_config)

    # Helpful visibility in logs.
    if hasattr(lora_llm, "print_trainable_parameters"):
        lora_llm.print_trainable_parameters()
    else:
        trainable = sum(p.numel() for p in lora_llm.parameters() if p.requires_grad)
        total = sum(p.numel() for p in lora_llm.parameters())
        pct = (100.0 * trainable / max(1, total))
        print(f"[model_utils] Trainable params: {trainable} / {total} ({pct:.4f}%)")

    return lora_llm

class SiglipQwenTrainer(Trainer):
    def save_model(self, output_dir: str | None = None, _internal_call: bool = False):
        if output_dir is None:
            output_dir = self.args.output_dir

        os.makedirs(output_dir, exist_ok=True)

        # unwrap DDP / DataParallel if needed
        model = self.model
        if hasattr(model, "module"):
            model = model.module

        # call *your* save_pretrained
        if hasattr(model, "save_pretrained"):
            print(f"Saving model to {output_dir}")
            model.save_pretrained(output_dir)
        else:
            print(f"Saving model to {output_dir} failed")
            # fallback: standard behavior
            return super().save_model(output_dir, _internal_call=_internal_call)
# ----------------------------
# Config
# ----------------------------

class SiglipQwenConfig(PretrainedConfig):
    """
    Configuration for SigLIP + Qwen VLM.

    We store:
      - HF ID for vision model
      - HF ID for LLM
      - hidden sizes for projector
    """

    model_type = "siglip_qwen"

    def __init__(
        self,
        vision_model_name: str = "google/siglip-base-patch16-224",
        llm_model_name: str = "Qwen/Qwen3-0.6B",
        vision_dim: int = 1152,
        llm_dim: int = 1024,  # adjust to your Qwen3 size (e.g. 896, 1536, etc.)
        use_cls_token: bool = True,
        tokenizer_name_or_path: str | None = None,
        vocab_size: int | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.vision_model_name = vision_model_name
        self.llm_model_name = llm_model_name
        self.vision_dim = vision_dim
        self.llm_dim = llm_dim
        self.use_cls_token = use_cls_token
        # IMPORTANT: Config must be JSON-serializable (Trainer/W&B/save_pretrained).
        # Never store a live tokenizer object here.
        self.tokenizer_name_or_path = tokenizer_name_or_path
        self.vocab_size = vocab_size

# ----------------------------
# Projector
# ----------------------------

class ImageProjector(nn.Module):
    """
    Simple MLP that maps SigLIP vision tokens (D_v) to LLM hidden size (D_l).

    Works on sequences: (B, N_v, D_v) -> (B, N_v, D_l).
    """

    def __init__(self, vision_dim: int, llm_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(vision_dim, llm_dim),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim),
        )

    def forward(self, vision_tokens: torch.Tensor) -> torch.Tensor:
        # vision_tokens: (B, N_v, D_v)
        return self.mlp(vision_tokens)


# ----------------------------
# Model
# ----------------------------

class SiglipQwenForCausalLM(PreTrainedModel):
    """
    VLM model that:
      - Encodes image with SigLIP -> sequence of vision tokens
      - Projects vision tokens to LLM hidden size
      - Concatenates [vision tokens, text tokens] and feeds into Qwen

    Forward signature matches Trainer expectations:
      forward(pixel_values, input_ids, attention_mask, labels)
    """

    config_class = SiglipQwenConfig

    def __init__(self, config: SiglipQwenConfig):
        super().__init__(config)

        # 1) Load base models from their HF ids
        attn_impl = _resolve_attn_implementation()
        if torch.cuda.is_available():
            # Enable PyTorch SDPA fastpaths. When `attn_implementation="sdpa"`,
            # PyTorch will pick FlashAttention kernels when constraints are met.
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
            # Keep math enabled as a safe fallback when Flash kernels are not applicable.
            torch.backends.cuda.enable_math_sdp(True)

        self.vision_model = SiglipVisionModel.from_pretrained(
            config.vision_model_name,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            attn_implementation=attn_impl,
        )
        self.llm = AutoModelForCausalLM.from_pretrained(
            config.llm_model_name,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            attn_implementation=attn_impl,
        )
        if config.vocab_size is None:
            raise ValueError(
                "`SiglipQwenConfig.vocab_size` is required (pass `vocab_size=len(tokenizer)` "
                "when building the config)."
            )
        self.llm.resize_token_embeddings(config.vocab_size)
        # Disable KV cache + enable checkpointing to cut activation memory during training
        # self.llm.gradient_checkpointing_enable()

        # 2) Projector
        self.projector = ImageProjector(
            vision_dim=config.vision_dim,
            llm_dim=config.llm_dim,
        )

        # Optional: freeze vision + llm; only train projector initially
        for p in self.vision_model.parameters():
            p.requires_grad = False
        for p in self.llm.parameters():
            p.requires_grad = False

        # PreTrainedModel hook (initializes weights of any new modules etc.)
        self.post_init()

    # ------------------------
    # Forward
    # ------------------------
    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor = None,
        labels: torch.Tensor = None,
        **kwargs,
    ):
        """
        pixel_values: (B, 3, H, W) from SigLIP processor
        input_ids: (B, T) from Qwen tokenizer
        attention_mask: (B, T)
        labels: (B, T) – we will extend with -100 for vision tokens
        """

        device = input_ids.device

        # 1) Vision encoder
        vision_outputs = self.vision_model(pixel_values=pixel_values)
        vision_tokens = vision_outputs.last_hidden_state  # (B, N_v, D_v)

        if not self.config.use_cls_token:
            # drop CLS token if desired
            vision_tokens = vision_tokens[:, 1:, :]

        # 2) Project to LLM hidden size
        vision_embeds = self.projector(vision_tokens)  # (B, N_v, D_l)

        # 3) Text embeddings from Qwen
        text_embeds = self.llm.model.embed_tokens(input_ids)  # (B, T, D_l)

        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)

        B, N_v, _ = vision_embeds.size()
        _, T, _ = text_embeds.size()

        # 4) Build full sequence & mask
        vision_mask = torch.ones((B, N_v), dtype=attention_mask.dtype, device=device)

        inputs_embeds = torch.cat([vision_embeds, text_embeds], dim=1)      # (B, N_v+T, D_l)
        full_attention_mask = torch.cat([vision_mask, attention_mask], dim=1)  # (B, N_v+T)

        # 5) Labels: ignore loss on vision tokens (prefix)
        full_labels = None
        if labels is not None:
            ignore_prefix = torch.full(
                (B, N_v),
                fill_value=-100,
                dtype=labels.dtype,
                device=device,
            )
            full_labels = torch.cat([ignore_prefix, labels], dim=1)  # (B, N_v+T)


        # 6) Delegate to LLM
        outputs = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=full_attention_mask,
            labels=full_labels,
            **kwargs,
        )

        return outputs

    # ------------------------
    # Generation (simple)
    # ------------------------
    @torch.no_grad()
    def generate(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int = 64,
        **kwargs,
    ) -> torch.LongTensor:
        """
        Minimal generate: builds [vision_embeds, text_embeds] and delegates to LLM.
        Requires `input_ids`; does not manage BOS/PAD defaults or sampling knobs.
        """
        device = input_ids.device

        # Encode image -> vision tokens
        vision_outputs = self.vision_model(pixel_values=pixel_values)
        vision_tokens = vision_outputs.last_hidden_state  # (B, N_v, D_v)
        if not self.config.use_cls_token:
            vision_tokens = vision_tokens[:, 1:, :]

        # Project to LLM hidden size
        vision_embeds = self.projector(vision_tokens)  # (B, N_v, D_l)

        # Text embeddings from LLM
        text_embeds = self.llm.model.embed_tokens(input_ids)  # (B, T, D_l)

        # Build attention masks
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)

        B, N_v, _ = vision_embeds.size()
        vision_mask = torch.ones((B, N_v), dtype=attention_mask.dtype, device=device)

        # Concatenate embeddings and masks
        inputs_embeds = torch.cat([vision_embeds, text_embeds], dim=1)  # (B, N_v+T, D_l)
        full_attention_mask = torch.cat([vision_mask, attention_mask], dim=1)  # (B, N_v+T)

        # Delegate to underlying LLM
        return self.llm.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=full_attention_mask,
            max_new_tokens=max_new_tokens,
            **kwargs,
        )

    # ------------------------
    # Saving
    # ------------------------
    def save_pretrained(self, save_directory: str, **kwargs):
        """
        Custom save:
          - Save config (with HF ids for vision + llm)
          - Save ONLY projector weights as 'projector.bin'
          - If the LLM is a PEFT/LoRA model, also save adapters to 'llm_lora/'

        We do NOT save the full LLM / vision weights here; they are always
        loaded from their original HF repositories using config.vision_model_name
        and config.llm_model_name.
        """

        os.makedirs(save_directory, exist_ok=True)

        # 1) Save config
        self.config.save_pretrained(save_directory)

        # 2) Save projector weights
        projector_path = os.path.join(save_directory, "projector.bin")
        torch.save(self.projector.state_dict(), projector_path)

        # 3) Save LoRA adapters if present (parameter-efficient fine-tuning).
        if getattr(self.llm, "peft_config", None) is not None:
            lora_dir = os.path.join(save_directory, "llm_lora")
            os.makedirs(lora_dir, exist_ok=True)
            self.llm.save_pretrained(lora_dir)

        # If you ever fine-tune Qwen or SigLIP, you can uncomment these lines
        # to save their weights too:
        #
        # self.llm.save_pretrained(os.path.join(save_directory, "llm"))
        # self.vision_model.save_pretrained(os.path.join(save_directory, "vision"))

    # ------------------------
    # Loading
    # ------------------------
    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str,
        subfolder: str = None,
        config: "SiglipQwenConfig | None" = None,
        **kwargs,
    ):
        # 1) Load config (works with local dir or HF repo id)
        if config is None:
            config = SiglipQwenConfig.from_pretrained(pretrained_model_name_or_path)

        print("config", config)

        # 2) Build model (loads base SigLIP + Qwen from their HF ids)
        model = cls(config)

        # 3) Find projector.bin (local dir OR HF Hub)
        projector_path = None

        # Case A: local folder
        if os.path.isdir(pretrained_model_name_or_path):
            candidate = os.path.join(pretrained_model_name_or_path, "projector.bin")
            if os.path.exists(candidate):
                projector_path = candidate

        # Case B: HF Hub repo id
        if projector_path is None:
            try:
                projector_path = hf_hub_download(
                    repo_id=pretrained_model_name_or_path,
                    filename="projector.bin",
                    subfolder=subfolder
                )
            except Exception as e:
                print("error", e)
                projector_path = None

        # 4) Load projector weights if found
        if projector_path is not None:
            state = torch.load(projector_path, map_location="cpu")
            missing, unexpected = model.projector.load_state_dict(state, strict=False)
            if missing or unexpected:
                print(
                    f"[SiglipQwenForCausalLM.from_pretrained] "
                    f"Projector loaded with missing keys {missing} and unexpected keys {unexpected}."
                )
        else:
            print(
                f"[SiglipQwenForCausalLM.from_pretrained] "
                f"No projector.bin found for {pretrained_model_name_or_path}, "
                f"using randomly initialized projector."
            )

        # 5) Best-effort: load LoRA adapters if they exist (local or hub).
        # This keeps base weights coming from config.llm_model_name, while restoring
        # the learned adapters when present.
        try:
            from peft import PeftModel  # pyright: ignore[reportMissingImports]

            # Local: <path>[/<subfolder>]/llm_lora
            local_root = pretrained_model_name_or_path
            if subfolder is not None and os.path.isdir(os.path.join(local_root, subfolder)):
                local_root = os.path.join(local_root, subfolder)
            local_lora_dir = os.path.join(local_root, "llm_lora")
            if os.path.isdir(local_lora_dir):
                model.llm = PeftModel.from_pretrained(model.llm, local_lora_dir)
            else:
                # Hub: repo_id with subfolder support (if adapters were uploaded)
                lora_subfolder = "llm_lora" if subfolder is None else f"{subfolder}/llm_lora"
                model.llm = PeftModel.from_pretrained(
                    model.llm,
                    pretrained_model_name_or_path,
                    subfolder=lora_subfolder,
                )
        except Exception:
            # No PEFT installed, or no adapters available. That's OK.
            pass

        return model
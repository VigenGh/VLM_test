import os
import torch
import torch.nn as nn

from transformers import (
    PretrainedConfig,
    PreTrainedModel,
    SiglipVisionModel,
    AutoModelForCausalLM,
)

from huggingface_hub import hf_hub_download
from transformers import Trainer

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
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.vision_model_name = vision_model_name
        self.llm_model_name = llm_model_name
        self.vision_dim = vision_dim
        self.llm_dim = llm_dim
        self.use_cls_token = use_cls_token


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
        self.vision_model = SiglipVisionModel.from_pretrained(
            config.vision_model_name
        )
        self.llm = AutoModelForCausalLM.from_pretrained(
            config.llm_model_name
        )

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
                )
            except Exception as e:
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

        return model
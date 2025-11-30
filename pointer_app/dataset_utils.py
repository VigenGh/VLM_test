from dataclasses import dataclass
from typing import List, Dict, Any

from transformers import AutoProcessor
from transformers import AutoTokenizer

@dataclass
class DataCollatorVLM:
    tokenizer: AutoTokenizer
    vision_processor: AutoProcessor
    max_length: int = 512

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        # 1) Images and texts from HF dataset
        images = []
        texts = []
        prompts_len = []
        question = ""
        for f in features:
            img = f["image"]
            # ensure PIL image
            if not hasattr(img, "convert"):
                # if it’s a numpy array, convert manually
                from PIL import Image
                img = Image.fromarray(img)
            img = img.convert("RGB")
            images.append(img)
            texts.append(f["labels"])
            if question == "":
                question = f["question"]
        vision_inputs = self.vision_processor(
            images=images,
            return_tensors="pt"
        )

        # 2) Text tokenization
        tokenized = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        )

        prompt_tokenized = self.tokenizer(
            question,
            return_tensors="pt",
            padding=False,
            truncation=False,
        )

        len_prompt = len(prompt_tokenized.input_ids[0])
        input_ids = tokenized.input_ids
        attention_mask = tokenized.attention_mask
        labels = input_ids.clone()
        labels[:, :len_prompt] = -100

        return {
            "pixel_values": vision_inputs["pixel_values"],  # (B, 3, H, W)
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

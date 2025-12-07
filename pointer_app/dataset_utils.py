from dataclasses import dataclass
from typing import List, Dict, Any

import torch
from transformers import AutoProcessor, AutoTokenizer

IGNORE_INDEX = -100


@dataclass
class DataCollatorVLM:
    tokenizer: AutoTokenizer
    vision_processor: AutoProcessor
    max_length: int = 512

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        # 1) Collect images and texts
        images = []
        texts = []
        for f in features:
            img = f["image"]
            if not hasattr(img, "convert"):
                from PIL import Image
                img = Image.fromarray(img)
            img = img.convert("RGB")
            images.append(img)

            # assume f["labels"] is the full text (prompt + answer if you want)
            texts.append(f["labels"])

        # 2) Vision inputs
        vision_inputs = self.vision_processor(
            images=images,
            return_tensors="pt",
        )

        # 3) Tokenize texts WITHOUT specials (we’ll add BOS/EOS ourselves)
        tokenized = self.tokenizer(
            texts,
            add_special_tokens=False,
            padding=False,
            truncation=True,
            max_length=self.max_length - 2,  # reserve space for BOS + EOS
        )

        bos_id = self.tokenizer.bos_token_id
        eos_id = self.tokenizer.eos_token_id
        pad_id = self.tokenizer.pad_token_id
        assert bos_id is not None, "Set tokenizer.bos_token_id first"
        assert eos_id is not None, "Set tokenizer.eos_token_id first"
        assert pad_id is not None, "Set tokenizer.pad_token_id first"

        # 4) Build input_ids: [BOS] + text + [EOS]
        input_ids_list = []
        for ids in tokenized["input_ids"]:
            if not isinstance(ids, list):
                ids = ids.tolist()
            ids = ids[: self.max_length - 2]  # safety
            seq = [bos_id] + ids + [eos_id]
            input_ids_list.append(seq)

        # 5) Pad to batch (right padding)
        padded = self.tokenizer.pad(
            {"input_ids": input_ids_list},
            padding="longest",
            max_length=self.max_length,
            return_tensors="pt",
        )

        input_ids = padded["input_ids"]           # (B, T)
        attention_mask = padded["attention_mask"] # (B, T)

        # 6) Build labels as left-shifted input_ids
        #
        # input_ids: [BOS, t1, t2, t3, EOS, PAD, PAD, ...]
        # labels:    [t1,  t2, t3, EOS, ?,   ?,   ...]
        #
        # Then set last position (and any padding) to -100.
        labels = input_ids.clone()

        # shift left
        labels[:, :-1] = input_ids[:, 1:]
        labels[:, -1] = IGNORE_INDEX  # last token has no target

        

        # ignore padding positions
        labels = labels.masked_fill(attention_mask == 0, IGNORE_INDEX)

        return {
            "pixel_values": vision_inputs["pixel_values"],  # (B, 3, H, W)
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

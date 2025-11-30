from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from model_utils import SiglipQwenConfig, SiglipQwenForCausalLM
from transformers import AutoProcessor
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
    example["question"] = f"User: {question}"
    example["labels"] = f"USER: {question}\nASSISTANT: {answer}"
    return example
model_name = "Vigen1/siglip-qwen-vlm"
tokenizer_name = "Qwen/Qwen3-0.6B"

vision_model_id = "google/siglip-so400m-patch14-384"
vision_processor = AutoProcessor.from_pretrained(vision_model_id)
tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
config = SiglipQwenConfig.from_pretrained(model_name)
vlm_model = SiglipQwenForCausalLM.from_pretrained(
        "Vigen1/siglip-qwen-vlm",
        config=config
    )


eval_ds = load_dataset("Metric-AI/icdar_sroie", split="validation")
eval_ds = eval_ds.map(build_text)

for item in eval_ds:
    model_inputs = tokenizer(
        item["question"], 
        return_tensors="pt"
    ).to(vlm_model.device)

    print(item)

    vision_inputs = vision_processor(
        images=item["image"],
        return_tensors="pt",
    )
    pixel_values = vision_inputs["pixel_values"].to(vlm_model.device)
    # or: pixel_values = vision_inputs.pixel_values.to(vlm_model.device)

    output = vlm_model.generate(
        pixel_values=pixel_values,                  # <- now a tensor (B, 3, H, W)
        input_ids=model_inputs.input_ids,
        attention_mask=model_inputs.attention_mask,
        max_new_tokens=512,
    )

    print(output)
    print(tokenizer.decode(output[0], skip_special_tokens=True))
    break

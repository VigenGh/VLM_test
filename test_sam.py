from PIL import Image
import torch
from transformers import Sam3VisionModel, Sam3Processor

device = "cuda" if torch.cuda.is_available() else "cpu"

vision_model = Sam3VisionModel.from_pretrained("facebook/sam3").to(device)
processor = Sam3Processor.from_pretrained("facebook/sam3")

image = Image.open("/home/metric/Desktop/Vigen/argus/6_with_frames_frame_0.jpg").convert("RGB")

# ✅ Only use the image processor, skip the tokenizer (no text needed)
image_inputs = processor.image_processor(images=image, return_tensors="pt")
pixel_values = image_inputs["pixel_values"].to(device)

with torch.no_grad():
    vision_outputs = vision_model(pixel_values=pixel_values)

# Typically:
vision_feats = vision_outputs.last_hidden_state  # (B, seq_len, hidden_dim)
print(vision_feats.shape)

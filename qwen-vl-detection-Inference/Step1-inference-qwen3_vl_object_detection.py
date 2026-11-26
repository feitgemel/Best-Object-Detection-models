# ==============================================================================
# STEP 1: Environment Setup & Suppressing Internal Warnings
# ==============================================================================
### Import core libraries for file handling, JSON parsing, and math.
import os
import json
import warnings
from typing import Optional

### Import PyTorch, Computer Vision, and Hugging Face modules.
import numpy as np
import torch
import supervision as sv
import matplotlib.pyplot as plt
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from qwen_vl_utils import process_vision_info


# ==============================================================================
# STEP 2: Load the Qwen3-VL Model & Image Processor
# ==============================================================================
### Select the lightweight 2B Vision-Language model (fits easily in 8GB VRAM).
MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"

### Define dynamic image resolution limits in multiples of 32x32 patches.
MIN_PIXELS = 256 * 32 * 32
MAX_PIXELS = 1280 * 32 * 32

### Load the processor to handle text tokenization and image resizing.
processor = AutoProcessor.from_pretrained(
    MODEL_ID,
    size={"shortest_edge": MIN_PIXELS, "longest_edge": MAX_PIXELS}
)

### Load the model in bfloat16 precision and map it automatically to the GPU.
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    dtype=torch.bfloat16,
    device_map="auto"
)


# ==============================================================================
# STEP 3: Define the Zero-Shot Inference Function
# ==============================================================================
def run_qwen_vl_inference(
    model,
    processor,
    image: Image.Image,
    prompt: str,
    system_message: Optional[str] = None,
    max_new_tokens: int = 1024,
) -> str:
    ### Build the conversation payload combining the input image and text prompt.
    messages = []
    if system_message:
        messages.append({"role": "system", "content": system_message})
    
    messages.append({
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt},
        ],
    })

    ### Format the chat template and extract processed vision tensors.
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)

    ### Tokenize text and images into PyTorch tensors on the CUDA GPU.
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to("cuda")

    ### Generate the model's response without storing training gradients.
    with torch.inference_mode():
        generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
    
    ### Slice out the input prompt tokens so only the new answer remains.
    generated_ids_trimmed = [
        out_ids[len(in_ids):] 
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    
    ### Decode token IDs back into a clean JSON string.
    response = processor.batch_decode(
        generated_ids_trimmed, 
        skip_special_tokens=True, 
        clean_up_tokenization_spaces=False
    )[0]

    return response


# ==============================================================================
# STEP 4: Define the JSON Coordinate Parser
# ==============================================================================
def parse_qwen_detections(
    response: str, 
    resolution_wh: tuple[int, int]
) -> sv.Detections:
    ### Strip Markdown code fences to isolate the raw JSON array.
    clean_json = response.replace("```json", "").replace("```", "").strip()
    
    try:
        data = json.loads(clean_json)
    except json.JSONDecodeError:
        print("Error parsing JSON from model response:", response)
        return sv.Detections.empty()

    if not data:
        return sv.Detections.empty()

    w, h = resolution_wh
    xyxy = []
    labels = []

    ### Rescale Qwen's normalized coordinates (0-1000) to actual image pixels.
    for item in data:
        if "bbox_2d" in item and len(item["bbox_2d"]) == 4:
            x1, y1, x2, y2 = item["bbox_2d"]
            xyxy.append([
                (x1 / 1000.0) * w,
                (y1 / 1000.0) * h,
                (x2 / 1000.0) * w,
                (y2 / 1000.0) * h
            ])
            labels.append(item.get("label", "object"))

    if not xyxy:
        return sv.Detections.empty()

    ### Return a structured supervision Detections object.
    return sv.Detections(
        xyxy=np.array(xyxy, dtype=np.float32),
        data={"class_name": np.array(labels)}
    )


# ==============================================================================
# STEP 5: Define the Bounding Box Annotator
# ==============================================================================
def annotate_image(image: Image.Image, detections: sv.Detections) -> Image.Image:
    ### Calculate optimal font size and box thickness based on image resolution.
    annotated = image.copy()
    text_scale = sv.calculate_optimal_text_scale(resolution_wh=annotated.size)
    thickness = sv.calculate_optimal_line_thickness(resolution_wh=annotated.size)

    ### Configure box and smart label annotators from supervision.
    box_annotator = sv.BoxAnnotator(
        color_lookup=sv.ColorLookup.INDEX, 
        thickness=thickness
    )
    label_annotator = sv.LabelAnnotator(
        color_lookup=sv.ColorLookup.INDEX,
        text_color=sv.Color.BLACK,
        text_scale=text_scale,
        text_thickness=max(1, thickness - 1),
        smart_position=True
    )

    ### Draw boxes and text labels onto the image copy.
    annotated = box_annotator.annotate(annotated, detections)
    annotated = label_annotator.annotate(annotated, detections)
    return annotated


# ==============================================================================
# STEP 6: Define the End-to-End Detection & Visualization Pipeline
# ==============================================================================
def detect_and_visualize(
    image_path: str, 
    prompt: str, 
    system_message: Optional[str] = None,
    output_path: Optional[str] = None,
    show_plot: bool = True
) -> Image.Image:
    # --- [EXECUTION 1]: Load and prepare the input image ---
    ### Open image and convert to RGB (prevents errors with PNG alpha channels).
    image = Image.open(image_path).convert("RGB")
    resolution_wh = image.size

    # --- [EXECUTION 2]: Run Step 3 (Model Inference) ---
    ### Send image and prompt to Qwen3-VL and print raw JSON coordinates.
    response = run_qwen_vl_inference(
        model=model,
        processor=processor,
        image=image,
        prompt=prompt,
        system_message=system_message
    )
    print("Model response:\n", response)

    # --- [EXECUTION 3]: Run Step 4 (Parse JSON Coordinates) ---
    ### Convert normalized 0-1000 coordinates into pixel bounding boxes.
    detections = parse_qwen_detections(response=response, resolution_wh=resolution_wh)

    # --- [EXECUTION 4]: Run Step 5 (Annotate Image) ---
    ### Draw bounding boxes and labels onto the image.
    annotated_image = annotate_image(image=image, detections=detections)
    
    # --- [EXECUTION 5]: Save and Display Results ---
    ### Save the annotated output image to disk.
    if output_path:
        annotated_image.save(output_path)
        print(f"Saved to {output_path}")

    ### Display the original and annotated images side-by-side.
    if show_plot:
        fig, axes = plt.subplots(1, 2, figsize=(14, 7))
        axes[0].imshow(image)
        axes[0].set_title("Original")
        axes[0].axis("off")

        axes[1].imshow(annotated_image)
        axes[1].set_title("Qwen3-VL Detections")
        axes[1].axis("off")

        plt.tight_layout()
        plt.show()
        
    return annotated_image





# ==============================================================================
# STEP 7: Run the Complete Pipeline on a Test Image
# ==============================================================================
if __name__ == "__main__":
    ### Define the target image, zero-shot detection prompt, and output path.
    detect_and_visualize(
        image_path="chairs.PNG",
        prompt=(
            "Locate every chair in the image and output their coordinates "
            "in JSON format with 'bbox_2d' and 'label'."
        ),
        output_path="output_chairs.jpg",
        show_plot=True
    )



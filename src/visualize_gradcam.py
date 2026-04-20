import os
import argparse
from PIL import Image
import torch
import numpy as np
from torchvision import transforms
import matplotlib.pyplot as plt

from .model import build_model
from .gradcam import GradCAM
from .nlp_symptoms import analyze_symptoms
from .fusion import fuse


def overlay_heatmap(img: Image.Image, mask: np.ndarray, cmap="jet", alpha: float = 0.4) -> Image.Image:
    import matplotlib.cm as cm

    heatmap = cm.get_cmap(cmap)(mask)[:, :, :3]
    heatmap = (heatmap * 255).astype('uint8')
    heatmap = Image.fromarray(heatmap).resize(img.size, resample=Image.BILINEAR)
    return Image.blend(img.convert('RGB'), heatmap, alpha)


def save_pil_with_matplotlib(img: Image.Image, out_path: str, dpi: int = 300) -> None:
    """Save a PIL image using matplotlib to allow dpi and bbox control."""
    arr = np.asarray(img)
    fig = plt.figure(frameon=False)
    h, w = arr.shape[:2]
    fig.set_size_inches(w / dpi, h / dpi)
    ax = plt.Axes(fig, [0, 0, 1, 1])
    ax.set_axis_off()
    fig.add_axes(ax)
    ax.imshow(arr)
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    plt.savefig(out_path, dpi=dpi, bbox_inches='tight', pad_inches=0)
    plt.close(fig)


def main(data_root="data/xray", model_path="model.pth", device="cpu", symptoms_text: str = ""):
    # Build model and load weights
    model = build_model(num_classes=2, pretrained=False, freeze_backbone=True, device=device)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
    else:
        print("No model.pth found; please run training first.")
        return

    # Pick an image from val/ (or test/) folder
    val_dir = os.path.join(data_root, "val")
    if not os.path.exists(val_dir):
        val_dir = os.path.join(data_root, "test")

    # Find first image
    sample_img_path = None
    for root, _, files in os.walk(val_dir):
        for f in files:
            if f.lower().endswith(('png', 'jpg', 'jpeg')):
                sample_img_path = os.path.join(root, f)
                break
        if sample_img_path:
            break

    if sample_img_path is None:
        print("No images found in val/test folder.")
        return

    img = Image.open(sample_img_path).convert('RGB')
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])


    input_tensor = transform(img).unsqueeze(0)

    # --- Image prediction (softmax probabilities) ---
    model.eval()
    with torch.no_grad():
        outputs = model(input_tensor.to(device))
        if outputs.dim() == 1:
            # single logit vector
            outputs = outputs.unsqueeze(0)
        probs = torch.softmax(outputs, dim=1)
        pred_idx = int(probs.argmax(dim=1).item())
        pred_conf = float(probs[0, pred_idx].item())

    # Derive class names from val directory (keeps code dataset-structure agnostic)
    class_names = sorted([d for d in os.listdir(val_dir) if os.path.isdir(os.path.join(val_dir, d))])
    img_condition = class_names[pred_idx] if pred_idx < len(class_names) else f"class_{pred_idx}"
    image_result = {
        "condition": img_condition,
        "confidence": float(round(pred_conf, 3)),
        "explanation": f"Image model predicted '{img_condition}' with prob={pred_conf:.3f}.",
    }

    # --- Symptom reasoning ---
    symptom_result = analyze_symptoms(symptoms_text)

    # --- Fusion ---
    fused = fuse(image_result, symptom_result)

    # Print requested outputs
    print("Image prediction:")
    print(f" - Condition: {image_result['condition']} (confidence={image_result['confidence']:.3f})")
    print(f" - Explanation: {image_result['explanation']}")

    print("\nSymptom-based reasoning (NLP):")
    print(f" - Extracted symptoms: {', '.join(symptom_result.get('extracted_symptoms', [])) or 'none'}")
    print(f" - Condition: {symptom_result['condition']} (confidence={symptom_result['confidence']:.3f})")
    print(f" - Explanation: {symptom_result['explanation']}")

    print("\nFinal fused decision:")
    print(f" - Condition: {fused['condition']} (confidence={fused['confidence']:.3f})")
    print(f" - Explanation: {fused['explanation']}")

    if fused.get('red_flag'):
        print('\nSAFETY WARNING: Red-flag triggered — urgent clinical assessment recommended.')

    # --- Grad-CAM generation and save ---
    cam = GradCAM(model, device=device)
    mask = cam.generate_cam(input_tensor)
    mask_np = mask.numpy()

    out = overlay_heatmap(img.resize((224, 224)), mask_np)
    out_path = os.path.join('static', f'gradcam.png')
    save_pil_with_matplotlib(out, out_path, dpi=300)
    print('\nSaved gradcam at', out_path)
    return {
        "image_result": image_result,
        "symptom_result": symptom_result,
        "fused": fused,
        "gradcam_path": out_path,
    }


def diagnose(image_path: str = None, image_bytes: bytes = None, data_root: str = "data/xray", model_path: str = "model.pth", device: str = "cpu", symptoms_text: str = "") -> dict:
    """Programmatic API for diagnosis used by the lightweight FastAPI wrapper.

    Accepts either `image_path` or raw `image_bytes`. Returns a dictionary with
    the same keys printed by the CLI plus the path to the saved Grad-CAM image.
    """
    # Build model and load weights (same as CLI main)
    model = build_model(num_classes=2, pretrained=False, freeze_backbone=True, device=device)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
    else:
        raise FileNotFoundError("No model.pth found; please run training first.")

    # Load image from provided path or bytes; if none provided, pick first from val/test
    if image_bytes is not None:
        from io import BytesIO
        img = Image.open(BytesIO(image_bytes)).convert('RGB')
    elif image_path is not None:
        img = Image.open(image_path).convert('RGB')
    else:
        val_dir = os.path.join(data_root, "val")
        if not os.path.exists(val_dir):
            val_dir = os.path.join(data_root, "test")
        sample_img_path = None
        for root, _, files in os.walk(val_dir):
            for f in files:
                if f.lower().endswith(('png', 'jpg', 'jpeg')):
                    sample_img_path = os.path.join(root, f)
                    break
            if sample_img_path:
                break
        if sample_img_path is None:
            raise FileNotFoundError("No images found in val/test folder.")
        img = Image.open(sample_img_path).convert('RGB')

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    input_tensor = transform(img).unsqueeze(0)

    # --- Image prediction (softmax probabilities) ---
    model.eval()
    with torch.no_grad():
        outputs = model(input_tensor.to(device))
        if outputs.dim() == 1:
            outputs = outputs.unsqueeze(0)
        probs = torch.softmax(outputs, dim=1)
        pred_idx = int(probs.argmax(dim=1).item())
        pred_conf = float(probs[0, pred_idx].item())

    val_dir = os.path.join(data_root, "val")
    if not os.path.exists(val_dir):
        val_dir = os.path.join(data_root, "test")
    class_names = sorted([d for d in os.listdir(val_dir) if os.path.isdir(os.path.join(val_dir, d))])
    img_condition = class_names[pred_idx] if pred_idx < len(class_names) else f"class_{pred_idx}"
    image_result = {
        "condition": img_condition,
        "confidence": float(round(pred_conf, 3)),
        "explanation": f"Image model predicted '{img_condition}' with prob={pred_conf:.3f}.",
    }

    # --- Symptom reasoning ---
    symptom_result = analyze_symptoms(symptoms_text)

    # --- Fusion ---
    fused = fuse(image_result, symptom_result)

    # --- Grad-CAM generation and save ---
    cam = GradCAM(model, device=device)
    mask = cam.generate_cam(input_tensor)
    mask_np = mask.numpy()

    out = overlay_heatmap(img.resize((224, 224)), mask_np)
    out_path = os.path.join('static', f'gradcam.png')
    save_pil_with_matplotlib(out, out_path, dpi=300)

    return {
        "image_result": image_result,
        "symptom_result": symptom_result,
        "fused": fused,
        "gradcam_path": out_path,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Visualize Grad-CAM and fuse with symptom logic.')
    parser.add_argument('--data_root', type=str, default='data/xray')
    parser.add_argument('--model_path', type=str, default='model.pth')
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--symptoms', type=str, default='', help='Free-text symptoms (e.g. "fever and cough")')
    args = parser.parse_args()

    main(data_root=args.data_root, model_path=args.model_path, device=args.device, symptoms_text=args.symptoms)

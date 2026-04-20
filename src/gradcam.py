import torch
import torch.nn.functional as F
from typing import Optional


class GradCAM:
    """Simple Grad-CAM implementation for PyTorch models.

    Usage:
        cam = GradCAM(model, device='cpu')
        mask = cam.generate_cam(input_tensor, target_class)
    """

    def __init__(self, model: torch.nn.Module, target_layer: Optional[torch.nn.Module] = None, device: str = "cpu"):
        self.model = model
        self.device = device
        self.model.to(self.device)
        self.model.eval()

        # Find a target conv layer if not provided (last Conv2d)
        if target_layer is None:
            for m in reversed(list(self.model.modules())):
                if isinstance(m, torch.nn.Conv2d):
                    target_layer = m
                    break

        if target_layer is None:
            raise ValueError("No Conv2d layer found for Grad-CAM target")

        self.target_layer = target_layer
        self.activations = None
        self.gradients = None

        # hooks
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        # Prefer the newer full backward hook when available; fall back otherwise.
        if hasattr(self.target_layer, "register_full_backward_hook"):
            self.target_layer.register_full_backward_hook(backward_hook)
        else:
            self.target_layer.register_backward_hook(backward_hook)

    def generate_cam(self, input_tensor: torch.Tensor, target_class: Optional[int] = None, batch_index: int = 0) -> torch.Tensor:
        """Generate a CAM mask for a single input tensor (batched with size 1).

        Returns a CPU tensor mask sized like the input spatial dims (H, W), values in [0, 1].
        """
        input_tensor = input_tensor.to(self.device)
        input_tensor.requires_grad = True

        outputs = self.model(input_tensor)

        # Normalize output shape to (N, C) when possible
        if outputs.dim() == 1 and input_tensor.shape[0] == 1:
            outputs = outputs.unsqueeze(0)

        # Choose target class if not provided
        if target_class is None:
            if outputs.dim() == 2:
                target_class = int(outputs[batch_index].argmax().item())
            else:
                target_class = int(outputs.argmax().item())

        # Select the scalar score corresponding to the sample and class
        if outputs.dim() == 2:
            score = outputs[batch_index, target_class]
        else:
            # outputs may be scalar or single-dim per sample
            score = outputs

        self.model.zero_grad()
        score.backward(retain_graph=True)

        # gradients: [N, C, H, W], activations: [N, C, H, W]
        grads = self.gradients
        acts = self.activations

        weights = grads.mean(dim=(2, 3), keepdim=True)  # global average pooling
        gcam = (weights * acts).sum(dim=1, keepdim=True)
        gcam = F.relu(gcam)

        # Upsample to input size
        gcam = F.interpolate(gcam, size=input_tensor.shape[2:], mode='bilinear', align_corners=False)
        gcam = gcam.squeeze().cpu()

        # Normalize to [0,1]
        gcam -= gcam.min()
        if gcam.max() != 0:
            gcam /= gcam.max()

        return gcam

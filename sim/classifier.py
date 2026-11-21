import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from sim.objects import BRICK_SPECS


class BrickConditionClassifier(nn.Module):
    """
    ResNet-18 Condition Classifier for Brick Reclamation.
    Predicts the specific brick class (Brick 1..6) and binary usability (Good vs. Broken).
    Supports single-image inference or multi-view (top + flipped-underside) fusion.
    """
    def __init__(self, num_classes=6, pretrained=False):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        in_features = self.backbone.fc.in_features

        # Replace final FC layer to classify across the 6 brick types (0: Good, 1..5: Damaged)
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(in_features, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes)
        )

        self.preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

    def forward(self, x):
        return self.backbone(x)

    @torch.no_grad()
    def predict_single_view(self, rgb_numpy, device="cpu"):
        """
        Runs inference on a single RGB numpy image (HxWx3).
        Returns: (is_good: bool, pred_mesh_id: int, confidence: float)
        """
        self.eval()
        pil_img = Image.fromarray(rgb_numpy)
        x = self.preprocess(pil_img).unsqueeze(0).to(device)
        logits = self.forward(x)
        probs = torch.softmax(logits, dim=1)[0]

        pred_mesh_id = int(torch.argmax(probs).item())
        is_good = (pred_mesh_id == 0)
        confidence = float(probs[pred_mesh_id].item())
        return is_good, pred_mesh_id, confidence

    @torch.no_grad()
    def predict_multi_view(self, top_rgb, bottom_rgb, device="cpu"):
        """
        Fuses predictions from the top face (wrist camera before lift) and the
        underside face (overview camera during the wrist-flip inspection maneuver).
        Conservative safety rule: a brick is only classified as GOOD (class 0) if
        BOTH faces are predicted as intact Brick 1. If either face shows a crack
        or corner chip (Bricks 2-6), it is rejected to the landfill.
        """
        is_good_top, id_top, conf_top = self.predict_single_view(top_rgb, device=device)
        is_good_bot, id_bot, conf_bot = self.predict_single_view(bottom_rgb, device=device)

        if not is_good_top:
            return False, id_top, conf_top
        if not is_good_bot:
            return False, id_bot, conf_bot
        return True, 0, 0.5 * (conf_top + conf_bot)

    def load_weights_if_available(self, checkpoint_path="data/classifier_weights.pth", device="cpu"):
        if os.path.exists(checkpoint_path):
            self.load_state_dict(torch.load(checkpoint_path, map_location=device))
            self.to(device)
            self.eval()
            print(f"[Classifier] Loaded trained weights from {checkpoint_path}")
            return True
        return False
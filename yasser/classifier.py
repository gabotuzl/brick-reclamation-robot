import os
import sys
import glob
from pathlib import Path
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    from torchvision import models, transforms
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("[Warning] PyTorch/torchvision not installed in .venv yet. Classifier will use fallback mode.")


if TORCH_AVAILABLE:
    class BrickDataset(Dataset):
        """
        Loads wrist/inspection camera images from:
          data/classifier_dataset/good/*.png     -> label 1 (Reusable Brick 1)
          data/classifier_dataset/damaged/*.png  -> label 0 (Damaged Bricks 2..6)
        """
        def __init__(self, root_dir, transform=None):
            self.samples = []
            self.transform = transform

            for label_idx, folder_name in enumerate(["damaged", "good"]):
                folder_path = os.path.join(root_dir, folder_name)
                for img_path in glob.glob(os.path.join(folder_path, "*.png")):
                    self.samples.append((img_path, label_idx))

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx):
            img_path, label = self.samples[idx]
            image = Image.open(img_path).convert("RGB")
            if self.transform:
                image = self.transform(image)
            return image, torch.tensor(label, dtype=torch.long)


    class BrickConditionClassifier(nn.Module):
        """
        Task 1: Pre-trained ResNet-18 Transfer Learning Classifier for Brick Reclamation.
        Classifies camera images into:
          - 0: DAMAGED (Bricks 2..6 -> Dump in crushed/reject pile)
          - 1: GOOD    (Brick 1     -> Sort by length/depth & stack on pallet)
        """
        def __init__(self, pretrained=True, freeze_backbone=True):
            super().__init__()
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            self.backbone = models.resnet18(weights=weights)

            if freeze_backbone and pretrained:
                for name, param in self.backbone.named_parameters():
                    if "layer4" not in name and "fc" not in name:
                        param.requires_grad = False

            in_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Sequential(
                nn.Dropout(0.25),
                nn.Linear(in_features, 64),
                nn.ReLU(inplace=True),
                nn.Linear(64, 2)  # [0: Damaged, 1: Good]
            )

            self.infer_transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
            ])

            self.train_transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.15, contrast=0.15),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
            ])

        def forward(self, x):
            return self.backbone(x)

        @torch.no_grad()
        def predict_image(self, rgb_numpy, device="cpu"):
            self.eval()
            pil_img = Image.fromarray(rgb_numpy)
            x = self.infer_transform(pil_img).unsqueeze(0).to(device)
            logits = self.forward(x)
            probs = torch.softmax(logits, dim=1)[0]
            pred_label = int(torch.argmax(probs).item())
            return (pred_label == 1), float(probs[pred_label].item())

        @torch.no_grad()
        def predict_wrist_and_flip(self, wrist_rgb, flipped_rgb, device="cpu"):
            """Checks both close-up wrist_cam image and post-flip underside image."""
            good_wrist, conf_w = self.predict_image(wrist_rgb, device=device)
            good_flip, conf_f = self.predict_image(flipped_rgb, device=device)
            return (good_wrist and good_flip), 0.5 * (conf_w + conf_f)

        def load_weights_if_available(self, checkpoint_path=None, device="cpu"):
            if checkpoint_path is None:
                checkpoint_path = str(PROJECT_ROOT / "data" / "classifier_weights.pth")
            if os.path.exists(checkpoint_path):
                self.load_state_dict(torch.load(checkpoint_path, map_location=device))
                self.to(device)
                self.eval()
                print(f"[Classifier] Loaded fine-tuned ResNet-18 weights from '{checkpoint_path}'")
                return True
            print(f"[Classifier] Pre-trained ResNet-18 ready (no '{checkpoint_path}' yet; using fallback so Path Planning runs immediately).")
            return False

        def fine_tune(self, dataset_dir=None, save_path=None, epochs=8, batch_size=16, lr=1e-3):
            if dataset_dir is None:
                dataset_dir = str(PROJECT_ROOT / "data" / "classifier_dataset")
            if save_path is None:
                save_path = str(PROJECT_ROOT / "data" / "classifier_weights.pth")

            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.to(device)

            dataset = BrickDataset(root_dir=dataset_dir, transform=self.train_transform)
            if len(dataset) == 0:
                raise RuntimeError(f"No images found in {dataset_dir}/good or {dataset_dir}/damaged!")

            loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
            criterion = nn.CrossEntropyLoss()
            optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, self.parameters()), lr=lr)

            print(f"[Classifier] Fine-tuning pre-trained ResNet-18 on {len(dataset)} images ({device})...")
            self.train()
            for epoch in range(1, epochs + 1):
                total_loss, correct, total = 0.0, 0, 0
                for imgs, labels in loader:
                    imgs, labels = imgs.to(device), labels.to(device)
                    optimizer.zero_grad()
                    outputs = self.forward(imgs)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()

                    total_loss += loss.item() * imgs.size(0)
                    preds = outputs.argmax(dim=1)
                    correct += (preds == labels).sum().item()
                    total += imgs.size(0)

                acc = 100.0 * correct / max(total, 1)
                print(f"  Epoch {epoch:02d}/{epochs:02d} | Loss: {total_loss/total:.4f} | Accuracy: {acc:.1f}%")

            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(self.state_dict(), save_path)
            print(f"[Classifier] Saved fine-tuned weights to '{save_path}'!")
else:
    class BrickConditionClassifier:
        """Fallback wrapper if PyTorch is not yet installed in .venv."""
        def __init__(self, *args, **kwargs):
            pass
        def load_weights_if_available(self, *args, **kwargs):
            return False
            
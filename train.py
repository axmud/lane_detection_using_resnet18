import time
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18
import os
from PIL import Image
from torch.utils.data import Dataset



DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", DEVICE)

class BottomROICrop:
    """
    Crop the bottom roi_ratio (0–1) of the image.
    Works on torch tensors of shape (C, H, W).
    """
    def __init__(self, roi_ratio=0.45):
        self.roi_ratio = roi_ratio

    def __call__(self, img):
        # img is a torch tensor: (C, H, W)
        C, H, W = img.shape
        roi_h = int(H * self.roi_ratio)
        y_start = H - roi_h
        return img[:, y_start:H, :]


class DiceLoss(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        probs = probs.view(probs.size(0), -1)
        targets = targets.view(targets.size(0), -1)

        intersection = (probs * targets).sum(dim=1)
        union = probs.sum(dim=1) + targets.sum(dim=1) + self.eps

        dice = 2 * intersection / union
        return 1 - dice.mean()


class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight=0.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.bce_weight = bce_weight

    def forward(self, logits, targets):
        return self.bce_weight * self.bce(logits, targets) + \
               (1 - self.bce_weight) * self.dice(logits, targets)

class LaneDataset(Dataset):
    def __init__(self, img_dir, mask_dir, transform_img=None, transform_mask=None):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.transform_img = transform_img
        self.transform_mask = transform_mask

        self.images = sorted(os.listdir(img_dir))
        self.masks  = sorted(os.listdir(mask_dir))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path  = os.path.join(self.img_dir,  self.images[idx])
        mask_path = os.path.join(self.mask_dir, self.masks[idx])

        image = Image.open(img_path).convert("RGB")
        mask  = Image.open(mask_path).convert("L")   # grayscale mask

        if self.transform_img:
            image = self.transform_img(image)
        if self.transform_mask:
            mask = self.transform_mask(mask)

        return image, mask

class UpBlock(nn.Module):
    """
    Decoder block for upsampling + skip connection.
    """
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels + skip_channels, out_channels, kernel_size=3, padding=1)
        self.bn1   = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2   = nn.BatchNorm2d(out_channels)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        return x


class LaneSegNet(nn.Module):
    """
    ResNet-18 Encoder + UNet Decoder for Lane Segmentation.
    Output: num_classes x H x W logits (apply sigmoid outside).
    """
    def __init__(self, num_classes=1, pretrained=False):
        super().__init__()

        # Load encoder (ResNet-18 backbone)
        if pretrained:
            # For newer torchvision versions you may need:
            # from torchvision.models import ResNet18_Weights
            # backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            backbone = resnet18(weights=None)  # change manually if needed
        else:
            backbone = resnet18(weights=None)

        # Use convolutional layers from ResNet-18
        self.conv1   = backbone.conv1   # 64 filters
        self.bn1     = backbone.bn1
        self.relu    = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1  = backbone.layer1  # out: 64
        self.layer2  = backbone.layer2  # out: 128
        self.layer3  = backbone.layer3  # out: 256
        self.layer4  = backbone.layer4  # out: 512

        # Decoder blocks
        self.up4 = UpBlock(512, 256, 256)
        self.up3 = UpBlock(256, 128, 128)
        self.up2 = UpBlock(128, 64,  64)
        self.up1 = UpBlock(64,  64,  64)

        # Final output conv
        self.final_conv = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x):
        H, W = x.shape[2], x.shape[3]

        # ----- Encoder -----
        x0 = self.relu(self.bn1(self.conv1(x)))     # H/2
        x1 = self.layer1(self.maxpool(x0))          # H/4
        x2 = self.layer2(x1)                        # H/8
        x3 = self.layer3(x2)                        # H/16
        x4 = self.layer4(x3)                        # H/32

        # ----- Decoder -----
        d4 = self.up4(x4, x3)                       # H/16
        d3 = self.up3(d4, x2)                       # H/8
        d2 = self.up2(d3, x1)                       # H/4
        d1 = self.up1(d2, x0)                       # H/2

        # Upsample to original input size
        d0 = F.interpolate(d1, size=(H, W), mode="bilinear", align_corners=False)

        logits = self.final_conv(d0)
        return logits


def main():
    # --- Transforms ---
    transform_img = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((256, 512)),
        BottomROICrop(roi_ratio=0.45),  # <-- your chosen ROI
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    transform_mask = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((256, 512)),
        BottomROICrop(roi_ratio=0.45),  # <-- same ROI for mask
    ])

    # --- Dataset & DataLoader ---
    train_dataset = LaneDataset(
        img_dir="dataset/rgb1",    # <-- adjust if needed
        mask_dir="dataset/seg1",
        transform_img=transform_img,
        transform_mask=transform_mask,
    )

    print("Number of samples in dataset:", len(train_dataset))

    train_loader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=True,
        num_workers=20,   # keep 0 on Windows
    )

    # --- Model, loss, optimizer ---
    model = LaneSegNet(num_classes=1, pretrained=False).to(DEVICE)
    criterion = BCEDiceLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    num_epochs = 8

    print("Starting training loop...")
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        start_time = time.time()

        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        num_batches = len(train_loader)

        for batch_idx, (images, masks) in enumerate(train_loader):
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()

            # accumulate loss for epoch average
            epoch_loss += loss.item()

            # ---- progress bar ----
            progress = (batch_idx + 1) / num_batches
            bar_len = 20
            filled_len = int(progress * bar_len)
            bar = "=" * filled_len + " " * (bar_len - filled_len)

            elapsed = time.time() - start_time
            # simple ETA estimate based on average time so far
            iters_done = batch_idx + 1
            iters_left = num_batches - iters_done
            time_per_iter = elapsed / iters_done
            eta = iters_left * time_per_iter

            eta_h = int(eta // 3600)
            eta_m = int((eta % 3600) // 60)
            eta_s = int(eta % 60)

            print(
                f"\rEpoch {epoch + 1}/{num_epochs} "
                f"[{bar}] "
                f"{batch_idx + 1}/{num_batches} | "
                f"loss: {loss.item():.4f} | "
                f"ETA: {eta_h:02d}:{eta_m:02d}:{eta_s:02d}",
                end=""
            )

        avg_loss = epoch_loss / num_batches
        print(f"\nEpoch {epoch + 1} finished. Avg loss: {avg_loss:.4f}")

    torch.save(model.state_dict(), "lane_segnet.pth")
    print("✅ Training complete, model saved as lane_segnet.pth")


if __name__ == "__main__":
    main()

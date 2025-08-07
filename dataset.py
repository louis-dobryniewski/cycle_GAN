from torch.utils.data import Dataset
from PIL import Image
import os
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2

class HorseZebraDataset(Dataset):

    def __init__(self, root_zebra, root_horse, transform=None):
        self.root_zebra = root_zebra
        self.root_horse = root_horse
        self.transform = transform

        self.zebra_images = os.listdir(root_zebra)
        self.horse_images = os.listdir(root_horse)
        self.length_dataset = max(len(self.zebra_images), len(self.horse_images))
        self.zebra_len = len(self.zebra_images)
        self.horse_len = len(self.horse_images)

        self.shuffled_indices = None
        self.shuffle_image_pairs()

    def __len__(self):
        return self.length_dataset

    def __getitem__(self, index):

        zebra_indices, horse_indices = self.shuffled_indices

        zebra_img = self.zebra_images[zebra_indices[index % self.zebra_len]]
        horse_img = self.horse_images[horse_indices[index % self.horse_len]]

        zebra_path = os.path.join(self.root_zebra, zebra_img)
        horse_path = os.path.join(self.root_horse, horse_img)

        zebra_img = np.array(Image.open(zebra_path).convert("RGB"))
        horse_img = np.array(Image.open(horse_path).convert("RGB"))

        if self.transform:
            augmentations = self.transform(image=zebra_img, image0=horse_img)
            zebra_img = augmentations["image"]
            horse_img = augmentations["image0"]

        return zebra_img, horse_img

    def shuffle_image_pairs(self):
        zebra_indices = np.random.permutation(self.zebra_len)
        horse_indices = np.random.permutation(self.horse_len)
        self.shuffled_indices = (zebra_indices, horse_indices)


transforms = A.Compose(
    [
        A.Resize(width=256, height=256),
        A.HorizontalFlip(p=0.5),
        A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], max_pixel_value=255),
        ToTensorV2()
    ],
    additional_targets={"image0": "image"},
)
from torch.utils.data import DataLoader
from src.dataset import BuildingDataset

dataset = BuildingDataset(
    image_dir="data/raw/archive/png/train",
    mask_dir="data/raw/archive/png/train_labels",
    image_size=256
)

loader = DataLoader(dataset, batch_size=2, shuffle=True)

images, masks = next(iter(loader))

if __name__ == "__main__":
    print(images.shape)
    print(masks.shape)
    print(images.min(), images.max())
    print(masks.unique())
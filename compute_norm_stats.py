import torch
import torchvision
import torchvision.transforms as transforms
import numpy as np

NORM_STATS_FILE = 'norm_stats.npz'

def computeAndSaveNormStats(trainset, filePath=NORM_STATS_FILE):
    loader = torch.utils.data.DataLoader(trainset, batch_size=512, shuffle=False)
    channelSum = torch.zeros(3)
    channelSumSquared = torch.zeros(3)
    pixelCount = 0

    for images, _ in loader:
        channelSum += images.sum(dim=[0, 2, 3])
        channelSumSquared += (images ** 2).sum(dim=[0, 2, 3])
        pixelCount += images.shape[0] * images.shape[2] * images.shape[3]

    mean = channelSum / pixelCount
    std = torch.sqrt(channelSumSquared / pixelCount - mean ** 2)

    np.savez(filePath, mean=mean.numpy(), std=std.numpy())
    print(f'Saved norm stats to {filePath} — mean: {mean.numpy()}, std: {std.numpy()}')
    return mean.numpy(), std.numpy()


def loadOrComputeNormStats(trainset, filePath=NORM_STATS_FILE):
    try:
        with np.load(filePath) as data:
            return data['mean'], data['std']
    except FileNotFoundError:
        return computeAndSaveNormStats(trainset, filePath)


if __name__ == '__main__':
    rawTrainset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transforms.ToTensor()
    )
    trainset, _ = torch.utils.data.random_split(
        rawTrainset, [40000, 10000], generator=torch.Generator().manual_seed(0)
    )
    computeAndSaveNormStats(trainset)
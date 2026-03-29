# Authors: Dhruv Gupta & Lucas Stewart
# (based on skeleton code for CSCI-B 657)

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import numpy as np
import random
from torch.utils.data import Subset
from dataset_class import PatchShuffled_CIFAR10
from matplotlib import pyplot as plt
import argparse
import platform
import os
from compute_norm_stats import loadOrComputeNormStats


class Net_FC(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.featureExtractor = nn.Sequential(
            nn.Linear(3 * 32 * 32, 2048), nn.BatchNorm1d(2048), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(2048, 1024),         nn.BatchNorm1d(1024), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(1024, 512),          nn.BatchNorm1d(512),  nn.GELU(), nn.Dropout(0.1),
            nn.Linear(512, 256),           nn.BatchNorm1d(256),  nn.GELU(), nn.Dropout(0.1),
        )
        self.classifier = nn.Linear(256, 10)

    def forward(self, x):
        return self.classifier(self.featureExtractor(self.flatten(x)))

    def extractEmbedding(self, x):
        return self.featureExtractor(self.flatten(x))


class PatchMLPEncoder(nn.Module):
    def __init__(self, patchDim, hiddenDim, embeddingDim, dropout):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(patchDim, hiddenDim),    nn.BatchNorm1d(hiddenDim),    nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hiddenDim, hiddenDim),   nn.BatchNorm1d(hiddenDim),    nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hiddenDim, embeddingDim), nn.BatchNorm1d(embeddingDim), nn.GELU(), nn.Dropout(dropout),
        )

    def forward(self, patches):
        batchSize, numPatches, patchDim = patches.shape
        embeddings = self.layers(patches.reshape(batchSize * numPatches, patchDim))
        return embeddings.reshape(batchSize, numPatches, -1)


class PatchSetAggregator(nn.Module):
    def __init__(self, tokenDim, embeddingDim, dropout):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(tokenDim * 2, tokenDim),  nn.BatchNorm1d(tokenDim),    nn.GELU(), nn.Dropout(dropout),
            nn.Linear(tokenDim, embeddingDim),  nn.BatchNorm1d(embeddingDim), nn.GELU(), nn.Dropout(dropout),
        )

    def forward(self, tokens):
        pooledMean = tokens.mean(dim=1)
        pooledStd  = torch.sqrt(tokens.var(dim=1, unbiased=False) + 1e-6)
        return self.layers(torch.cat([pooledMean, pooledStd], dim=1))


class Net_D_shuffletruffle_FC(nn.Module):
    patchSize        = 16
    hiddenDim        = 1024
    patchEmbeddingDim = 512
    imageEmbeddingDim = 256
    dropout          = 0.1

    def __init__(self):
        super().__init__()
        patchDim = 3 * self.patchSize * self.patchSize
        self.patchEncoder   = PatchMLPEncoder(patchDim, self.hiddenDim, self.patchEmbeddingDim, self.dropout)
        self.setAggregator  = PatchSetAggregator(self.patchEmbeddingDim, self.imageEmbeddingDim, self.dropout)
        self.classifier     = nn.Linear(self.imageEmbeddingDim, 10)

    def extractPatches(self, x):
        batchSize, channels, height, width = x.shape
        p = self.patchSize
        x = x.reshape(batchSize, channels, height // p, p, width // p, p)
        x = x.permute(0, 2, 4, 1, 3, 5)
        return x.reshape(batchSize, (height // p) * (width // p), channels * p * p)

    def extractEmbedding(self, x):
        return self.setAggregator(self.patchEncoder(self.extractPatches(x)))

    def forward(self, x):
        return self.classifier(self.extractEmbedding(x))


class Net_N_shuffletruffle_FC(nn.Module):
    patchSize        = 8
    hiddenDim        = 1024
    patchEmbeddingDim = 512
    imageEmbeddingDim = 256
    dropout          = 0.1

    def __init__(self):
        super().__init__()
        patchDim = 3 * self.patchSize * self.patchSize
        self.patchEncoder   = PatchMLPEncoder(patchDim, self.hiddenDim, self.patchEmbeddingDim, self.dropout)
        self.setAggregator  = PatchSetAggregator(self.patchEmbeddingDim, self.imageEmbeddingDim, self.dropout)
        self.classifier     = nn.Linear(self.imageEmbeddingDim, 10)

    def extractPatches(self, x):
        batchSize, channels, height, width = x.shape
        p = self.patchSize
        x = x.reshape(batchSize, channels, height // p, p, width // p, p)
        x = x.permute(0, 2, 4, 1, 3, 5)
        return x.reshape(batchSize, (height // p) * (width // p), channels * p * p)

    def extractEmbedding(self, x):
        return self.setAggregator(self.patchEncoder(self.extractPatches(x)))

    def forward(self, x):
        return self.classifier(self.extractEmbedding(x))

CIFAR_DIM = 32

class Net_CNN(nn.Module):
    def __init__(self):
        super(Net_CNN, self).__init__()
        self.flatten = nn.Flatten()
        
        self.featureExtractor = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2), # 16x16

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2), # 8x8

            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU() # 8x8
        )

        self.fullyConnected = nn.Sequential(
            nn.Flatten(), # 2D -> 1D
            nn.Linear(128*8*8, 256), 
            nn.BatchNorm1d(256), 
            nn.ReLU(), 
            nn.Dropout(0.5), # Aggressive dropout (0.5 from NLP std practice)
        )
        self.classifier = nn.Linear(256, 10) # 10 classes for CIFAR-10

    def forward(self, x):
        x = self.featureExtractor(x)
        x = self.fullyConnected(x)
        x = self.classifier(x)
        return x
    
    # embedding extraction duplicated from Net_FC
    def extractEmbedding(self, x):
        x = self.featureExtractor(x)
        return self.fullyConnected(self.flatten(x))
    
class Shuffletruffle_CNN(nn.Module):
    # Default is CIFAR_DIM, which should just be the original image
    def __init__(self, patch_size=CIFAR_DIM):
        super(Shuffletruffle_CNN, self).__init__()
        self.flatten = nn.Flatten()

        self.patch_size = patch_size

        self.featureExtractor = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(), # 16x16

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2), # 8x8

            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(), # 8x8

            nn.AdaptiveAvgPool2d((1,1))
        )

        self.fullyConnected = nn.Sequential(
            # Flatten done by Adaptive Pool, use 128 channels above
            nn.Linear(128, 256), 
            nn.BatchNorm1d(256), 
            nn.ReLU(), 
            nn.Dropout(0.8), # Because of decreased resolution, more aggressive dropout
        )
        self.classifier = nn.Linear(256, 10) # 10 classes for CIFAR-10

    def forward(self, x):
        limits = [i for i in range(0, CIFAR_DIM, self.patch_size)]
        patches = []
        for third in limits:
            for fourth in limits:
                patches.append(x[:, 
                                   :, 
                                   third:third+self.patch_size, 
                                   fourth:fourth+self.patch_size])

        patches = torch.stack(patches, dim=1)

        # This code is taken directly from Gemini, though it uses modified values
        # as defined above. I sought to make the code more flexible for when I used
        # it in the N-shuffle case. --->
        # Batch Size, # of Patches, Channels, Height, Width
        B, N, C, H, W = patches.shape
        patches = patches.view(B * N, C, H, W)

        features = self.featureExtractor(patches) # [B*N, 64, 1, 1]
        features = features.view(B, N, -1)  # [B, N, 64]
        # <---

        x = torch.mean(features, dim=1)
        x = self.fullyConnected(x)
        x = self.classifier(x)
        return x
    
    # same as in Net_CNN
    def extractEmbedding(self, x):
        x = self.featureExtractor(x)
        return self.fullyConnected(self.flatten(x))

class Net_D_shuffletruffle_CNN(Shuffletruffle_CNN):
    def __init__(self):
        super().__init__(patch_size=16)
        

class Net_N_shuffletruffle_CNN(Shuffletruffle_CNN):
    def __init__(self):
        super().__init__(patch_size=8)

class TransformerEncoderBlock(nn.Module):
    def __init__(self, embeddingDim, numHeads, mlpDim, dropout):
        super().__init__()
        self.layerNorm1 = nn.LayerNorm(embeddingDim)
        self.attention = nn.MultiheadAttention(embeddingDim, numHeads, dropout=dropout, batch_first=True)
        self.layerNorm2 = nn.LayerNorm(embeddingDim)
        self.feedForward = nn.Sequential(
            nn.Linear(embeddingDim, mlpDim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlpDim, embeddingDim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        normalized = self.layerNorm1(x)
        attended, _ = self.attention(normalized, normalized, normalized)
        x = x + attended
        x = x + self.feedForward(self.layerNorm2(x))
        return x


class Net_Attention(nn.Module):
    patchSize    = 4
    embeddingDim = 512
    numHeads     = 8
    numLayers    = 8
    mlpDim       = 1024
    dropout      = 0.1

    def __init__(self):
        super().__init__()
        numPatches = (32 // self.patchSize) ** 2
        patchDim   = 3 * self.patchSize * self.patchSize

        self.patchEmbedding  = nn.Linear(patchDim, self.embeddingDim)
        self.clsToken        = nn.Parameter(torch.zeros(1, 1, self.embeddingDim))
        self.positionalEmbed = nn.Parameter(torch.zeros(1, numPatches + 1, self.embeddingDim))
        self.embedDropout    = nn.Dropout(self.dropout)

        self.encoderBlocks = nn.ModuleList(
            [TransformerEncoderBlock(self.embeddingDim, self.numHeads, self.mlpDim, self.dropout)
             for _ in range(self.numLayers)]
        )
        self.layerNorm  = nn.LayerNorm(self.embeddingDim)
        self.classifier = nn.Linear(self.embeddingDim, 10)

        nn.init.trunc_normal_(self.positionalEmbed, std=0.02)
        nn.init.trunc_normal_(self.clsToken,        std=0.02)

    def extractPatches(self, x):
        batchSize, channels, height, width = x.shape
        p = self.patchSize
        x = x.reshape(batchSize, channels, height // p, p, width // p, p)
        x = x.permute(0, 2, 4, 1, 3, 5)
        return x.reshape(batchSize, (height // p) * (width // p), channels * p * p)

    def extractEmbedding(self, x):
        tokens = self.patchEmbedding(self.extractPatches(x))
        clsTokens = self.clsToken.expand(x.size(0), -1, -1)
        tokens = torch.cat([clsTokens, tokens], dim=1) + self.positionalEmbed
        tokens = self.embedDropout(tokens)
        for block in self.encoderBlocks:
            tokens = block(tokens)
        return self.layerNorm(tokens[:, 0])

    def forward(self, x):
        return self.classifier(self.extractEmbedding(x))


class PatchCNNEncoder(nn.Module):
    def __init__(self, patchSize, embeddingDim, dropout):
        super().__init__()
        innerDim = embeddingDim // 2
        self.convLayers = nn.Sequential(
            nn.Conv2d(3, innerDim, kernel_size=3, padding=1), nn.GELU(),
            nn.Conv2d(innerDim, innerDim, kernel_size=3, padding=1), nn.GELU(),
        )
        self.pool      = nn.AdaptiveAvgPool2d(1)
        self.project   = nn.Linear(innerDim, embeddingDim)
        self.dropout   = nn.Dropout(dropout)

    def forward(self, patches):
        batchSize, numPatches, channels, height, width = patches.shape
        patches = patches.reshape(batchSize * numPatches, channels, height, width)
        features = self.pool(self.convLayers(patches)).squeeze(-1).squeeze(-1)
        tokens = self.project(features)
        return self.dropout(tokens.reshape(batchSize, numPatches, -1))


class Net_D_shuffletruffle_Attention(nn.Module):
    patchSize    = 16
    embeddingDim = 768
    numHeads     = 8
    numLayers    = 10
    mlpDim       = 2048
    dropout      = 0.1

    def __init__(self):
        super().__init__()
        self.patchEncoder = PatchCNNEncoder(self.patchSize, self.embeddingDim, self.dropout)
        self.encoderBlocks = nn.ModuleList(
            [TransformerEncoderBlock(self.embeddingDim, self.numHeads, self.mlpDim, self.dropout)
             for _ in range(self.numLayers)]
        )
        self.layerNorm  = nn.LayerNorm(self.embeddingDim)
        self.classifier = nn.Linear(self.embeddingDim, 10)

    def extractPatches(self, x):
        batchSize, channels, height, width = x.shape
        p = self.patchSize
        x = x.reshape(batchSize, channels, height // p, p, width // p, p)
        x = x.permute(0, 2, 4, 1, 3, 5)
        return x.reshape(batchSize, (height // p) * (width // p), channels, p, p)

    def extractEmbedding(self, x):
        tokens = self.patchEncoder(self.extractPatches(x))
        for block in self.encoderBlocks:
            tokens = block(tokens)
        return self.layerNorm(tokens).mean(dim=1)

    def forward(self, x):
        return self.classifier(self.extractEmbedding(x))


class Net_N_shuffletruffle_Attention(nn.Module):
    patchSize    = 8
    embeddingDim = 512
    numHeads     = 8
    numLayers    = 8
    mlpDim       = 1024
    dropout      = 0.1

    def __init__(self):
        super().__init__()
        self.patchEncoder = PatchCNNEncoder(self.patchSize, self.embeddingDim, self.dropout)
        self.encoderBlocks = nn.ModuleList(
            [TransformerEncoderBlock(self.embeddingDim, self.numHeads, self.mlpDim, self.dropout)
             for _ in range(self.numLayers)]
        )
        self.layerNorm  = nn.LayerNorm(self.embeddingDim)
        self.classifier = nn.Linear(self.embeddingDim, 10)

    def extractPatches(self, x):
        batchSize, channels, height, width = x.shape
        p = self.patchSize
        x = x.reshape(batchSize, channels, height // p, p, width // p, p)
        x = x.permute(0, 2, 4, 1, 3, 5)
        return x.reshape(batchSize, (height // p) * (width // p), channels, p, p)

    def extractEmbedding(self, x):
        tokens = self.patchEncoder(self.extractPatches(x))
        for block in self.encoderBlocks:
            tokens = block(tokens)
        return self.layerNorm(tokens).mean(dim=1)

    def forward(self, x):
        return self.classifier(self.extractEmbedding(x))


def eval_model(model, dataLoader, criterion, device):
    correct = 0
    totalLoss = 0
    model.eval()
    with torch.no_grad():
        for images, labels in dataLoader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            outputs = model(images)
            loss = criterion(outputs, labels)
            totalLoss += loss.item()
            correct += (outputs.argmax(dim=1) == labels).sum().item()
    return totalLoss / len(dataLoader), 100 * correct / len(dataLoader.dataset)


def plotAndSaveTrainingCurves(trainLosses, valLosses, trainAccuracies, valAccuracies, modelClass,
                              shuffledValAccuracies8=None, shuffledValAccuracies16=None):
    epochs = range(1, len(trainLosses) + 1)

    fig, axis = plt.subplots()
    axis.plot(epochs, trainLosses, label='Train Loss')
    axis.plot(epochs, valLosses, label='Val Loss')
    axis.set_xlabel('Epoch')
    axis.set_ylabel('Loss')
    axis.set_title(f'{modelClass} — Loss')
    axis.legend()
    plt.tight_layout()
    plt.savefig(f'{modelClass}_loss.png')
    plt.close()

    fig, axis = plt.subplots()
    axis.plot(epochs, trainAccuracies, label='Train Accuracy')
    axis.plot(epochs, valAccuracies, label='Val Accuracy')
    if shuffledValAccuracies8 is not None:
        axis.plot(epochs, shuffledValAccuracies8, label='Shuffled Val Accuracy (patch-8)', linestyle='--')
    if shuffledValAccuracies16 is not None:
        axis.plot(epochs, shuffledValAccuracies16, label='Shuffled Val Accuracy (patch-16)', linestyle='--')
    axis.set_xlabel('Epoch')
    axis.set_ylabel('Accuracy (%)')
    axis.set_title(f'{modelClass} — Accuracy')
    axis.legend()
    plt.tight_layout()
    plt.savefig(f'{modelClass}_accuracy.png')
    plt.close()


def buildTrainTransform(mean, std):
    return transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.RandAugment(num_ops=2, magnitude=9),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean.tolist(), std=std.tolist()),
    ])


def buildFCShuffletruffleTrainTransform(mean, std):
    return transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean.tolist(), std=std.tolist()),
    ])


def buildTrainTransformForModel(modelClass, mean, std):
    if modelClass in ('D-shuffletruffle-FC', 'N-shuffletruffle-FC'):
        return buildFCShuffletruffleTrainTransform(mean, std)
    return buildTrainTransform(mean, std)


def buildCriterion(modelClass):
    if modelClass in ('D-shuffletruffle-FC', 'N-shuffletruffle-FC'):
        return nn.CrossEntropyLoss()
    return nn.CrossEntropyLoss(label_smoothing=0.05)


def buildScheduler(optimizer, epochs, modelClass):
    if modelClass in ('D-shuffletruffle-FC', 'N-shuffletruffle-FC'):
        warmupEpochs = max(1, epochs // 20)
        startFactor  = 0.2
    else:
        warmupEpochs = max(1, epochs // 10)
        startFactor  = 0.1
    warmupScheduler = optim.lr_scheduler.LinearLR(optimizer, start_factor=startFactor, end_factor=1.0, total_iters=warmupEpochs)
    cosineScheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs - warmupEpochs), eta_min=1e-6)
    return optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmupScheduler, cosineScheduler], milestones=[warmupEpochs])


def buildNormalizedTransform(mean, std):
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean.tolist(), std=std.tolist()),
    ])


def buildModel(modelClass):
    modelMap = {
        'Plain-Old-CIFAR10-FC':         Net_FC,
        'D-shuffletruffle-FC':          Net_D_shuffletruffle_FC,
        'N-shuffletruffle-FC':          Net_N_shuffletruffle_FC,
        'Plain-Old-CIFAR10-CNN':        Net_CNN,
        'D-shuffletruffle-CNN':         Net_D_shuffletruffle_CNN,
        'N-shuffletruffle-CNN':         Net_N_shuffletruffle_CNN,
        'Plain-Old-CIFAR10-Attention':  Net_Attention,
        'D-shuffletruffle-Attention':   Net_D_shuffletruffle_Attention,
        'N-shuffletruffle-Attention':   Net_N_shuffletruffle_Attention,
    }
    return modelMap[modelClass]()


def shufflePatches(imageTensor, patchSize):
    channels, height, width = imageTensor.shape
    numPatchesPerRow = height // patchSize
    patches = imageTensor.reshape(channels, numPatchesPerRow, patchSize, numPatchesPerRow, patchSize)
    patches = patches.permute(1, 3, 0, 2, 4).reshape(-1, channels, patchSize, patchSize)
    shuffledOrder = torch.randperm(patches.size(0))
    patches = patches[shuffledOrder]
    patches = patches.reshape(numPatchesPerRow, numPatchesPerRow, channels, patchSize, patchSize)
    patches = patches.permute(2, 0, 3, 1, 4).reshape(channels, height, width)
    return patches


def buildShuffledValLoader(valset, patchSize, batchSize, pinMemory):
    images, labels = [], []
    for image, label in valset:
        images.append(shufflePatches(image, patchSize))
        labels.append(label)
    shuffledDataset = torch.utils.data.TensorDataset(
        torch.stack(images), torch.tensor(labels)
    )
    return torch.utils.data.DataLoader(
        shuffledDataset, batch_size=batchSize, shuffle=False, num_workers=0, pin_memory=pinMemory
    )


def main(epochs=100,
         model_class='Plain-Old-CIFAR10-FC',
         batch_size=128,
         learning_rate=1e-2,
         l2_regularization=0.0):

    device = torch.device(
    'cuda' if torch.cuda.is_available()
    else 'mps' if torch.backends.mps.is_available()
    else 'cpu'
    )    
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)

    rawDataset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transforms.ToTensor()
    )
    permutedIndices = torch.randperm(50000, generator=torch.Generator().manual_seed(0)).tolist()
    trainIndices, valIndices = permutedIndices[:40000], permutedIndices[40000:]

    mean, std = loadOrComputeNormStats(Subset(rawDataset, trainIndices))

    trainTransform = buildTrainTransformForModel(model_class, mean, std)
    normalizedTransform = buildNormalizedTransform(mean, std)

    trainDataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=False, transform=trainTransform)
    valDataset   = torchvision.datasets.CIFAR10(root='./data', train=True, download=False, transform=normalizedTransform)
    testset      = torchvision.datasets.CIFAR10(root='./data', train=False, download=True,  transform=normalizedTransform)

    trainset = Subset(trainDataset, trainIndices)
    valset   = Subset(valDataset, valIndices)

    isX86Cuda = device.type == 'cuda' and not platform.machine().startswith('aarch')
    pinMemory = isX86Cuda

    numWorkers = min(8, os.cpu_count() or 4)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True,  num_workers=numWorkers, pin_memory=pinMemory, persistent_workers=pinMemory, prefetch_factor=4 if pinMemory else 2)
    valloader   = torch.utils.data.DataLoader(valset,   batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=pinMemory)
    testloader  = torch.utils.data.DataLoader(testset,  batch_size=batch_size, shuffle=False, num_workers=4,  pin_memory=pinMemory)

    rawNet = buildModel(model_class).to(device)
    net = rawNet
    print(rawNet)

    isShuffletruffleModel = model_class in (
        'D-shuffletruffle-FC', 'N-shuffletruffle-FC',
        'D-shuffletruffle-CNN', 'N-shuffletruffle-CNN',
        'D-shuffletruffle-Attention', 'N-shuffletruffle-Attention',
    )
    isDModel = model_class in ('D-shuffletruffle-FC', 'D-shuffletruffle-CNN', 'D-shuffletruffle-Attention')
    isNModel = model_class in ('N-shuffletruffle-FC', 'N-shuffletruffle-CNN', 'N-shuffletruffle-Attention')

    if isDModel:
        print('Building shuffled val loader for patch size 16...')
        shuffledValLoader16 = buildShuffledValLoader(valset, 16, batch_size, pinMemory)
    if isNModel:
        print('Building shuffled val loaders for patch sizes 8 and 16...')
        shuffledValLoader8  = buildShuffledValLoader(valset, 8,  batch_size, pinMemory)
        shuffledValLoader16 = buildShuffledValLoader(valset, 16, batch_size, pinMemory)

    criterion = buildCriterion(model_class)
    optimizer = optim.AdamW(net.parameters(), lr=learning_rate, weight_decay=l2_regularization)
    scheduler = buildScheduler(optimizer, epochs, model_class)

    trainLosses, valLosses = [], []
    trainAccuracies, valAccuracies = [], []
    shuffledValAccuracies8, shuffledValAccuracies16 = [], []

    bestCheckpointMetric = 0.0

    try:
        for epoch in range(epochs):
            runningLoss = 0.0
            correct = 0
            net.train()
            for inputs, labels in trainloader:
                inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                outputs = net(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                runningLoss += loss.item()
                correct += (outputs.argmax(dim=1) == labels).sum().item()

            trainLoss = runningLoss / len(trainloader)
            trainAccuracy = 100 * correct / len(trainloader.dataset)
            validationLoss, validationAccuracy = eval_model(net, valloader, criterion, device)

            trainLosses.append(trainLoss)
            valLosses.append(validationLoss)
            trainAccuracies.append(trainAccuracy)
            valAccuracies.append(validationAccuracy)

            if isShuffletruffleModel:
                if isDModel:
                    _, shuffledValAccuracy16 = eval_model(net, shuffledValLoader16, criterion, device)
                    shuffledValAccuracies16.append(shuffledValAccuracy16)
                    checkpointMetric = shuffledValAccuracy16
                    print('epoch - %d loss: %.3f accuracy: %.3f val_loss: %.3f val_acc: %.3f shuffled_val_acc_16: %.3f' % (
                        epoch + 1, trainLoss, trainAccuracy, validationLoss, validationAccuracy, shuffledValAccuracy16))
                else:
                    _, shuffledValAccuracy8  = eval_model(net, shuffledValLoader8,  criterion, device)
                    _, shuffledValAccuracy16 = eval_model(net, shuffledValLoader16, criterion, device)
                    shuffledValAccuracies8.append(shuffledValAccuracy8)
                    shuffledValAccuracies16.append(shuffledValAccuracy16)
                    checkpointMetric = (shuffledValAccuracy8 + shuffledValAccuracy16) / 2.0
                    print('epoch - %d loss: %.3f accuracy: %.3f val_loss: %.3f val_acc: %.3f shuffled_val_acc_8: %.3f shuffled_val_acc_16: %.3f' % (
                        epoch + 1, trainLoss, trainAccuracy, validationLoss, validationAccuracy, shuffledValAccuracy8, shuffledValAccuracy16))
            else:
                checkpointMetric = validationAccuracy
                print('epoch - %d loss: %.3f accuracy: %.3f val_loss: %.3f val_acc: %.3f' % (
                    epoch + 1, trainLoss, trainAccuracy, validationLoss, validationAccuracy))

            scheduler.step()

            if checkpointMetric > bestCheckpointMetric:
                bestCheckpointMetric = checkpointMetric
                torch.save(rawNet.state_dict(), f'{model_class}.pth')

        print('Finished training')
    except KeyboardInterrupt:
        pass

    plotAndSaveTrainingCurves(
        trainLosses, valLosses, trainAccuracies, valAccuracies, model_class,
        shuffledValAccuracies8=shuffledValAccuracies8 if shuffledValAccuracies8 else None,
        shuffledValAccuracies16=shuffledValAccuracies16 if shuffledValAccuracies16 else None,
    )

    rawNet.load_state_dict(torch.load(f'{model_class}.pth', map_location=device, weights_only=True))
    rawNet.eval()

    testLoss, testAccuracy = eval_model(rawNet, testloader, criterion, device)
    print('Test loss: %.3f accuracy: %.3f' % (testLoss, testAccuracy))

    for patchSize in [16, 8]:
        patchShuffleTestset = PatchShuffled_CIFAR10(
            data_file_path=f'test_patch_{patchSize}.npz', transforms=normalizedTransform
        )
        patchShuffleTestloader = torch.utils.data.DataLoader(
            patchShuffleTestset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=pinMemory
        )
        patchShuffleTestLoss, patchShuffleTestAccuracy = eval_model(rawNet, patchShuffleTestloader, criterion, device)
        print(f'Patch shuffle test loss for patch-size {patchSize}: {patchShuffleTestLoss:.3f} accuracy: {patchShuffleTestAccuracy:.3f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=100,
                        help="number of epochs the model needs to be trained for")
    parser.add_argument('--model_class', type=str, default='Plain-Old-CIFAR10-FC',
                        choices=['Plain-Old-CIFAR10-FC', 'D-shuffletruffle-FC', 'N-shuffletruffle-FC',
                                 'Plain-Old-CIFAR10-CNN', 'D-shuffletruffle-CNN', 'N-shuffletruffle-CNN',
                                 'Plain-Old-CIFAR10-Attention', 'D-shuffletruffle-Attention', 'N-shuffletruffle-Attention'],
                        help="specifies the model class that needs to be used for training, validation and testing.")
    parser.add_argument('--batch_size', type=int, default=128, help="batch size for training")
    parser.add_argument('--learning_rate', type=float, default=1e-2, help="learning rate for training")
    parser.add_argument('--l2_regularization', type=float, default=0.0, help="l2 regularization for training")

    args = parser.parse_args()
    main(**vars(args))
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
from compute_norm_stats import loadOrComputeNormStats


# ===================== FC Models =====================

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


class Net_D_shuffletruffle_FC(nn.Module):
    def __init__(self):
        super(Net_D_shuffletruffle_FC, self).__init__()
        self.fc = nn.Linear(3*32*32, 10)
        self.flatten = nn.Flatten()
    def forward(self, x):
        x = self.flatten(x)
        return self.fc(x)

class Net_N_shuffletruffle_FC(nn.Module):
    def __init__(self):
        super(Net_N_shuffletruffle_FC, self).__init__()
        self.fc = nn.Linear(3*32*32, 10)
        self.flatten = nn.Flatten()
    def forward(self, x):
        x = self.flatten(x)
        return self.fc(x)

# ===================== CNN Models =====================

class Net_CNN(nn.Module):
    def __init__(self):
        super(Net_CNN, self).__init__()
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

        self.classifier = nn.Sequential(
            nn.Flatten(), # 2D -> 1D
            nn.Linear(128*8*8, 256), 
            nn.BatchNorm1d(256), 
            nn.ReLU(), 
            nn.Dropout(0.5), # Aggressive dropout (0.5 from NLP std practice)
            nn.Linear(256, 10) # 10 classes for CIFAR-10
        )

    def forward(self, x):
        x = self.featureExtractor(x)
        x = self.classifier(x)
        return x

class Net_D_shuffletruffle_CNN(nn.Module):
    def __init__(self):
        super(Net_D_shuffletruffle_CNN, self).__init__()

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

        self.classifier = nn.Sequential(
            # Flatten done by Adaptive Pool, use 128 channels above
            nn.Linear(128, 256), 
            nn.BatchNorm1d(256), 
            nn.ReLU(), 
            nn.Dropout(0.8), # Because of decreased resolution, more aggressive dropout
            nn.Linear(256, 10) # 10 classes for CIFAR-10
        )

    def forward(self, x):
        patch_size = 16
        limits = [i for i in range(0, 32, patch_size)]
        quadrants = []
        for third in limits:
            for fourth in limits:
                quadrants.append(x[:, 
                                   :, 
                                   third:third+patch_size, 
                                   fourth:fourth+patch_size])

        quadrants = torch.stack(quadrants, dim=1)

        # This code is taken directly from Gemini, though it uses modified values
        # as defined above. I sought to make the code more flexible for when I used
        # it in the N-shuffle case. --->
        # Batch Size, # of Patches, Channels, Height, Width
        B, N, C, H, W = quadrants.shape
        quadrants = quadrants.view(B * N, C, H, W)

        features = self.featureExtractor(quadrants) # [B*N, 64, 1, 1]
        features = features.view(B, N, -1)  # [B, N, 64]
        # <---

        x = self.classifier(torch.mean(features, dim=1))
        return x

class Net_N_shuffletruffle_CNN(nn.Module):
    def __init__(self):
        super(Net_N_shuffletruffle_CNN, self).__init__()
        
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

        self.classifier = nn.Sequential(
            # Flatten done by Adaptive Pool, use 128 channels above
            nn.Linear(128, 256), 
            nn.BatchNorm1d(256), 
            nn.ReLU(), 
            nn.Dropout(0.8), # Because of decreased resolution, more aggressive dropout
            nn.Linear(256, 10) # 10 classes for CIFAR-10
        )

    def forward(self, x):
        patch_size = 8
        limits = [i for i in range(0, 32, patch_size)]
        quadrants = []
        for third in limits:
            for fourth in limits:
                quadrants.append(x[:, 
                                   :, 
                                   third:third+patch_size, 
                                   fourth:fourth+patch_size])

        quadrants = torch.stack(quadrants, dim=1)

        # This code is taken directly from Gemini, though it uses modified values
        # as defined above. I sought to make the code more flexible for when I used
        # it in the N-shuffle case. --->
        # Batch Size, # of Patches, Channels, Height, Width
        B, N, C, H, W = quadrants.shape
        quadrants = quadrants.view(B * N, C, H, W)

        features = self.featureExtractor(quadrants) # [B*N, 64, 1, 1]
        features = features.view(B, N, -1)  # [B, N, 64]
        # <---

        x = self.classifier(torch.mean(features, dim=1))
        return x

# ===================== Attention Models =====================

class Net_Attention(nn.Module):
    def __init__(self):
        super(Net_Attention, self).__init__()
        self.fc = nn.Linear(3*32*32, 10)
        self.flatten = nn.Flatten()
    def forward(self, x):
        x = self.flatten(x)
        return self.fc(x)

class Net_D_shuffletruffle_Attention(nn.Module):
    def __init__(self):
        super(Net_D_shuffletruffle_Attention, self).__init__()
        self.fc = nn.Linear(3*32*32, 10)
        self.flatten = nn.Flatten()
    def forward(self, x):
        x = self.flatten(x)
        return self.fc(x)

class Net_N_shuffletruffle_Attention(nn.Module):
    def __init__(self):
        super(Net_N_shuffletruffle_Attention, self).__init__()
        self.fc = nn.Linear(3*32*32, 10)
        self.flatten = nn.Flatten()
    def forward(self, x):
        x = self.flatten(x)
        return self.fc(x)


def evalModel(model, dataLoader, criterion, device):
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


def plotAndSaveTrainingCurves(trainLosses, valLosses, trainAccuracies, valAccuracies, modelClass):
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
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean.tolist(), std=std.tolist()),
    ])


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

    trainTransform = buildTrainTransform(mean, std)
    normalizedTransform = buildNormalizedTransform(mean, std)

    trainDataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=False, transform=trainTransform)
    valDataset   = torchvision.datasets.CIFAR10(root='./data', train=True, download=False, transform=normalizedTransform)
    testset      = torchvision.datasets.CIFAR10(root='./data', train=False, download=True,  transform=normalizedTransform)

    trainset = Subset(trainDataset, trainIndices)
    valset   = Subset(valDataset, valIndices)

    pinMemory = device.type == 'cuda'

    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True,  num_workers=10, pin_memory=pinMemory, persistent_workers=True, prefetch_factor=4)
    valloader   = torch.utils.data.DataLoader(valset,   batch_size=batch_size, shuffle=False, num_workers=4,  pin_memory=pinMemory)
    testloader  = torch.utils.data.DataLoader(testset,  batch_size=batch_size, shuffle=False, num_workers=4,  pin_memory=pinMemory)

    net = buildModel(model_class).to(device)
    if device.type == 'cuda':
        net = torch.compile(net)
    print(net)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(net.parameters(), lr=learning_rate, weight_decay=l2_regularization)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=7)

    trainLosses, valLosses = [], []
    trainAccuracies, valAccuracies = [], []

    bestValLoss = float('inf')
    epochsWithoutImprovement = 0
    patience = 15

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
            validationLoss, validationAccuracy = evalModel(net, valloader, criterion, device)

            trainLosses.append(trainLoss)
            valLosses.append(validationLoss)
            trainAccuracies.append(trainAccuracy)
            valAccuracies.append(validationAccuracy)

            scheduler.step(validationLoss)

            print('epoch - %d loss: %.3f accuracy: %.3f val_loss: %.3f val_acc: %.3f' % (
                epoch + 1, trainLoss, trainAccuracy, validationLoss, validationAccuracy))

            if validationLoss < bestValLoss:
                bestValLoss = validationLoss
                epochsWithoutImprovement = 0
                torch.save(net.state_dict(), f'{model_class}.pth')
            else:
                epochsWithoutImprovement += 1
                if epochsWithoutImprovement >= patience:
                    print(f'Early stopping at epoch {epoch + 1}')
                    break

        print('Finished training')
    except KeyboardInterrupt:
        pass

    plotAndSaveTrainingCurves(trainLosses, valLosses, trainAccuracies, valAccuracies, model_class)

    net.load_state_dict(torch.load(f'{model_class}.pth'))
    net.eval()

    testLoss, testAccuracy = evalModel(net, testloader, criterion, device)
    print('Test loss: %.3f accuracy: %.3f' % (testLoss, testAccuracy))

    for patchSize in [16, 8]:
        patchShuffleTestset = PatchShuffled_CIFAR10(
            data_file_path=f'test_patch_{patchSize}.npz', transforms=normalizedTransform
        )
        patchShuffleTestloader = torch.utils.data.DataLoader(
            patchShuffleTestset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=pinMemory
        )
        patchShuffleTestLoss, patchShuffleTestAccuracy = evalModel(net, patchShuffleTestloader, criterion, device)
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
    parser.add_argument('--learning_rate', type=float, default=0.01, help="learning rate for training")
    parser.add_argument('--l2_regularization', type=float, default=0.0, help="l2 regularization for training")

    args = parser.parse_args()
    main(**vars(args))
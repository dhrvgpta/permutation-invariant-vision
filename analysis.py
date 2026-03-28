import os
import torch
import torchvision
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
from sklearn.decomposition import PCA
from torch.utils.data import Subset

from main import buildModel, buildNormalizedTransform, shufflePatches
from compute_norm_stats import loadOrComputeNormStats

allModelClasses = [
    'Plain-Old-CIFAR10-FC',
    'D-shuffletruffle-FC',
    'N-shuffletruffle-FC',
    'Plain-Old-CIFAR10-CNN',
    'D-shuffletruffle-CNN',
    'N-shuffletruffle-CNN',
    'Plain-Old-CIFAR10-Attention',
    'D-shuffletruffle-Attention',
    'N-shuffletruffle-Attention',
]

cifarClassNames = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck',
]

variantNames   = ['Original', 'Patch-16', 'Patch-8']
variantMarkers = ['o', '^', 's']
variantPatchSizes = [None, 16, 8]
weightsDirName = 'weights'
plotsDirName = 'pca_plots'

def buildDataset():
    rawDataset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True,
        transform=torchvision.transforms.ToTensor()
    )
    permutedIndices = torch.randperm(
        50000, generator=torch.Generator().manual_seed(0)
    ).tolist()
    trainIndices = permutedIndices[:40000]
    mean, std = loadOrComputeNormStats(Subset(rawDataset, trainIndices))
    normalizedTransform = buildNormalizedTransform(mean, std)
    testset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=normalizedTransform
    )
    return testset


def buildSeventyFiveExampleDataset(testset):
    torch.manual_seed(0)
    selectedImages = []
    selectedLabels = []
    for exampleIndex in range(25):
        imageTensor, classLabel = testset[exampleIndex]
        selectedImages.append(imageTensor)
        selectedLabels.append(classLabel)

    allImages = []
    allLabels = []
    allVariants = []

    for imageTensor, classLabel in zip(selectedImages, selectedLabels):
        allImages.append(imageTensor)
        allLabels.append(classLabel)
        allVariants.append(0)

    for imageTensor, classLabel in zip(selectedImages, selectedLabels):
        allImages.append(shufflePatches(imageTensor, 16))
        allLabels.append(classLabel)
        allVariants.append(1)

    for imageTensor, classLabel in zip(selectedImages, selectedLabels):
        allImages.append(shufflePatches(imageTensor, 8))
        allLabels.append(classLabel)
        allVariants.append(2)

    return allImages, np.array(allLabels), np.array(allVariants)


def extractEmbeddings(model, allImages, device):
    allEmbeddings = []
    model.eval()
    with torch.no_grad():
        for imageTensor in allImages:
            embedding = model.extractEmbedding(
                imageTensor.unsqueeze(0).to(device)
            )
            allEmbeddings.append(embedding.squeeze(0).cpu().numpy())
    return np.stack(allEmbeddings)


def discoverWeightPaths():
    discoveredPaths = {}
    allowedExtensions = ('.pth', '.pt')

    candidateRoots = [weightsDirName, '.']
    for rootDir in candidateRoots:
        if not os.path.isdir(rootDir):
            continue

        for currentRoot, _, fileNames in os.walk(rootDir):
            for fileName in fileNames:
                if not fileName.endswith(allowedExtensions):
                    continue

                modelName = os.path.splitext(fileName)[0]
                if modelName not in allModelClasses:
                    continue

                if modelName not in discoveredPaths:
                    discoveredPaths[modelName] = os.path.join(currentRoot, fileName)

    return discoveredPaths


def loadModel(modelClass, weightPath, device):
    model = buildModel(modelClass).to(device)
    model.load_state_dict(
        torch.load(weightPath, map_location=device, weights_only=True)
    )
    model.eval()
    return model


def savePCAPlot(reducedEmbeddings, classLabels, variantIndices, modelClass, outputDir):
    colorMap = plt.cm.get_cmap('tab10', 10)
    fig, axis = plt.subplots(figsize=(11, 8))

    for variantIndex, (variantName, marker) in enumerate(
        zip(variantNames, variantMarkers)
    ):
        mask = variantIndices == variantIndex
        variantEmbeddings = reducedEmbeddings[mask]
        variantClassLabels = classLabels[mask]
        for classIndex in range(10):
            classMask = variantClassLabels == classIndex
            if not classMask.any():
                continue
            axis.scatter(
                variantEmbeddings[classMask, 0],
                variantEmbeddings[classMask, 1],
                color=colorMap(classIndex),
                marker=marker,
                alpha=0.85,
                s=70,
                linewidths=0.5,
                edgecolors='white',
            )

    classHandles = [
        mpatches.Patch(color=colorMap(classIndex), label=cifarClassNames[classIndex])
        for classIndex in range(10)
    ]
    variantHandles = [
        mlines.Line2D(
            [], [], color='dimgray', marker=variantMarkers[variantIndex],
            linestyle='None', markersize=9, label=variantNames[variantIndex]
        )
        for variantIndex in range(3)
    ]

    firstLegend = axis.legend(
        handles=classHandles,
        title='Class',
        bbox_to_anchor=(1.01, 1),
        loc='upper left',
        fontsize=8,
        title_fontsize=9,
    )
    axis.add_artist(firstLegend)
    axis.legend(
        handles=variantHandles,
        title='Variant',
        bbox_to_anchor=(1.01, 0.35),
        loc='upper left',
        fontsize=8,
        title_fontsize=9,
    )

    axis.set_xlabel('Principal Component 1')
    axis.set_ylabel('Principal Component 2')
    axis.set_title(f'{modelClass} — PCA of Pre-Classifier Embeddings (75 examples)')
    plt.tight_layout()

    outputPath = os.path.join(outputDir, f'pca-{modelClass}.png')
    plt.savefig(outputPath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved {outputPath}')


def analyze():
    device = torch.device(
        'cuda' if torch.cuda.is_available()
        else 'mps' if torch.backends.mps.is_available()
        else 'cpu'
    )
    print(f'Device: {device}')

    testset = buildDataset()
    allImages, classLabels, variantIndices = buildSeventyFiveExampleDataset(testset)
    print(f'Built 75-example dataset: {len(allImages)} images, labels shape {classLabels.shape}')

    os.makedirs(plotsDirName, exist_ok=True)
    print(f'PCA plots will be saved to: {plotsDirName}/')

    weightPaths = discoverWeightPaths()
    if not weightPaths:
        print(
            f'No model checkpoints found. Expected .pth/.pt files in "{weightsDirName}/" '
            'or project root.'
        )
        return

    availableModels = [modelClass for modelClass in allModelClasses if modelClass in weightPaths]
    missingModels = [modelClass for modelClass in allModelClasses if modelClass not in weightPaths]

    if missingModels:
        print(f'Skipping {len(missingModels)} models with missing checkpoints:')
        for modelClass in missingModels:
            print(f'  - {modelClass}')

    print('Found checkpoints for:')
    for modelClass in availableModels:
        print(f'  - {modelClass}: {weightPaths[modelClass]}')

    for modelClass in availableModels:
        model = loadModel(modelClass, weightPaths[modelClass], device)

        print(f'Extracting embeddings for {modelClass}...')
        embeddings = extractEmbeddings(model, allImages, device)
        print(f'  Embeddings shape: {embeddings.shape}')

        pca = PCA(n_components=2)
        reducedEmbeddings = pca.fit_transform(embeddings)
        explainedVariance = pca.explained_variance_ratio_
        print(f'  PCA explained variance: PC1={explainedVariance[0]:.3f}, PC2={explainedVariance[1]:.3f}')

        savePCAPlot(reducedEmbeddings, classLabels, variantIndices, modelClass, plotsDirName)


if __name__ == '__main__':
    analyze()
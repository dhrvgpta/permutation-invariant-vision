For patch-training (D shuffletruffle), the following architectures were
experimented on using 5 epochs to gauge model effectiveness.

EXPERIMENT 1:
- Same architecture as standard, but with the final layer edited to produce
    4 quadrant outputs (2x2)

    nn.Conv2d(64, 128, kernel_size=4, stride=4, padding=0),
    nn.BatchNorm2d(128),
    nn.ReLU() # 2x2

- Results
    Test loss: 1.315 accuracy: 65.430
    Patch shuffle test loss for patch-size 16: 1.805 accuracy: 39.230
    Patch shuffle test loss for patch-size 8: 1.977 accuracy: 31.480

EXPERIMENT 2:
- Unlike before, the initial layer is edited to produce 4 quadrant outputs and
    then standard CNN architecture from there. I predict this will not perform
    better as it will overly reduce the feature space early on. However, it may
    close the gap between the various cases.

    self.featureExtractor = nn.Sequential(
    nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
    nn.BatchNorm2d(32),
    nn.ReLU(),
    nn.MaxPool2d(kernel_size=16, stride=16), # 2x2

    nn.Conv2d(32, 64, kernel_size=1, stride=1, padding=0),
    nn.BatchNorm2d(64),
    nn.ReLU(),
    # nn.MaxPool2d(kernel_size=2, stride=2), # 8x8

    nn.Conv2d(64, 128, kernel_size=1, stride=1, padding=0),
    nn.BatchNorm2d(128),
    nn.ReLU() # 2x2

- Results
    Test loss: 1.694 accuracy: 45.440
    Patch shuffle test loss for patch-size 16: 1.973 accuracy: 32.700
    Patch shuffle test loss for patch-size 8: 2.242 accuracy: 25.100

- Surprisingly, despite the reduction to a 2x2 feature space early on, the model
    still performs markedly better on standard vs 16x16 patches. The difference
    is admittedly smaller than before, but still much greater than I had
    predicted.

EXPERIMENT 3:
- Instead of shrinking the size of the feature space, what if I grow it?
    Increased sizes use mirroring for the boundary data which may help with
    location agnosticism in training.

    Essentially I just added this line to the beginning and adjusted the
    following feature space sizes accordingly.

    nn.ReflectionPad2d(16), # 64x64

- Results
    Test loss: 1.225 accuracy: 69.840
    Patch shuffle test loss for patch-size 16: 1.774 accuracy: 41.240
    Patch shuffle test loss for patch-size 8: 2.010 accuracy: 31.630

- This did not have the intended effect. Patch accuracy remained stagnant while
    standard accuracy improved by leaps and bounds. It improved so much, in
    fact, that I am considering adding such a layer to the standard architecture
    as well. 
    # Tried this with 10-epoch performance and it was comparable to the main
    # architecture
    
EXPERIMENT 4:
- At Ghupta's suggestion, I considered an approach that averaged the points
    across the corresponding sections of the feature space. I chose to implement
    this as a custom kernel in the first layer that averaged each quadrants
    points together. This should have eliminated the information from their
    shuffling, effectively downsizing the feature space in half in each 
    dimension.

    # A custom 17x17 kernel that returns the average of all four corners
    avg_kernel = torch.zeros((32, 3, 17, 17))
    for i, j in [(0, 0), (0, 16), (16, 0), (16, 16)]:
        avg_kernel[:, :, i, j] = 0.25

    # This code on how to apply a custom kernel to a given layer is taken
    # directly from ChatGPT -->
    conv1 = self.featureExtractor[0]
    with torch.no_grad():
        conv1.weight.copy_(avg_kernel)
    # <--

- Results
    Test loss: 1.440 accuracy: 57.490
    Patch shuffle test loss for patch-size 16: 2.033 accuracy: 30.410
    Patch shuffle test loss for patch-size 8: 2.182 accuracy: 24.170

- The CNN is STILL performing better on the original unshuffled images. I cannot
    fathom why since any such information should be effectively lost in the
    process of the averaging.

EXPERIMENT 5:
- After consulting Gemini regarding my averaging approach, it suggested I treat
    the individual images as batches of images (each quadrant representing one
    image). It informed me of the nn.AdaptiveAvgPool2d() layer which reduces an
    input to the target dimensions - ideal for an averaging of the "four images"
    that the model is being trained on. It then provided an implementation which
    I modified where possible; some lines are so straightforward it is hard to
    see how to modify them elsewise and are marked accordingly per the
    assignment instructions.

    [This was a successful attempt so the code is as committed]

- Results
    Test loss: 1.346 accuracy: 62.500
    Patch shuffle test loss for patch-size 16: 1.346 accuracy: 62.500
    Patch shuffle test loss for patch-size 8: 1.665 accuracy: 47.550

- Results (modified for N-shuffletruffle)
    Test loss: 1.445 accuracy: 57.030
    Patch shuffle test loss for patch-size 16: 1.445 accuracy: 57.030
    Patch shuffle test loss for patch-size 8: 1.445 accuracy: 57.030
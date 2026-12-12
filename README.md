# Permutation-invariant vision

Cut a picture into squares, shuffle them, and most image models fall apart. Dhruv Gupta and Lucas Stewart built nine models on CIFAR-10 to see which designs break, and which can't.

## Results

Test accuracy on normal images, and on the same images cut into 16×16 or 8×8 pixel squares and shuffled:

| Design | Type | Normal | 16×16 shuffled | 8×8 shuffled |
|---|---|---:|---:|---:|
| Standard | Fully connected | 65.6% | 29.7% | 21.8% |
| Standard | CNN | 88.0% | 55.8% | 34.6% |
| Standard | Transformer | 88.2% | 55.2% | 50.9% |
| Built for 16×16 shuffling | Fully connected | 67.9% | 67.9% | 33.7% |
| Built for 16×16 shuffling | CNN | 80.6% | 80.6% | 59.6% |
| Built for 16×16 shuffling | Transformer | 77.7% | 77.7% | 56.7% |
| Built for 8×8 shuffling | Fully connected | 70.6% | **70.6%** | **70.6%** |
| Built for 8×8 shuffling | CNN | 75.4% | **75.4%** | **75.4%** |
| Built for 8×8 shuffling | Transformer | 76.8% | **76.8%** | **76.8%** |

The models built for shuffling score the same whether or not the picture is shuffled. They read each square on its own, then combine the squares in a way that ignores their order. The price is about 11 to 13 points of accuracy on normal images for the CNN and transformer.

![Each image and its two shuffled versions land on the same point](pca_plots/pca-N-shuffletruffle-FC.png)

*The fully connected model built for 8×8 shuffling. Each marker is really three stacked on top of each other: an image and its two shuffled versions.*

The [full report](docs/report.md) covers every design, its settings and its training curves.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python main.py --model_class N-shuffletruffle-Attention --epochs 200 --batch_size 1024 --learning_rate 3e-4 --l2_regularization 0.01
```

`--model_class` takes `Plain-Old-CIFAR10`, `D-shuffletruffle` (16×16) or `N-shuffletruffle` (8×8), followed by `-FC`, `-CNN` or `-Attention`. The first run downloads CIFAR-10 into `data/`.

## Who did what

Dhruv built the fully connected and transformer models, the training code and the analysis. Lucas built the CNN models. David Crandall provided the starter code and shuffled test sets for CSCI-B 657 Computer Vision at Indiana University.

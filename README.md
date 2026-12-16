# VGG-style CNN vs. Compact ResNet (PyTorch, from scratch)

Two image classifiers, both written and trained from scratch in PyTorch: a VGG-style network and a compact residual network. They are compared on a 30,000-image, three-class dataset (**dogs, food, vehicles**).

## Results

| Model | Parameters | **Test accuracy** | Precision | Recall | F1 |
|---|---|---|---|---|---|
| VGG-style CNN | 1.7M | **85.5%** | 0.871 | 0.854 | 0.856 |
| Compact ResNet | 1.2M | **76.8%** | 0.841 | 0.768 | 0.769 |

Precision, recall and F1 are macro averages over the three classes, on the 4,500-image test split. **The VGG-style network won this run, but the comparison is not settled.** The ResNet reached 90.1% validation accuracy after its second epoch, then fell to 76.9% in the third, and a checkpointing bug (below) means the test used those third-epoch weights. Many of its test errors are dogs predicted as food.

## Data

- 30,000 images in three balanced classes (10,000 each), loaded with `torchvision.datasets.ImageFolder`.
- Random split of 70 / 15 / 15: 21,000 train, 4,500 validation and 4,500 test images.
- Images are resized to 32×32 for training. Larger sizes (64×64 and 224×224) were tried, but training was too slow on CPU.
- The dataset zip is attached to this repository's GitHub release.

## Models

**VGG-style CNN.** Four blocks of two 3×3 convolutions each (32 → 64 → 128 → 256 channels) with ReLU and 2×2 max pooling, followed by a classifier of 128 → 64 → 3 with dropout 0.5. Kaiming initialization for the convolutions and Xavier initialization for the linear layers. About 1.7 million parameters.

**Compact ResNet.** A 3×3 stem convolution (32 channels), then four residual stages with one BasicBlock each (32 → 64 → 128 → 256 channels). Each block has two 3×3 convolutions with BatchNorm and an identity or 1×1 projection shortcut. Global average pooling and a linear layer to 3 classes. It follows the ResNet-18 design but is much smaller, with one block per stage instead of two.

**Training.** Both models: Adam (learning rate 1e-3), cross-entropy loss, batch size 64, 3 epochs on CPU, with the intent of keeping the best checkpoint by validation accuracy (see the bug below). Both training loops include a StepLR scheduler with step size 3, which does not change the learning rate within 3 epochs.

## What I would change

- Fix the checkpoint bug, then train longer on a GPU with early stopping. Three epochs is too few to compare the two designs fairly, and the ResNet's drop in its last epoch looks like instability rather than a real limit.
- Use two blocks per stage to match ResNet-18, and add BatchNorm to the VGG-style network so the comparison isolates the effect of the skip connections.
- Fix a random seed and report results over several runs.

## Known limitations

- **Checkpoint bug.** The training loop saves `best_weights = model.state_dict()`, which keeps a reference to the live weights instead of a copy. The "best" weights therefore always equal the final epoch's weights. Using `copy.deepcopy(model.state_dict())` fixes it, and would have evaluated the ResNet at its 90.1%-validation epoch.
- The notebook cells were run out of order (for example, the image transform used by `ImageFolder` is defined in an earlier session). Run the cells top to bottom and define the transform before loading the data to reproduce the results.

## How to run

```bash
pip install torch torchvision torchinfo scikit-learn matplotlib seaborn
jupyter notebook vgg16_vs_resnet18_64x64.ipynb
```

The trained ResNet weights are saved in `resnet_best_model.pt`.

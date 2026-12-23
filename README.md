# CIFAR-10 Image Classifier (PyTorch CNN)

A Convolutional Neural Network (CNN) built with PyTorch to classify images from the CIFAR-10 dataset across 10 object classes.

## Dataset & Preprocessing
* **Dataset:** `torchvision.datasets.CIFAR10` (50,000 training images, 10,000 test images, 32×32 RGB).
* **Transformations:**
  * `ToTensor()` — scales pixel values from `[0, 255]` to `[0, 1]`.
  * `Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))` — normalizes pixel values to `[-1, 1]`.
* **DataLoaders:**
  * `trainloader`: batch size `64`, `shuffle=True`.
  * `testloader`: batch size `64`.

## Model Architecture
The `CNN` class (`nn.Module`) consists of three convolutional blocks followed by a two-layer fully connected classifier:

### Convolutional Layers (`conv_layers`)
1. `Conv2d(3, 32, kernel_size=3, padding=1)` → `ReLU()` → `MaxPool2d(2, 2)`
2. `Conv2d(32, 64, kernel_size=3, padding=1)` → `ReLU()` → `MaxPool2d(2, 2)`
3. `Conv2d(64, 128, kernel_size=3, padding=1)` → `ReLU()` → `MaxPool2d(2, 2)`

### Classifier (`fc_layers`)
* Flattened feature map size: `4 * 4 * 128 = 2048`
* `Linear(2048, 256)` → `ReLU()`
* `Linear(256, 10)`



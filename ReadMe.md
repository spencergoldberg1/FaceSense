<img src="images/FaceSense.png" alt="FaceSense logo">

# FaceSense: Emotion Detection from Faces with AlexNet

A research project on how a convolutional neural network learns to read facial expressions, using AlexNet as the framework. It began as a research project at **Florida Atlantic University** and has grown into a reproducible, containerized system for preparing data, training, evaluating and testing models.

**Author:** Spencer Goldberg · [Original presentation (PDF)](Emotion%20Recognition.pdf) · [Video](https://youtu.be/tQvNlkWWUNg)

![The FaceSense web app: the Architecture page lists every layer of AlexNet](docs/images/app.jpg)

## Contents

- [Research question](#research-question)
- [How the project evolved](#how-the-project-evolved)
- [How AlexNet reads a face](#how-alexnet-reads-a-face)
- [Distorting images to train the network](#distorting-images-to-train-the-network)
- [Dataset](#dataset)
- [Setup](#setup)
- [Running an experiment](#running-an-experiment)
- [Command line](#command-line)
- [Project structure](#project-structure)
- [Troubleshooting](#troubleshooting)
- [Limitations and responsible use](#limitations-and-responsible-use)
- [References](#references)
- [License and citation](#license-and-citation)

## Research question

How does a convolutional network turn the pixels of a face into a prediction about its expression, and how do changes to the training images (cropping, distorting and hiding parts of them) shape what it learns?

AlexNet is the framework because it is small enough to follow layer by layer: five convolution layers and three fully connected layers.

## How the project evolved

| | Original research project | Current system |
|---|---|---|
| Expressions | happy, sad | angry, disgusted, fearful, happy, neutral, sad, surprised |
| Images | 220 | 7,178 |
| Splits | training, validation | training, validation, test |
| Image changes | crop and mirror | crop, mirror, rotate, shift, shear, lighting, hidden patches |
| Hardware | Google Colab | local CUDA, Apple GPU or CPU, detected automatically |
| Software | notebooks | Python package, web app, command line, Docker, tests, CI |

The first models memorized their small training set far better than they handled new images. That result motivated the larger dataset, the stronger image changes and the separate test set. The original notebooks remain in the Git history ([run 1](https://github.com/spencergoldberg1/FaceSense/blob/f6e051a/AlexNet/Emotion%20Recognition/Emotion%20Recognition.ipynb), [run 2](https://github.com/spencergoldberg1/FaceSense/blob/5fd1485/AlexNet/Emotion%20Recognition/Emotion_Recognition_Alexnet.ipynb)).

## How AlexNet reads a face

```mermaid
flowchart LR
    A[Face image] --> B[Detect and crop face]
    B --> C[Grayscale, resize to 224x224, normalize]
    C --> D[5 convolution layers]
    D --> E[3 fully connected layers]
    E --> F[Softmax: one probability per emotion]
```

### Layer by layer

| Stage | Operation | Output (channels × height × width) |
|---|---|---|
| Input | grayscale copied to 3 channels | 3 × 224 × 224 |
| Conv 1 | 64 filters of 11×11, stride 4, ReLU, max pool | 64 × 27 × 27 |
| Conv 2 | 192 filters of 5×5, ReLU, max pool | 192 × 13 × 13 |
| Conv 3 | 384 filters of 3×3, ReLU | 384 × 13 × 13 |
| Conv 4 | 256 filters of 3×3, ReLU | 256 × 13 × 13 |
| Conv 5 | 256 filters of 3×3, ReLU, max pool | 256 × 6 × 6 |
| Classifier | dropout, 4096, dropout, 4096, output | 7 scores |

- A **convolution** slides a small filter across the image and records how strongly each region matches it.
- **ReLU** keeps positive responses and sets the rest to zero, which lets stacked layers learn non-linear patterns.
- **Max pooling** keeps the strongest response in each small window, so the image is condensed step by step and small shifts matter less.
- The **fully connected layers** combine the condensed features into a score for each emotion.
- **Dropout** randomly switches off units during training, so the network cannot depend on any single one.

### First-layer filters

These are the patterns the first layer searches for, mostly edges and contrasts at different angles. They come from ImageNet pretraining and are then adjusted on faces.

![AlexNet first-layer filters](docs/images/filters.png)

### Feature maps

Each row shows the five most active channels after one convolution layer. Early layers still resemble the face; deeper layers are coarser and respond to more abstract patterns. The face is a drawing, so that no real person's photo is published.

![Feature maps after each convolution layer](docs/images/feature-maps.png)

### Transfer learning

The network starts with weights learned on ImageNet. Its last layer is replaced with one output per emotion, and all layers are then fine-tuned with cross-entropy loss and the AdamW optimizer. Rarer emotions get a larger weight in the loss. The epoch with the best validation macro-F1 is kept.

## Distorting images to train the network

Every time a training image is used, it is changed at random. The network therefore rarely sees the same picture twice and has to learn the expression, not the photo.

![Examples of image distortions](docs/images/distortions.png)

| Change | What it teaches |
|---|---|
| Random crop to 60–100% of the area | recognize an expression from part of a face |
| Mirroring | left and right carry the same meaning |
| Rotation, shift, shear | tolerate head tilt and imperfect framing |
| Brightness and contrast | tolerate different lighting |
| Random erasing | do not rely on one feature, such as the mouth |

The panels are labelled examples of each idea; during training the amounts are random. Validation, testing and prediction use unaltered images.

## Dataset

The current experiments use 7,178 grayscale 48×48 face images in seven classes. The class counts match the test split of [FER2013](https://www.kaggle.com/datasets/msambare/fer2013). Images are **not** included in this repository.

Any dataset works if it has one folder of images per class:

```
data/raw/fer2013/
├── angry/
├── disgusted/
├── fearful/
├── happy/
├── neutral/
├── sad/
└── surprised/
```

Preparing a dataset makes stratified 70/15/15 splits with a fixed seed. Byte-identical images are kept once, and images filed under two emotions are dropped.

## Setup

### Option A: Docker (recommended)

Needs [Docker](https://docs.docker.com/get-docker/) with Compose.

```bash
git clone https://github.com/spencergoldberg1/FaceSense.git
```

```bash
cd FaceSense
```

```bash
./run.sh
```

Open http://localhost:8000. The first start downloads PyTorch and builds the image. The first training run downloads the pretrained AlexNet weights (about 233 MB).

Without the script (CPU only):

```bash
docker compose up --build
```

### Option B: Native

Needs [uv](https://docs.astral.sh/uv/). Use this on an Apple Silicon Mac, because Docker there cannot use the Apple GPU.

```bash
./run.sh --native
```

### Hardware detection

| Machine | Command | Trains on |
|---|---|---|
| Linux, or Windows with WSL2, with an NVIDIA GPU | `./run.sh` | CUDA |
| Apple Silicon Mac | `./run.sh --native` | Apple GPU (Metal) |
| Docker without an NVIDIA GPU | `./run.sh` | CPU |

For NVIDIA GPUs, install the driver and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). `run.sh` reads the driver's CUDA version, builds with a matching PyTorch and passes the GPU to the container. At start-up the app runs a test operation on the GPU and falls back to the CPU if it fails. Check what was detected:

```bash
uv run facesense doctor
```

## Running an experiment

1. **Add data.** Copy class folders to `data/raw/<name>/`, or upload a zip in the app.
2. **Prepare** the dataset to create the training, validation and test splits.
3. **Train.** AlexNet is the default; ResNet-18 and ResNet-50 are available for comparison.
4. **Evaluate** on the test set: accuracy, macro-F1, per-class precision and recall, and a confusion matrix.
5. **Try it** on a photo or your camera, then open the **inspector** to see inside the network (below).

### The web app

| Page | What it is for |
|---|---|
| **Overview** | Detected hardware, datasets, models and the next step to take |
| **Datasets** | Import images, create splits, see class balance and example images |
| **Train** | Pick a dataset and model, set epochs and batch size, watch loss and accuracy live |
| **Architecture** | Every layer of the selected model with output shapes and parameter counts |
| **Results** | Learning curves, per-class precision and recall, confusion matrix |
| **Playground** | Try a photo or camera frame; the **inspector** shows the network's input, where it looked, what each convolution layer responds to, and how training distorts the image |

The inspector is available for AlexNet. The heat map is Grad-CAM on the last convolution layer: it shows where the evidence for an emotion came from, not a complete explanation of the decision.

Results depend on the data, random seed and hardware, so run the evaluation on your own setup. Each run is saved under `runs/` with its settings and history.

To read results fairly, compare macro-F1 as well as accuracy (the classes are uneven), and use the confusion matrix to see which emotions are mistaken for one another.

## Command line

```bash
uv sync
```

```bash
uv run facesense prepare data/raw/fer2013
```

```bash
uv run facesense train --config configs/alexnet.toml --data data/processed/fer2013
```

```bash
uv run facesense evaluate runs/alexnet/best.pt --data data/processed/fer2013
```

```bash
uv run facesense predict runs/alexnet/best.pt photo.jpg
```

Redraw the figures in this README from a trained model:

```bash
uv run python scripts/make_figures.py runs/alexnet/best.pt
```

## Project structure

```
src/facesense/
  data.py        splits and image transformations
  models.py      AlexNet and comparison models, checkpoints
  engine.py      training and evaluation
  metrics.py     accuracy, F1, confusion matrix
  faces.py       face detection
  predict.py     classify new images
  hardware.py    CUDA / Apple GPU / CPU detection
  web.py         web app API
  workspace.py   datasets and training runs on disk
configs/         training settings per model
scripts/         figure generation
tests/           automated tests
Dockerfile, compose.yaml, compose.gpu.yaml, run.sh
```

Run the checks:

```bash
uv run pytest
```

```bash
uv run ruff check .
```

## Troubleshooting

| Problem | Fix |
|---|---|
| Port 8000 is in use | `PORT=8080 ./run.sh` |
| The app says CPU on an NVIDIA machine | Update the driver, check the Container Toolkit, then run `./run.sh` again |
| Out of memory while training | Lower the batch size |
| Training is slow on CPU | Use fewer epochs, or run on a GPU |
| No face found in a photo | The whole image is classified; use a clear, front-facing photo |

## Limitations and responsible use

- A facial expression is not a reliable measure of how someone feels.
- Performance across age, gender, skin tone, lighting and pose has not been measured.
- FER2013 images are small and some labels are ambiguous or wrong.
- Face detection finds mostly front-facing faces.
- This is research software. Do not use it to make decisions about people. Some uses of emotion recognition are legally restricted, for example at work and in schools under the EU AI Act.
- The app has no login and listens only on your own computer. Do not expose it to a network as it is.

## References

- Krizhevsky, Sutskever and Hinton, [ImageNet Classification with Deep Convolutional Neural Networks](https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html), 2012.
- Goodfellow et al., [Challenges in Representation Learning](https://arxiv.org/abs/1307.0414), 2013 (FER2013).
- Zhong et al., [Random Erasing Data Augmentation](https://arxiv.org/abs/1708.04896), 2017.

## License and citation

The code is released under the [MIT License](LICENSE). The license covers this software only. Datasets and pretrained weights keep their own terms: check the license of any image dataset you use (for example FER2013) and of the ImageNet-pretrained weights from torchvision before redistributing them or models built on them.

If you use FaceSense in research, please cite it. GitHub's "Cite this repository" button reads [CITATION.cff](CITATION.cff).

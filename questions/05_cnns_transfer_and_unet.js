window.QUIZ_BANK = window.QUIZ_BANK || [];
window.QUIZ_BANK.push({
  moduleId: "05",
  moduleTitle: "05 - CNNs Transfer Learning, Architectures & U-Net",
  sourceFiles: [
    "notes_md/Day05-CNNs(2)_morning_solutions.md",
    "notes_md/Day05-CNNs(2)_additional_solutions.md"
  ],
  questions: [
    {
      id: "05-q01",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "AlexNet vs ResNet-18 Parameter Efficiency",
      difficulty: "medium",
      question: "`ResNet-18` is substantially deeper than `AlexNet`, yet `ResNet-18` has only ~**11.7M** parameters whereas `AlexNet` has ~**61.1M** parameters. What architectural difference accounts for this ~5× gap?",
      options: [
        "`AlexNet` flattens a `6x6` feature map into dense layers (`9216 -> 4096 -> 4096 -> 1000`, ~58.6M params), whereas `ResNet-18` uses `AdaptiveAvgPool2d((1, 1))` before a single `Linear(512, 1000)` head.",
        "`AlexNet` uses `bias=True` on every convolutional layer without BatchNorm, whereas `ResNet-18` omits all biases and replaces its final three convolutional stages with parameter-free `1x1` projections.",
        "`AlexNet` processes `224x224` RGB images with an `11x11` stride-4 initial convolution containing ~40M weights, whereas `ResNet-18` starts with a `7x7` stride-2 convolution that uses ~80% fewer parameters."
      ],
      answerIndex: 0,
      explanation: "Over 95% of AlexNet's 61.1M parameters reside in its three fully connected classifier layers (`9216 -> 4096 -> 4096 -> 1000` $\\approx 58.6$M params). ResNet-18 collapses each `512`-channel final feature map to a single scalar via global average pooling (`AdaptiveAvgPool2d((1, 1))`) before a single `Linear(512, 1000)` layer (~513K params), investing its budget in deeper convolutions instead. Option B is false (`1x1` projections have weights and biases are tiny); Option C grossly overstates the `11x11` conv1 size ($64 \\times 3 \\times 11 \\times 11 \\approx 23$K params).",
      sourceSection: "## 2. Important CNN architectures"
    },
    {
      id: "05-q02",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "ResNet Degradation Problem & Skip Connections",
      difficulty: "hard",
      question: "When stacking many plain convolutional layers without skip connections, **training error** itself often degrades (increases) even without overfitting. How does a ResNet `BasicBlock` computing $y = F(x) + x$ resolve this?",
      options: [
        "It introduces a learnable scalar gate that automatically shrinks $F(x)$ toward zero whenever validation loss rises, acting as an adaptive early-stopping regulariser inside every block.",
        "It adds an identity path so $\\frac{\\partial y}{\\partial x} = \\frac{\\partial F}{\\partial x} + I$ preserves gradient flow and lets unused layers approximate identity by driving $F(x) \\to 0$.",
        "It concatenates $F(x)$ and $x$ along the channel axis so every deeper block retains direct access to raw low-level features without losing spatial resolution across stacked stages."
      ],
      answerIndex: 1,
      explanation: "In deep plain networks, optimising stacked non-linear layers to approximate an identity mapping is hard and gradients vanish across depth. With $y = F(x) + x$, backpropagation gains an unimpeded identity term ($\\frac{\\partial y}{\\partial x} = \\frac{\\partial F}{\\partial x} + I$), and driving weights toward zero yields $F(x) \\to 0 \\implies y \\approx x$ effortlessly. Option A invents a validation-driven gate; Option C describes U-Net/DenseNet-style concatenation rather than ResNet's additive residual.",
      sourceSection: "## 2. Important CNN architectures"
    },
    {
      id: "05-q03",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Inception v3 Bottlenecks & Factorised Convolutions",
      difficulty: "medium",
      question: "In `Inception v3` (~27.2M parameters), why does each Inception module place `1x1` convolutions ahead of larger spatial branches and factorise `7x7` convolutions into sequential `1x7` and `7x1` convolutions?",
      options: [
        "To eliminate all spatial pooling operations from the network and force every parallel branch to output identical single-channel scalar descriptors prior to global average pooling.",
        "To replace standard cross-correlation with exact mathematical deconvolution so the auxiliary classifier heads (`AuxLogits`) can reconstruct the original input image during training.",
        "To cut channel dimensionality and parameter/FLOP cost while capturing multi-scale spatial features and adding non-linearities across parallel branches."
      ],
      answerIndex: 2,
      explanation: "`1x1` bottleneck convolutions compress channel depth before expensive `3x3` or `5x5` kernels, and factorising a $7 \\times 7$ kernel (49 weights per channel pair) into a $1 \\times 7$ followed by a $7 \\times 1$ kernel (14 weights) preserves the $7 \\times 7$ receptive field at a fraction of the parameters and compute while adding an extra non-linearity. Option A is false (Inception modules still include pooling branches and multi-channel outputs); Option B misstates the purpose of `AuxLogits`.",
      sourceSection: "## 2. Important CNN architectures"
    },
    {
      id: "05-q04",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "U-Net Skip Connections vs ResNet Shortcuts",
      difficulty: "medium",
      question: "Why does a **U-Net** concatenate high-resolution encoder feature maps along the channel dimension (`dim=1`) into the matching upsampled decoder stages?",
      options: [
        "Encoder downsampling loses fine spatial localisation; concatenating encoder maps restores sharp boundaries alongside deep semantic context for pixel-wise outputs.",
        "Concatenating encoder maps halves the number of decoder channels at every stage, preventing the `ConvTranspose2d` layers from exploding in parameter count at full resolution.",
        "Concatenating encoder maps enforces an additive identity residual $y = F(x) + x$ across matching spatial scales without requiring any channel-projection convolutions in the decoder."
      ],
      answerIndex: 0,
      explanation: "Repeated downsampling in the U-Net encoder captures global semantic context ('what') at the expense of fine spatial coordinates ('where'). Channel-wise concatenation (`torch.cat([up, skip], dim=1)`) feeds high-resolution spatial boundaries directly into the decoder so subsequent convolutions fuse both context and localisation. Option B is false (concatenation *increases* channels before the decoder conv); Option C describes ResNet's element-wise addition rather than U-Net's concatenation.",
      sourceSection: "## 3. U-nets and upsampling"
    },
    {
      id: "05-q05",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Transposed Convolution vs Mathematical Deconvolution",
      difficulty: "hard",
      question: "Why is calling `nn.ConvTranspose2d` a **deconvolution** considered a technical misnomer in deep learning?",
      options: [
        "Because `nn.ConvTranspose2d` only applies fixed bilinear interpolation with zero trainable weights and therefore cannot approximate any inverse filtering operation.",
        "Because mathematical deconvolution computes the exact numerical inverse of a convolution ($W^{-1}$), whereas `ConvTranspose2d` only reverses the spatial shape mapping using learned weights ($W^T$).",
        "Because `nn.ConvTranspose2d` always requires `stride=1` and `padding=0` in PyTorch, making it incapable of reversing the downsampling factor of a strided encoder convolution."
      ],
      answerIndex: 1,
      explanation: "If a forward convolution is represented as multiplication by a sparse Toeplitz matrix $W$, exact mathematical deconvolution recovers the original input via $W^{-1}$ (which may not even exist). `ConvTranspose2d` instead multiplies by a learned matrix of the same shape as $W^T$, reversing the *spatial connectivity/dimensions* (upsampling) without inverting the prior convolution's numerical values. Options A and C falsely deny `ConvTranspose2d`'s learnable weights and strided upsampling.",
      sourceSection: "## Transposed convolutions"
    },
    {
      id: "05-q06",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Comparing Decoder Upsampling Mechanisms",
      difficulty: "medium",
      question: "Comparing the three decoder upsampling methods—**Nearest-neighbour / Bed of nails**, **Max Unpooling**, and **Transposed Convolution (`nn.ConvTranspose2d`)**—which statement accurately distinguishes their encoder dependencies and learnable parameters?",
      options: [
        "Nearest-neighbour and Max Unpooling both learn spatial interpolation kernels during backpropagation, whereas `ConvTranspose2d` is parameter-free and reuses encoder `argmax` pooling indices.",
        "Only Max Unpooling requires saved `argmax` indices from an encoder `MaxPool2d` (0 params), Nearest-neighbour needs neither indices nor params, and only `ConvTranspose2d` learns weights.",
        "Both Max Unpooling and `ConvTranspose2d` require saved `argmax` indices from the encoder to position upsampled pixels, whereas only Nearest-neighbour operates independently with learnable weights."
      ],
      answerIndex: 1,
      explanation: "Nearest-neighbour (repeating each pixel across a block) and Bed of nails (placing values in one corner with zeros elsewhere) have 0 trainable parameters and need no encoder side-information. Max Unpooling also has 0 trainable parameters, but requires the saved `argmax` indices from a paired encoder `MaxPool2d(return_indices=True)` to place activations back in their original coordinates. Only `ConvTranspose2d` learns weights (and optional biases) without needing encoder indices. Options A and C swap parameter ownership and pooling-index dependencies.",
      sourceSection: "## 3. U-nets and upsampling"
    },
    {
      id: "05-q07",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Checkerboard Artifacts in ConvTranspose2d",
      difficulty: "hard",
      question: "Why do `nn.ConvTranspose2d` layers often produce periodic **checkerboard artifacts** in generated or segmented images, and which hyperparameter choice directly mitigates them?",
      options: [
        "They arise when `padding` is non-zero because border zeros propagate inward; setting `padding=0` with `kernel_size=3, stride=2` eliminates the periodic grid pattern.",
        "They arise when `BatchNorm2d` is placed after `ConvTranspose2d` with `bias=True`; removing `BatchNorm2d` and replacing `ReLU` with `Sigmoid` guarantees uniform pixel overlap.",
        "They arise from uneven kernel overlap across output pixels when `stride > 1` and `kernel_size` is not divisible by `stride`; choosing `kernel_size` divisible by `stride` (or `Upsample` + `Conv2d`) mitigates them."
      ],
      answerIndex: 2,
      explanation: "When `ConvTranspose2d` stamps a $k \\times k$ kernel at spacing $s > 1$, output pixels receive contributions from differing numbers of kernel placements whenever $k$ is not evenly divisible by $s$ (e.g., `k=3, s=2` alternates between 1 and 2 overlaps), producing periodic bright/dark checkerboard artifacts. Using `k` divisible by `s` (e.g., `k=4, s=2` or `k=2, s=2`) or pairing `nn.Upsample` with a standard `Conv2d` removes uneven overlap. Options A and B misidentify the geometric cause.",
      sourceSection: "## Transposed convolutions"
    },
    {
      id: "05-q08",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Visualising First-Layer vs Deep CNN Filters",
      difficulty: "medium",
      question: "When inspecting pretrained `AlexNet` (`conv1` weight shape `(64, 3, 11, 11)`) or `ResNet-18` (`conv1` weight shape `(64, 3, 7, 7)`), why can first-layer filters be plotted directly as interpretable RGB images whereas deeper filters cannot?",
      options: [
        "First-layer filters have `in_channels=3` matching raw RGB pixel space (revealing Gabor-like edges and colour opponents), whereas deeper filters span dozens or hundreds of abstract feature channels.",
        "First-layer filters are constrained to `[0, 1]` during ImageNet training by an implicit normalisation step, whereas deeper filters contain negative weights that cannot be rescaled for display.",
        "First-layer filters are shared across all spatial positions of the input image, whereas deeper `ResNet-18` filters use locally connected untied weights that have no fixed `(k_h, k_w)` kernel shape."
      ],
      answerIndex: 0,
      explanation: "Each of the 64 kernels in `conv1` has shape `(3, k, k)` acting directly on the R, G, and B input channels, so normalising its values to `[0, 1]` renders an interpretable colour edge/blob detector. Deeper filters have shape `(C_in, k, k)` with $C_{\\text{in}} \\gg 3$ (e.g., 64, 128, 256, 512) operating on abstract intermediate activations with no 3-channel RGB meaning. Options B and C are false (first-layer weights also contain negative values and deeper convs are still weight-shared).",
      sourceSection: "## 1. Inspection of CNN filters"
    },
    {
      id: "05-q09",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Scratch Training vs Transfer Learning on Small Data",
      difficulty: "medium",
      question: "On a binary natural-image classification dataset of bees vs. ants (244 training RGB images, 153 test images), training a `ResNet-18` (~11.7M parameters) from scratch for 30 epochs yields **54.2%** test accuracy, whereas fine-tuning an ImageNet-pretrained `ResNet-18` reaches **94.8%**. What explains this gap?",
      options: [
        "`ResNet-18`'s residual skip connections suffer from vanishing gradients whenever the classification head has fewer than 10 output classes, unless initialised from a 1,000-class checkpoint.",
        "Fitting 11.7M random weights on 244 images causes severe overfitting, whereas ImageNet pretraining provides reusable natural-image features that transfer directly.",
        "Training from scratch with `lr=1e-2` keeps `BatchNorm2d` running statistics frozen at zero for 30 epochs, whereas pretrained checkpoints already store Bees & Ants running averages."
      ],
      answerIndex: 1,
      explanation: "An 11.7M-parameter CNN trained from scratch on just 244 images memorises training noise and fails to generalise (54.2%, barely above random 50% guessing). Pretraining on >14M diverse ImageNet images learns reusable edge, texture, and object-part representations that separate bees from ants cleanly even with minimal target data (94.8%). Option A is false (output class count does not cause vanishing gradients in ResNets); Option C is false (`BatchNorm2d` updates running stats every forward pass in `train()` mode).",
      sourceSection: "## 2. Transfer learning from ImageNet to Bees and Ants"
    },
    {
      id: "05-q10",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Domain Mismatch: MNIST vs ImageNet Pretraining",
      difficulty: "hard",
      question: "For a binary RGB natural-image task classifying bees vs. ants (244 training images), a `ResNet-18` pretrained on 60,000 grayscale **MNIST** digit images (resized and channel-repeated via `x.expand(3, 224, 224)`) achieves only **58.2%** test accuracy after fine-tuning, compared to **94.8%** for an ImageNet-pretrained `ResNet-18` (and 54.2% from scratch). Why does MNIST pretraining fail to transfer effectively here?",
      options: [
        "Calling `x.expand(3, 224, 224)` returns a non-contiguous view with zero stride along the channel axis, which prevents backpropagation from updating any `conv1` RGB weights during fine-tuning.",
        "Transfer learning only succeeds when the source dataset has at least as many classes as ImageNet (1,000), because 10-class MNIST representations collapse the 512-dim bottleneck to rank 10.",
        "Severe **domain mismatch**: monochrome handwritten digits on plain black backgrounds teach narrow stroke detectors that lack the colour, texture, and cluttered-background features needed for natural RGB photos."
      ],
      answerIndex: 2,
      explanation: "Effective transfer learning requires shared visual structure between source and target domains. MNIST's centred grayscale digits on uniform backgrounds teach simple high-contrast stroke filters that do not transfer to complex natural RGB insect photography (58.2% vs 54.2% from scratch). Option A is false (`expand` is only used during MNIST pretraining and is fully differentiable); Option B is false (the failure is visual domain mismatch, not a rigid 1,000-class requirement).",
      sourceSection: "## 2. Transfer learning from ImageNet to Bees and Ants"
    },
    {
      id: "05-q11",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Input Normalisation Stats for Pretrained Backbones",
      difficulty: "medium",
      question: "When fine-tuning an ImageNet-pretrained `ResNet-18` on a small RGB insect dataset (244 training images of bees and ants), normalising inputs with **ImageNet** channel statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) achieves **94.8%** test accuracy versus **93.5%** when normalising with the target dataset's own mean and standard deviation. Why?",
      options: [
        "Pretrained early convolutional filters and `BatchNorm2d` running statistics were calibrated on ImageNet-scaled inputs; matching that exact scaling keeps activations inside their expected operating range.",
        "Estimating per-channel mean and standard deviation on 244 images is numerically ill-conditioned in PyTorch and introduces `NaN` values into the blue channel during augmentation.",
        "ImageNet mean and standard deviation are theoretically optimal universal constants that accelerate gradient descent even when training a CNN from scratch on grayscale datasets."
      ],
      answerIndex: 0,
      explanation: "Pretrained weights—especially `conv1` filters and early `BatchNorm2d` running mean/variance buffers—were learned under ImageNet's channel normalisation. Changing the normalisation constants shifts the input distribution seen by those frozen/pretrained filters, degrading feature quality before adaptation. Option B is false (244 RGB images easily give finite stats); Option C is false (when training from scratch on a new dataset, you normalise with *that* dataset's own training stats).",
      sourceSection: "## 2. Transfer learning from ImageNet to Bees and Ants"
    },
    {
      id: "05-q12",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Feature Extraction vs Full Fine-Tuning",
      difficulty: "hard",
      question: "On a small natural-image dataset of bees and ants (244 training RGB images), frozen-backbone **feature extraction** (training only a new linear classification head on an ImageNet-pretrained `ResNet-18`) matches **full fine-tuning** at **94.8%** test accuracy while training much faster. Under which scenario should you instead prefer **full fine-tuning** (with a small learning rate) over freezing the entire ImageNet backbone?",
      options: [
        "When the target dataset has fewer than 100 images of everyday natural-scene animals, so unfreezing all 11.7M weights prevents the linear head from underfitting the small sample.",
        "When the target dataset has identical classes to ImageNet and strict GPU memory limits apply, because unfreezing all layers avoids storing intermediate activations for `model.fc`.",
        "When the target dataset is much larger and/or diverges moderately from ImageNet (e.g., medical or satellite imagery), so mid- and high-level filters can adapt without severe overfitting."
      ],
      answerIndex: 2,
      explanation: "Frozen feature extraction works best when the target dataset is small and visually similar to ImageNet (like Bees & Ants), avoiding overfitting and cutting backward-pass compute/memory. Full fine-tuning (using a small LR such as `1e-3` or `1e-4` so pretrained representations are gently adapted rather than destroyed) is preferred when the target dataset is much larger and/or shifts moderately away from natural RGB photos (e.g., medical scans or satellite imagery). Option A risks severe overfitting on <100 images; Option B is backwards because unfreezing the backbone *increases* activation memory for backpropagation.",
      sourceSection: "## 4. Transfer learning"
    },
    {
      id: "05-q13",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Receptive Field Growth & Stacked 3x3 Convs",
      difficulty: "medium",
      question: "How does replacing a single `5x5` convolution (`stride=1, padding=2, bias=False`) with two stacked `3x3` convolutions (`stride=1, padding=1, bias=False`, with `ReLU` between them) affect the **receptive field**, **parameter count** (for `C` input/output channels), and **non-linearity**?",
      options: [
        "Both have a $5 \\times 5$ receptive field, but the two stacked `3x3` layers require *more* parameters ($27C^2$ vs $25C^2$) in exchange for two non-linearities instead of one.",
        "Both achieve the exact same $5 \\times 5$ receptive field, while the two stacked `3x3` layers use fewer parameters ($18C^2$ vs $25C^2$) and introduce an extra non-linearity.",
        "The two stacked `3x3` layers expand the receptive field to $6 \\times 6$ while cutting parameters to $18C^2$, though they halve the output spatial resolution compared to a `5x5` conv."
      ],
      answerIndex: 1,
      explanation: "Two consecutive $3 \\times 3$ (`stride=1`) convolutions have a combined receptive field of $3 + (3 - 1) = 5 \\times 5$—matching a single $5 \\times 5$ conv—while using only $2 \\times 9C^2 = 18C^2$ parameters instead of $25C^2$ (28% fewer!) and inserting an additional `ReLU` non-linearity. Option A miscalculates $2 \\times 9 = 18$ as $27$; Option C miscomputes both the receptive field ($3+3=6$ instead of $5$) and spatial size (both preserve resolution).",
      sourceSection: "## 5. CNN receptive field"
    },
    {
      id: "05-q14",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "ConvTranspose2d with Padding & output_padding",
      difficulty: "medium",
      question: "An input feature map `x` of shape `(8, 64, 14, 14)` is upsampled with:\n```python\nup = nn.ConvTranspose2d(\n    in_channels=64, out_channels=32,\n    kernel_size=3, stride=2, padding=1, output_padding=1\n)\ny = up(x)\n```\nUsing $H_{\\text{out}} = (H_{\\text{in}} - 1) \\cdot s - 2p + k + \\text{output\\_padding}$, what is the exact shape of `y`?",
      options: [
        "`(8, 32, 27, 27)`",
        "`(8, 32, 30, 30)`",
        "`(8, 32, 28, 28)`"
      ],
      answerIndex: 2,
      explanation: "Substitute $H_{\\text{in}} = 14, s = 2, p = 1, k = 3, \\text{output\\_padding} = 1$:\n$$H_{\\text{out}} = (14 - 1) \\cdot 2 - 2(1) + 3 + 1 = 26 - 2 + 3 + 1 = 28$$\nThus `y` has shape `(8, 32, 28, 28)` (note why `output_padding=1` is needed to hit exact `28x28` when using `k=3, s=2, p=1`!). Option A (`27`) omits `output_padding=1`; Option B (`30`) omits `- 2p = -2`.",
      sourceSection: "## Transposed convolutions"
    },
    {
      id: "05-q15",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "U-Net Decoder Skip Concatenation Trace",
      difficulty: "medium",
      question: "In a U-Net decoder stage, `x` has shape `(4, 128, 16, 16)` and the matching encoder skip tensor `skip` has shape `(4, 64, 32, 32)`:\n```python\nup = nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, output_padding=0)(x)\nmerged = torch.cat([up, skip], dim=1)\nout = nn.Conv2d(128, 64, kernel_size=3, stride=1, padding=1)(merged)\n```\nWhat are the exact shapes of `merged` and `out`?",
      options: [
        "`merged`: `(4, 128, 32, 32)`, `out`: `(4, 64, 32, 32)`",
        "`merged`: `(4, 64, 32, 32)`, `out`: `(4, 64, 30, 30)`",
        "`merged`: `(4, 128, 34, 34)`, `out`: `(4, 64, 34, 34)`"
      ],
      answerIndex: 0,
      explanation: "Step-by-step:\n1. `ConvTranspose2d(128, 64, k=4, s=2, p=1)`: $H_{\\text{out}} = (16 - 1) \\cdot 2 - 2(1) + 4 = 30 - 2 + 4 = 32 \\implies$ `(4, 64, 32, 32)`.\n2. `torch.cat([up, skip], dim=1)`: concatenates along the channel axis ($64 + 64 = 128$) $\\implies$ `merged` is `(4, 128, 32, 32)`.\n3. `Conv2d(128, 64, k=3, s=1, p=1)`: preserves `32x32` spatial size and reduces channels to `64` $\\implies$ `out` is `(4, 64, 32, 32)`.\nOption B confuses concatenation with addition and forgets `padding=1`; Option C forgets `- 2p` in `ConvTranspose2d` (which would also fail `torch.cat` against `32x32`).",
      sourceSection: "## 3. U-nets and upsampling"
    },
    {
      id: "05-q16",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Numerical Transposed Convolution Trace",
      difficulty: "hard",
      question: "Trace the exact output of the following `F.conv_transpose2d` operation:\n```python\nx = torch.tensor([[[[1., 5.],\n                    [2., 3.]]]])      # shape (1, 1, 2, 2)\nkernel = torch.tensor([[[[0., 1.],\n                         [2., 3.]]]]) # shape (1, 1, 2, 2)\nout = F.conv_transpose2d(x, kernel, stride=1, padding=0)\n```\nWhat is the shape of `out` and the value of its central element `out[0, 0, 1, 1]`?",
      options: [
        "Shape `(1, 1, 3, 3)`, center value `13.0`",
        "Shape `(1, 1, 3, 3)`, center value `15.0`",
        "Shape `(1, 1, 4, 4)`, center value `15.0`"
      ],
      answerIndex: 1,
      explanation: "Output size: $(2 - 1) \\cdot 1 - 0 + 2 = 3 \\implies$ shape `(1, 1, 3, 3)`. Each input pixel scales the $2 \\times 2$ kernel stamped onto its corresponding $2 \\times 2$ output window, and overlaps are summed:\n- `x[0,0]=1` (rows 0–1, cols 0–1) contributes `1 * kernel[1,1] = 3` to `(1, 1)`.\n- `x[0,1]=5` (rows 0–1, cols 1–2) contributes `5 * kernel[1,0] = 10` to `(1, 1)`.\n- `x[1,0]=2` (rows 1–2, cols 0–1) contributes `2 * kernel[0,1] = 2` to `(1, 1)`.\n- `x[1,1]=3` (rows 1–2, cols 1–2) contributes `3 * kernel[0,0] = 0` to `(1, 1)`.\nSum at `(1, 1)` $= 3 + 10 + 2 + 0 = 15.0$ (full output: `[[0, 1, 5], [2, 15, 18], [4, 12, 9]]`). Option A omits the `2 * 1 = 2` contribution; Option C miscomputes output size as $2 \\times 2 = 4$.",
      sourceSection: "## Transposed convolutions"
    },
    {
      id: "05-q17",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "ResNet Downsampling BasicBlock Trace",
      difficulty: "hard",
      question: "An input tensor `x` of shape `(16, 64, 56, 56)` enters a ResNet-18 downsampling `BasicBlock`:\n```python\n# Main branch\nh = F.relu(bn1(nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False)(x)))\nh = bn2(nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False)(h))\n\n# Shortcut branch (downsample)\ns = bn_s(nn.Conv2d(64, 128, kernel_size=1, stride=2, padding=0, bias=False)(x))\n\nout = F.relu(h + s)\n```\nWhat is the exact shape of `out`, and why is the `1x1` stride-2 shortcut projection required instead of `h + x`?",
      options: [
        "`(16, 128, 28, 28)`; `h + x` fails on both channel depth (`128` vs `64`) and spatial size (`28x28` vs `56x56`), which the `1x1` stride-2 conv aligns simultaneously.",
        "`(16, 128, 28, 28)`; `h + x` only fails on channel depth (`128` vs `64`), because PyTorch automatically broadcasts `56x56` down to `28x28` during element-wise addition.",
        "`(16, 128, 29, 29)`; `h + x` fails on both channel depth (`128` vs `64`) and spatial size (`29x29` vs `56x56`), requiring a `1x1` stride-2 conv to match shapes."
      ],
      answerIndex: 0,
      explanation: "Trace both branches:\n- Main `conv1` (`k=3, s=2, p=1`): $H = \\lfloor (56 + 2 - 3)/2 \\rfloor + 1 = \\lfloor 55/2 \\rfloor + 1 = 28 \\implies$ `(16, 128, 28, 28)`.\n- Main `conv2` (`k=3, s=1, p=1`): preserves `(16, 128, 28, 28)`.\n- Shortcut `1x1` conv (`k=1, s=2, p=0`): $\\lfloor (56 - 1)/2 \\rfloor + 1 = \\lfloor 55/2 \\rfloor + 1 = 28 \\implies$ `(16, 128, 28, 28)`.\nDirect `h + x` fails on both channel depth (`128` vs `64`) and spatial resolution (`28x28` vs `56x56`), so the `1x1` stride-2 projection aligns both simultaneously. Option B falsely claims PyTorch broadcasts `56x56` to `28x28`; Option C rounds `55 / 2` up to `28` instead of floor division (`27 + 1 = 28`).",
      sourceSection: "## 2. Important CNN architectures"
    },
    {
      id: "05-q18",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Chained Non-Power-of-Two ConvTranspose2d + Conv2d",
      difficulty: "hard",
      question: "An input tensor `x` of shape `(2, 32, 8, 8)` is passed through a two-layer decoder stage (defaults: `dilation=1, output_padding=0`):\n```python\ndecoder_stage = nn.Sequential(\n    nn.ConvTranspose2d(32, 16, kernel_size=5, stride=3, padding=1),\n    nn.ReLU(),\n    nn.Conv2d(16, 8, kernel_size=3, stride=1, padding=0)\n)\ny = decoder_stage(x)\n```\nWhat is the exact output shape of `y`?",
      options: [
        "`(2, 8, 24, 24)`",
        "`(2, 8, 25, 25)`",
        "`(2, 8, 22, 22)`"
      ],
      answerIndex: 2,
      explanation: "Trace both layers sequentially:\n1. `ConvTranspose2d(32, 16, k=5, s=3, p=1)`: $H_1 = (8 - 1) \\cdot 3 - 2(1) + 5 = 21 - 2 + 5 = 24 \\implies$ `(2, 16, 24, 24)`.\n2. `Conv2d(16, 8, k=3, s=1, p=0)`: $H_2 = 24 - 3 + 1 = 22 \\implies$ `(2, 8, 22, 22)`.\nOption A (`24`) forgets the 2-pixel shrinkage of `Conv2d(..., padding=0)`; Option B (`25`) forgets to subtract 1 from $H_{\\text{in}}$ in `ConvTranspose2d` ($8 \\cdot 3 - 2 + 5 = 27 \\implies 27 - 2 = 25$).",
      sourceSection: "## Transposed convolutions"
    },
    {
      id: "05-q19",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "ConvTranspose2d Weight Shape & Param Count",
      difficulty: "medium",
      question: "Consider the upsampling layer:\n```python\nup = nn.ConvTranspose2d(in_channels=64, out_channels=32, kernel_size=4, stride=2, padding=1, bias=True)\n```\nWhat is the exact shape of `up.weight` and the total number of trainable parameters in `up`?",
      options: [
        "`up.weight`: `(64, 32, 4, 4)`, total trainable params: `32,800`",
        "`up.weight`: `(32, 64, 4, 4)`, total trainable params: `32,832`",
        "`up.weight`: `(64, 32, 4, 4)`, total trainable params: `32,768`"
      ],
      answerIndex: 0,
      explanation: "Unlike `nn.Conv2d` whose weight tensor has shape `(out_channels, in_channels, k_h, k_w)`, `nn.ConvTranspose2d` stores weights with shape `(in_channels, out_channels, k_h, k_w)` = `(64, 32, 4, 4)`. Trainable parameters:\n- Weights: $64 \\times 32 \\times 4 \\times 4 = 32,768$.\n- Biases (`out_channels=32`): $32$.\nTotal $= 32,800$. Option B swaps the weight channel dimensions and erroneously adds `in_channels=64` biases; Option C omits the 32 bias terms.",
      sourceSection: "## Transposed convolutions"
    },
    {
      id: "05-q20",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "ResNet Downsampling BasicBlock Parameter Count",
      difficulty: "hard",
      question: "How many total trainable parameters are in a **downsampling** `ResNet-18` `BasicBlock` (including its `1x1` stride-2 shortcut projection)?\n```python\nconv1   = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False)\nbn1     = nn.BatchNorm2d(128)\nconv2   = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False)\nbn2     = nn.BatchNorm2d(128)\nds_conv = nn.Conv2d(64, 128, kernel_size=1, stride=2, padding=0, bias=False)\nds_bn   = nn.BatchNorm2d(128)\n```",
      options: [
        "`221,696`",
        "`230,144`",
        "`230,528`"
      ],
      answerIndex: 1,
      explanation: "Sum trainable parameters across all six modules:\n- `conv1` (`bias=False`): $128 \\times 64 \\times 3 \\times 3 = 73,728$.\n- `conv2` (`bias=False`): $128 \\times 128 \\times 3 \\times 3 = 147,456$.\n- `ds_conv` (`1x1, bias=False`): $128 \\times 64 \\times 1 \\times 1 = 8,192$.\n- `bn1`, `bn2`, `ds_bn`: $3 \\times (2 \\times 128) = 768$.\nTotal $= 73,728 + 147,456 + 8,192 + 768 = 230,144$. Option A (`221,696`) omits the `ds_conv` + `ds_bn` shortcut branch ($-8,448$); Option C (`230,528`) forgets `bias=False` on all three convolutions ($+3 \\times 128 = +384$).",
      sourceSection: "## 2. Important CNN architectures"
    },
    {
      id: "05-q21",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "Frozen Backbone Transfer Learning Head Params",
      difficulty: "medium",
      question: "You freeze all parameters of a pretrained `ResNet-18` backbone (`requires_grad=False`) and replace `model.fc` with the custom classification head below (defaults: `bias=True` for `Linear`):\n```python\nmodel.fc = nn.Sequential(\n    nn.Linear(512, 128),\n    nn.BatchNorm1d(128),\n    nn.ReLU(),\n    nn.Dropout(0.3),\n    nn.Linear(128, 2)\n)\n```\nHow many **trainable** parameters (`requires_grad=True`) does the entire `model` now have?",
      options: [
        "`65,922`",
        "`66,048`",
        "`66,178`"
      ],
      answerIndex: 2,
      explanation: "Because the ResNet-18 backbone is frozen, only `model.fc` has `requires_grad=True`:\n- `Linear(512, 128, bias=True)`: $128 \\times (512 + 1) = 65,664$.\n- `BatchNorm1d(128)`: $2 \\times 128 = 256$.\n- `ReLU()`, `Dropout(0.3)`: $0$.\n- `Linear(128, 2, bias=True)`: $2 \\times (128 + 1) = 258$.\nTotal $= 65,664 + 256 + 258 = 66,178$. Option A (`65,922`) omits `BatchNorm1d(128)` ($-256$); Option B (`66,048`) omits the $128 + 2 = 130$ bias terms.",
      sourceSection: "## 4. Transfer learning"
    },
    {
      id: "05-q22",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "U-Net Decoder Block Parameter Count",
      difficulty: "hard",
      question: "How many total **trainable** parameters are in the U-Net decoder block below?\n```python\nself.up = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2, bias=True)\n# Output of self.up (64 ch) is concatenated with encoder skip (64 ch) -> 128 ch\nself.conv = nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False)\nself.bn   = nn.BatchNorm2d(64)\nself.act  = nn.ReLU()\n```",
      options: [
        "`106,752`",
        "`106,688`",
        "`106,560`"
      ],
      answerIndex: 1,
      explanation: "Sum trainable parameters across every layer (`ReLU` has 0):\n- `self.up` (`ConvTranspose2d(128, 64, k=2, bias=True)`): $128 \\times 64 \\times 2 \\times 2 + 64 = 32,768 + 64 = 32,832$.\n- `self.conv` (`Conv2d(128, 64, k=3, bias=False)`): $64 \\times 128 \\times 3 \\times 3 = 73,728$.\n- `self.bn` (`BatchNorm2d(64)`): $2 \\times 64 = 128$.\nTotal $= 32,832 + 73,728 + 128 = 106,688$. Option A (`106,752`) forgets `bias=False` on `self.conv` ($+64$); Option C (`106,560`) omits `BatchNorm2d(64)` ($-128$).",
      sourceSection: "## 3. U-nets and upsampling"
    },
    {
      id: "05-q23",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Freezing Backbone After Replacing model.fc",
      difficulty: "medium",
      question: "A student sets up feature extraction with a pretrained `ResNet-18`:\n```python\nmodel = models.resnet18(weights=ResNet18_Weights.DEFAULT)\nmodel.fc = nn.Linear(model.fc.in_features, 2)\nfor param in model.parameters():\n    param.requires_grad = False\noptimizer = torch.optim.Adam(model.fc.parameters(), lr=1e-3)\n```\nWhat happens when the training loop reaches `loss.backward()`?",
      options: [
        "It raises a `RuntimeError` (`does not require grad`) because freezing after replacing `model.fc` froze the new head too, leaving zero trainable parameters.",
        "It trains normally for feature extraction because passing `model.fc.parameters()` to `torch.optim.Adam` automatically re-enables `requires_grad=True` on those parameters.",
        "It runs without raising an error, but training loss stays completely constant across epochs because `optimizer.step()` silently skips parameters whose `.grad` is `None`."
      ],
      answerIndex: 0,
      explanation: "Because `model.fc` was replaced *before* looping over `model.parameters()` to set `requires_grad = False`, every parameter in the entire model—including the new `model.fc`—is frozen. Consequently, the forward output and `loss` have `requires_grad=False` and no `grad_fn`, so `loss.backward()` crashes immediately with a `RuntimeError`. Always freeze the backbone *before* replacing `model.fc`. Option B is false (`Adam` never mutates `requires_grad`); Option C is false (`loss.backward()` crashes before `optimizer.step()` is even reached).",
      sourceSection: "## 4. Transfer learning"
    },
    {
      id: "05-q24",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Loading Pretrained state_dict Head Mismatch",
      difficulty: "medium",
      question: "You saved weights from a 10-class MNIST `ResNet-18` (`mnist_resnet18.pt`) and now want to transfer them to a 2-class image classification model:\n```python\nmodel = models.resnet18(num_classes=2)\nmodel.load_state_dict(torch.load(\"mnist_resnet18.pt\"))\n```\nWhat occurs on line 2?",
      options: [
        "PyTorch loads the matching convolutional backbone weights cleanly and randomly re-initialises only `fc.weight` and `fc.bias` while issuing a shape-mismatch warning.",
        "PyTorch raises a `RuntimeError` due to size mismatch on `fc.weight` (`(10, 512)` in checkpoint vs `(2, 512)` in model) and `fc.bias` (`(10,)` vs `(2,)`).",
        "PyTorch overwrites `model.fc` with the saved `(10, 512)` linear layer automatically, so the forward pass unexpectedly returns 10 logits instead of 2."
      ],
      answerIndex: 1,
      explanation: "`load_state_dict` (with default `strict=True`) verifies that every parameter key and tensor shape matches identically between the checkpoint and the model. Because the checkpoint contains a 10-class head and `model` was instantiated with `num_classes=2`, PyTorch raises a `RuntimeError` on `fc.weight` and `fc.bias`. Fix: instantiate `models.resnet18(num_classes=10)`, call `load_state_dict(...)`, and *then* replace `model.fc = nn.Linear(512, 2)`. Options A and C describe behaviour that `load_state_dict` never performs.",
      sourceSection: "## 2. Transfer learning from ImageNet to Bees and Ants"
    },
    {
      id: "05-q25",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "F.conv_transpose2d 2D vs 4D Tensor Bug",
      difficulty: "medium",
      question: "A student attempts to run a 2D transposed convolution in PyTorch with the following code:\n```python\nx = torch.tensor([[1., 5.], [2., 3.]])\nkernel = torch.tensor([[0., 1.], [2., 3.]])\nout = F.conv_transpose2d(x, kernel, stride=1, padding=0)\n```\nWhat happens when line 3 executes?",
      options: [
        "It succeeds and returns a 2D tensor of shape `(3, 3)` because `F.conv_transpose2d` automatically unsqueezes 2D inputs to `(1, 1, H, W)`.",
        "It succeeds, treating the first dimension as `batch_size=2` and the second as `in_channels=2`, and returns a 1D tensor of shape `(3,)`.",
        "It raises a `RuntimeError` because `F.conv_transpose2d` requires a 3D/4D input `(B, C_in, H, W)` and a 4D weight tensor `(C_in, C_out, k_h, k_w)`."
      ],
      answerIndex: 2,
      explanation: "PyTorch's `F.conv_transpose2d` strictly expects a 4D weight tensor `(in_channels, out_channels, k_h, k_w)` and a 3D `(C, H, W)` or 4D `(B, C, H, W)` input tensor. Passing raw 2D `(2, 2)` matrices raises a `RuntimeError` complaining about expected weight/input dimensionality. Fix: reshape or construct both as 4D tensors of shape `(1, 1, 2, 2)`. Options A and B falsely claim automatic unsqueezing or reinterpretation.",
      sourceSection: "## Transposed convolutions"
    },
    {
      id: "05-q26",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Epoch Loss Averaging Bug with Uneven Final Batch",
      difficulty: "hard",
      question: "A student computes epoch training loss using `nn.CrossEntropyLoss()` (default `reduction='mean'`):\n```python\ntrain_loss = 0.0\nfor X, y in train_loader:  # batch_size=32, dataset size=244 (7 batches of 32 + 1 of 20)\n    optimizer.zero_grad()\n    loss = criterion(model(X), y)\n    loss.backward()\n    optimizer.step()\n    train_loss += loss.item()\nepoch_loss = train_loss / len(train_loader.dataset)\n```\nWhat is wrong with `epoch_loss`, and how should it be fixed for an exact per-sample average?",
      options: [
        "It overestimates the true epoch loss by ~30.5× because `reduction='mean'` sums over all 244 samples; fix by dividing `train_loss` by `len(train_loader)` (`8`) for an unbiased average.",
        "It underestimates the true epoch loss by ~8× because `loss.item()` drops gradients; fix by accumulating `train_loss += loss` and dividing by `len(train_loader)` (`8`) after the loop.",
        "It underestimates the true epoch loss by ~30.5× (and `/ len(train_loader)` still over-weights the 20-sample final batch); fix with `train_loss += loss.item() * X.size(0)` before `/ 244`."
      ],
      answerIndex: 2,
      explanation: "`CrossEntropyLoss(reduction='mean')` already averages loss over the current batch. Summing 8 batch means and dividing by `len(train_loader.dataset)` (`244`) divides by the batch size a second time, underestimating `epoch_loss` by `244 / 8 = 30.5×`. Simply dividing by `len(train_loader)` (`8`) is still biased because it weights the final 20-sample batch equally with the seven 32-sample batches. The exact fix is `train_loss += loss.item() * X.size(0)` followed by `train_loss / len(train_loader.dataset)`. Option A reverses the scaling error and misses the uneven-batch bias; Option B misattributes the bug to `loss.item()` (and accumulating `loss` tensors leaks the autograd graph).",
      sourceSection: "## 2. Transfer learning from ImageNet to Bees and Ants"
    }
  ]
});

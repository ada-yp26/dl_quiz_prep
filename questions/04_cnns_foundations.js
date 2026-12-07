window.QUIZ_BANK = window.QUIZ_BANK || [];
window.QUIZ_BANK.push({
  moduleId: "04",
  moduleTitle: "04 - CNNs Foundations",
  sourceFiles: [
    "notes_md/Day04-CNNs(1)_morning_solutions.md",
    "notes_md/Day04-CNNs(1)_afternoon_solutions.md"
  ],
  questions: [
    {
      id: "04-q01",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Translation Equivariance vs Invariance",
      difficulty: "medium",
      question: "A standard `nn.Conv2d` layer shares the same learnable kernels across all spatial positions of an input image. Which statement accurately distinguishes **translation equivariance** from **translation invariance** in convolutional neural networks (such as LeNet-5)?",
      options: [
        "Convolutional layers are translation-equivariant (shifting the input shifts the feature map proportionally), whereas pooling layers like `MaxPool2d` introduce approximate local translation invariance.",
        "Convolutional layers are strictly translation-invariant because weight sharing averages activations across all spatial positions, whereas `MaxPool2d` restores spatial equivariance before the classifier.",
        "Convolutional layers only exhibit translation equivariance when `padding=0` and `stride=2`, whereas zero-padding breaks weight sharing and forces the network to learn separate kernels at every pixel."
      ],
      answerIndex: 0,
      explanation: "Because a convolutional layer applies the exact same filter at every spatial position, shifting the input image by $(\\Delta h, \\Delta w)$ shifts the resulting feature map by the same displacement (up to border effects)—this is **translation equivariance**. Approximate local **translation invariance** (where small input shifts leave the output unchanged) is introduced by pooling layers such as `MaxPool2d`, which keep only the maximum activation within each local window. Option B swaps the two properties and misstates how convolution works; Option C is false because zero-padding still shares the same kernel weights across all positions.",
      sourceSection: "# How would you identify these images?"
    },
    {
      id: "04-q02",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Multi-Channel Convolutions",
      difficulty: "medium",
      question: "In an `nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, bias=True)` layer applied to an RGB image, how is a single scalar activation at spatial coordinate `(i, j)` in output channel `c` computed?",
      options: [
        "A single shared 2D $3 \\times 3$ kernel is applied identically to each of the 3 RGB channels, and the resulting 3 scalar responses are linearly recombined using a $3 \\times 16$ projection matrix.",
        "Filter `c` has shape `(3, 3, 3)` spanning all 3 input channels; its 27 element-wise products over the local $3 \\times 3$ RGB patch are summed together, and scalar bias `b[c]` is added.",
        "Each output channel `c` selects one of the 3 RGB channels cyclically (`c % 3`), applies an independent 2D $3 \\times 3$ kernel to that single input plane, and adds a shared layer-wide bias."
      ],
      answerIndex: 1,
      explanation: "In a standard 2D convolution, each of the `out_channels=16` filters has shape `(in_channels, k_h, k_w) = (3, 3, 3)`. At spatial position `(i, j)`, filter `c` takes the dot product across all $3 \\times 3 \\times 3 = 27$ patch values and adds its own scalar bias `b[c]`. Option A describes a depthwise-separable approximation rather than standard `nn.Conv2d`; Option C describes an incorrect single-channel pairing with a shared bias.",
      sourceSection: "# How would you identify these images?"
    },
    {
      id: "04-q03",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Dilated Convolutions & Receptive Field",
      difficulty: "hard",
      question: "Compare two layers operating on a feature map of shape `(B, C, 32, 32)` with `bias=False`: Layer A is `nn.Conv2d(C, C, kernel_size=3, stride=1, padding=2, dilation=2)` and Layer B is `nn.Conv2d(C, C, kernel_size=5, stride=1, padding=2, dilation=1)`. How do they compare in output spatial resolution, receptive field footprint, and parameter count?",
      options: [
        "Both preserve the $32 \\times 32$ spatial resolution and have identical $5 \\times 5$ parameter counts ($25C^2$), but Layer A achieves a larger $7 \\times 7$ receptive field because dilation expands the footprint.",
        "Layer A downsamples the output to $16 \\times 16$ with $9C^2$ parameters, whereas Layer B preserves the $32 \\times 32$ spatial resolution with $25C^2$ parameters and an identical $5 \\times 5$ receptive field.",
        "Both preserve the $32 \\times 32$ spatial resolution and span a $5 \\times 5$ receptive field, but Layer A uses only $9C^2$ parameters compared to Layer B's $25C^2$ parameters."
      ],
      answerIndex: 2,
      explanation: "For Layer A (`k=3, d=2`), the effective kernel size is $k_{\\text{eff}} = 2(3 - 1) + 1 = 5$, so with `padding=2, stride=1` its output size is $32 + 2(2) - 5 + 1 = 32$. Because dilation only inserts gaps between the $3 \\times 3$ weights, Layer A still has only $9C^2$ parameters, whereas Layer B (`k=5, d=1`) has the same $5 \\times 5$ footprint and $32 \\times 32$ output but requires $25C^2$ parameters. Option A miscalculates both the parameter count and receptive field of Layer A; Option B confuses `dilation=2` with `stride=2`.",
      sourceSection: "# Convolutions - extensions"
    },
    {
      id: "04-q04",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "MaxPool2d vs Strided Conv2d",
      difficulty: "medium",
      question: "Both `nn.MaxPool2d(kernel_size=2, stride=2)` and `nn.Conv2d(C, C, kernel_size=2, stride=2)` halve the height and width of a `(B, C, H, W)` feature map. What is the key functional difference between them during training and backpropagation?",
      options: [
        "`MaxPool2d` operates independently per channel with zero learnable parameters and routes gradients only to each window's winning argmax pixel, whereas strided `Conv2d` mixes channels via learned weights.",
        "`MaxPool2d` mixes activations across all `C` input channels using fixed uniform weights, whereas strided `Conv2d` operates strictly channel-by-channel and routes gradients only through the maximum pixel.",
        "`MaxPool2d` requires `C` learnable scaling parameters per layer to preserve activation variance after halving resolution, whereas strided `Conv2d` only learns biases when `stride` equals `kernel_size`."
      ],
      answerIndex: 0,
      explanation: "`MaxPool2d(2, 2)` is parameter-free, operates independently on each channel, provides local shift invariance, and during backpropagation passes the incoming gradient exclusively to the single spatial location that achieved the maximum in each $2 \\times 2$ window. By contrast, a strided `Conv2d(C, C, k=2, s=2)` learns $4C^2$ (+ bias) weights that linearly combine all `C` channels across each window. Options B and C swap channel mixing, gradient routing, and parameter ownership.",
      sourceSection: "# LeNet5"
    },
    {
      id: "04-q05",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Cross-Correlation vs Mathematical Convolution",
      difficulty: "hard",
      question: "PyTorch's `nn.Conv2d` and `F.conv2d` actually compute 2D **cross-correlation** (sliding the kernel directly without flipping it 180°). Why does omitting the 180° kernel flip not restrict the expressive power of a trained CNN?",
      options: [
        "Because `nn.ReLU()` applied after every convolutional layer is an even function that makes the forward output completely invariant to 180° rotations of any kernel.",
        "Because the kernel weights are learned end-to-end via backpropagation, so any network can simply learn the 180°-rotated version of the weights that true mathematical convolution would have learned.",
        "Because backpropagation automatically flips every convolutional kernel 180° during `optimizer.step()`, making forward cross-correlation mathematically identical to convolution after the first update."
      ],
      answerIndex: 1,
      explanation: "If true mathematical convolution with kernel $K$ produces an optimal feature map, cross-correlation with the 180°-flipped kernel $K^{\\text{rot}}$ produces the exact same output. Since kernel weights are free parameters learned by gradient descent, cross-correlation and convolution span the exact same hypothesis class (the distinction only matters when plugging in a *fixed, asymmetric* handcrafted kernel like a directional Sobel filter). Option A is false (`ReLU` is not even), and Option C confuses the backward-pass gradient computation with mutating stored weights.",
      sourceSection: "# Excercise 1 to # Excercise 4"
    },
    {
      id: "04-q06",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Activation Maximisation & Total Variation",
      difficulty: "hard",
      question: "In **activation maximisation**, a trained CNN is placed in `model.eval()` and we optimise a synthetic input image `x` (with `requires_grad=True`) to minimise `loss = -f[0, fi, 4, 4] + lambda * total_variation(x)` using `Adam([x], lr=0.1)`, where `f` is an intermediate convolutional feature map and `fi` is a chosen filter index. Why does this objective combine a negated activation term with Total Variation (TV) regularisation while optimising `x` instead of the network weights?",
      options: [
        "Minimising `-f[0, fi, 4, 4]` performs gradient ascent on `x` with frozen weights, while TV penalises sharp pixel jumps to suppress high-frequency adversarial noise.",
        "Minimising `-f[0, fi, 4, 4]` performs gradient descent to align `x` with the filter's zero-mean weight distribution, while TV constrains the $L_2$ norm of the frozen convolutional kernels.",
        "Minimising `-f[0, fi, 4, 4]` updates both `x` and `BatchNorm2d` running statistics simultaneously, while TV prevents `Dropout2d` masks from zeroing out the target channel `fi`."
      ],
      answerIndex: 0,
      explanation: "Because PyTorch optimisers perform gradient *descent*, minimising `-f[0, fi, 4, 4]` with `Adam([x], ...)` performs gradient *ascent* on the synthetic input `x` while keeping all model weights fixed. Without TV (`lambda = 0`), unconstrained pixel optimisation exploits high-frequency adversarial noise patterns; adding `total_variation(x)` penalises large differences between neighbouring pixels to yield smooth, interpretable visual patterns. Option B is false (`-f` performs gradient ascent rather than zero-mean alignment, and TV regularises spatial differences in `x`, not kernel $L_2$ norms); Option C is false (`model.eval()` freezes `BatchNorm2d` running statistics and disables `Dropout2d`, and `Adam([x])` only updates `x`).",
      sourceSection: "## Excercise — Feature Maps, Activation Maximisation & Saliency Maps"
    },
    {
      id: "04-q07",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Spatial Regularisation with Dropout2d",
      difficulty: "hard",
      question: "Why is `nn.Dropout2d(p)` typically preferred over element-wise `nn.Dropout(p)` immediately after convolutional layers, and how does PyTorch keep expected activation magnitudes consistent between `model.train()` and `model.eval()`?",
      options: [
        "`Dropout2d` drops random $2 \\times 2$ blocks and scales surviving pixels by `(1 - p)` during training so no rescaling is needed when the mask is turned off at inference.",
        "`Dropout2d` zeroes entire channels during both `train()` and `eval()`, using Monte Carlo averaging over multiple forward passes to keep expected activation magnitudes constant.",
        "`Dropout2d` zeroes entire 2D feature channels so correlated neighbouring pixels cannot trivially reconstruct dropped entries, and scales surviving channels by $1/(1-p)$ during training."
      ],
      answerIndex: 2,
      explanation: "Adjacent pixels within a convolutional feature map are strongly spatially correlated, so zeroing isolated pixels (`nn.Dropout`) is easily compensated by immediate neighbours. `nn.Dropout2d(p)` drops whole channels independently, forcing redundant cross-channel representations. To keep $\\mathbb{E}[h]$ identical when dropout is disabled in `model.eval()`, PyTorch uses inverted dropout—scaling surviving activations by $\\frac{1}{1-p}$ during `train()`. Option A gets both the mask shape and scaling factor backwards (`(1-p)` instead of `1/(1-p)`); Option B falsely claims `Dropout2d` remains active in `eval()`.",
      sourceSection: "# Excercise 1 to # Excercise 4"
    },
    {
      id: "04-q08",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "LogSoftmax & Numerical Stability",
      difficulty: "medium",
      question: "Why does a PyTorch multi-class classifier typically use `nn.LogSoftmax(dim=1)` paired with `nn.NLLLoss()` (which is equivalent to raw logits with `nn.CrossEntropyLoss()`) instead of computing `torch.log(torch.softmax(logits, dim=1))`?",
      options: [
        "Fused `LogSoftmax` uses the log-sum-exp trick directly in log-space, preventing `exp(logits)` overflow or underflow to `0` (which would cause `log(0) = -inf` and `NaN` gradients).",
        "Computing `torch.log(torch.softmax(logits))` alters the location of the loss minimum because `log` is non-monotonic on `(0, 1)`, whereas `LogSoftmax` preserves the true argmax.",
        "`nn.NLLLoss()` requires strictly positive probability inputs in `[0, 1]` and automatically clamps out-of-range values, whereas `torch.log` produces negative numbers that break backpropagation."
      ],
      answerIndex: 0,
      explanation: "For large-magnitude logits, naive `softmax` can overflow `exp(z)` to `inf` or underflow small class probabilities to exact `0.0`, making `torch.log(0.0) = -inf` and producing `NaN` gradients. `LogSoftmax` shifts logits by $\\max_j z_j$ via the log-sum-exp identity to compute log-probabilities stably while yielding the exact same mathematical loss and gradients. Option B is false (`log` is strictly monotonic); Option C is false (`NLLLoss` expects log-probabilities $\\le 0$, not probabilities in `[0, 1]`).",
      sourceSection: "# LeNet5"
    },
    {
      id: "04-q09",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Data Augmentation & Distribution Mismatch",
      difficulty: "medium",
      question: "A compact CNN (two `Conv2d` + `MaxPool2d` blocks followed by a linear classifier) is trained on FashionMNIST ($28 \\times 28$ centred grayscale clothing images) for 3 epochs with Adam (`lr=1e-3`). Without augmentation it reaches **87%** test accuracy, and adding `RandomRotation(10)` maintains **87%**. However, stacking four training transforms—`RandomHorizontalFlip()`, `RandomRotation(10)`, `RandomAffine(0, translate=(0.1, 0.1))`, and `RandomResizedCrop((28, 28))` (with default PyTorch arguments)—drops test accuracy to **79%**. What is the most likely root cause?",
      options: [
        "`RandomHorizontalFlip` flips asymmetric clothing items like coats and sandals into opposite classes, injecting roughly 8% label noise into the FashionMNIST training set.",
        "Default `RandomResizedCrop` uses `scale=(0.08, 1.0)`, frequently cropping tiny unrecognisable fragments of $28 \\times 28$ garments and creating a severe train–test distribution mismatch.",
        "Stacking four torchvision transforms quadruples the effective batch size per epoch, causing Adam with `lr=1e-3` to overshoot the validation minimum within 3 epochs."
      ],
      answerIndex: 1,
      explanation: "Default `RandomResizedCrop` samples crops down to 8% of the original area (`scale=(0.08, 1.0)`). On small, centred $28 \\times 28$ FashionMNIST images, such extreme crops discard global silhouette information and show zoomed-in texture patches that never appear in the clean test set, degrading accuracy to 79% over a short 3-epoch run. Option A is false (horizontally flipping a coat or sandal preserves its garment class); Option C is false (transforms modify each sample on the fly without changing batch size).",
      sourceSection: "# Excercise 1 to # Excercise 4"
    },
    {
      id: "04-q10",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Interpreting Saliency Maps",
      difficulty: "hard",
      question: "You compute a saliency map `|torch.autograd.grad(logp[0, pred], x)[0]|` for a trained MNIST classifier's predicted class log-probability `logp[0, pred]` on a digit `3`, and notice bright saliency values on several **pure-black background pixels** (`x[0, 0, i, j] = 0`) right next to the open left side of the `3`. How should you interpret this?",
      options: [
        "It indicates a bug in `torch.autograd.grad`, because any input pixel with intensity `0` contributes zero to the forward dot product and therefore must have zero gradient.",
        "It reflects the magnitude of the first-layer `Conv2d` kernel weights stored at spatial coordinates `(i, j)`, which remain large regardless of whether the input pixel is bright or dark.",
        "It means the predicted class score is highly sensitive to brightening those pixels—for example, turning them white could close the loop of the `3` and shift the prediction toward `8`."
      ],
      answerIndex: 2,
      explanation: "A saliency map measures local partial derivatives $\\left|\\frac{\\partial \\log p(\\hat{y} \\mid x)}{\\partial x_{ij}}\\right|$. Even if $x_{ij} = 0$, the derivative with respect to $x_{ij}$ depends on the downstream weights and active ReLU paths, not on $x_{ij}$ itself—so background pixels whose brightening would turn a `3` into an `8` naturally have large gradient magnitudes! Option A confuses the gradient w.r.t. a weight ($\\propto x_{ij}$) with the gradient w.r.t. the input ($\\propto w$); Option B confuses input gradients with kernel weights.",
      sourceSection: "## Excercise — Feature Maps, Activation Maximisation & Saliency Maps"
    },
    {
      id: "04-q11",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Train vs Test Transform Pipelines",
      difficulty: "medium",
      question: "A practitioner accidentally passes the training transform pipeline (including `RandomRotation(20)` and `RandomResizedCrop`) into `val_dataset` and `test_dataset` as well. What is the primary consequence during model development and evaluation?",
      options: [
        "Validation and test metrics become stochastic and biased downward relative to canonical deployment inputs, making early stopping and hyperparameter comparisons noisy and unreliable.",
        "Validation loss drops artificially below training loss because `DataLoader(shuffle=False)` caches the first random augmentation identically across every epoch.",
        "Test labels leak into the training set through shared `torchvision.transforms` random state, artificially inflating reported test accuracy well above true generalisation."
      ],
      answerIndex: 0,
      explanation: "Validation and test sets should only undergo deterministic preprocessing (`ToTensor`, `Normalize`) so that performance is reproducible and reflects true deployment inputs. Leaving random geometric distortions in `val_dataset`/`test_dataset` evaluates the model on degraded, changing inputs every epoch, adding variance and downward bias to validation/test curves. Option B is false (`transforms` run freshly inside `__getitem__` every epoch); Option C is false (random transforms do not leak test labels into training).",
      sourceSection: "# Excercise 1 to # Excercise 4"
    },
    {
      id: "04-q12",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "BatchNorm2d & Dropout2d Behaviour",
      difficulty: "medium",
      question: "Consider a CNN whose convolutional blocks follow the pattern `Conv2d -> BatchNorm2d -> ReLU -> Dropout2d(p=0.2) -> MaxPool2d`. What occurs if you evaluate a single image (`batch_size=1`) while accidentally leaving the model in `model.train()` mode?",
      options: [
        "Both `BatchNorm2d` and `Dropout2d` automatically detect `batch_size=1` and fall back to inference behaviour, so predictions stay deterministic while running statistics remain frozen.",
        "`BatchNorm2d` normalises using noisy single-image statistics and pollutes its running averages, while `Dropout2d` randomly zeroes whole channels and rescales survivors by $1/(1-p)$.",
        "`BatchNorm2d` freezes its affine parameters $\\gamma, \\beta$ and stops normalising activations, while `Dropout2d` averages predictions across all $2^C$ channel masks during the forward pass."
      ],
      answerIndex: 1,
      explanation: "In `model.train()` mode, `BatchNorm2d` normalises each channel using the current batch's mean and variance and updates its non-trainable running EMA buffers (distinct from its $2C$ trainable affine parameters $\\gamma, \\beta$), so evaluating a single image uses noisy stats and corrupts those buffers. Meanwhile, `Dropout2d` remains active, zeroing entire channels with probability $p$ and scaling surviving channels by $1/(1-p)$. Option A is false (PyTorch never auto-switches to `eval()` for `batch_size=1`); Option C is false (`BatchNorm2d` still normalises in `train()` mode and `Dropout2d` samples one mask rather than averaging all $2^C$ masks).",
      sourceSection: "# Excercise 1 to # Excercise 4"
    },
    {
      id: "04-q13",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Padding & Border Information",
      difficulty: "medium",
      question: "Suppose you stack five consecutive $3 \\times 3$ `nn.Conv2d` layers (`stride=1, dilation=1`) on a $28 \\times 28$ image using `padding=0` throughout instead of `padding=1`. Which combination of effects occurs?",
      options: [
        "Spatial resolution shrinks from $28 \\times 28$ to $18 \\times 18$, the receptive field stops expanding after layer 1, and total parameter count drops because kernels become smaller near borders.",
        "Spatial resolution shrinks by 2 pixels per layer to $18 \\times 18$, and border/corner pixels participate in far fewer receptive fields than interior pixels, discarding edge information.",
        "Spatial resolution shrinks to $18 \\times 18$ while border pixels are sampled *more* frequently than interior pixels, causing the network to overfit image margins rather than central objects."
      ],
      answerIndex: 1,
      explanation: "With `k=3, s=1, p=0`, each layer reduces height and width by $k - 1 = 2$, so 5 layers reduce $28 \\times 28$ to $(28 - 10) \\times (28 - 10) = 18 \\times 18$. Moreover, a corner pixel is only covered by 1 kernel placement per layer whereas an interior pixel is covered by 9, progressively underweighting border features. Option A is false (receptive field still grows with depth and parameter count does not depend on spatial size); Option C reverses border vs interior sampling frequency.",
      sourceSection: "# Convolutions - extensions"
    },
    {
      id: "04-q14",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Odd Spatial Input & Floor Division Trace",
      difficulty: "medium",
      question: "Trace an input batch `x` of shape `(16, 3, 31, 31)` through the following CNN block (defaults: `dilation=1`, `padding=0` unless specified):\n```python\nblock = nn.Sequential(\n    nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=1),\n    nn.ReLU(),\n    nn.MaxPool2d(kernel_size=2, stride=2),\n    nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)\n)\ny = block(x)\n```\nWhat is the exact shape of `y`?",
      options: [
        "`(16, 32, 8, 8)`",
        "`(16, 32, 6, 6)`",
        "`(16, 32, 7, 7)`"
      ],
      answerIndex: 2,
      explanation: "Step-by-step:\n1. `Conv2d(3, 16, k=5, s=2, p=1)`: $H_1 = \\lfloor (31 + 2(1) - 5)/2 \\rfloor + 1 = \\lfloor 28/2 \\rfloor + 1 = 15 \\implies$ `(16, 16, 15, 15)`.\n2. `MaxPool2d(k=2, s=2, p=0)`: $H_2 = \\lfloor (15 - 2)/2 \\rfloor + 1 = \\lfloor 13/2 \\rfloor + 1 = 6 + 1 = 7 \\implies$ `(16, 16, 7, 7)` (trailing 1 pixel is dropped by floor division).\n3. `Conv2d(16, 32, k=3, s=1, p=1)`: $(7 + 2(1) - 3)/1 + 1 = 7 \\implies$ `(16, 32, 7, 7)`.\nOption A rounds `15 / 2` up to `8`; Option B forgets the `+1` in the `MaxPool2d` formula or assumes `padding=0` on the final conv.",
      sourceSection: "# Convolutions - extensions"
    },
    {
      id: "04-q15",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Chained Dilated & Strided Conv2d Trace",
      difficulty: "hard",
      question: "An input tensor `x` of shape `(8, 3, 32, 32)` is passed through two stacked dilated convolutions:\n```python\nnet = nn.Sequential(\n    nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=2, dilation=2),\n    nn.ReLU(),\n    nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=0, dilation=3)\n)\nout = net(x)\n```\nWhat is the shape of `out`?",
      options: [
        "`(8, 32, 10, 10)`",
        "`(8, 32, 11, 11)`",
        "`(8, 32, 14, 14)`"
      ],
      answerIndex: 0,
      explanation: "Use $k_{\\text{eff}} = d(k - 1) + 1$ and $H_{\\text{out}} = \\lfloor (H_{\\text{in}} + 2p - k_{\\text{eff}})/s \\rfloor + 1$:\n1. First conv (`k=3, s=2, p=2, d=2`): $k_{\\text{eff}} = 2(2) + 1 = 5$. $H_1 = \\lfloor (32 + 4 - 5)/2 \\rfloor + 1 = \\lfloor 31/2 \\rfloor + 1 = 15 + 1 = 16 \\implies$ `(8, 16, 16, 16)`.\n2. Second conv (`k=3, s=1, p=0, d=3`): $k_{\\text{eff}} = 3(2) + 1 = 7$. $H_2 = (16 + 0 - 7)/1 + 1 = 10 \\implies$ `(8, 32, 10, 10)`.\nOption B ignores `dilation=2` in layer 1 ($H_1 = 17 \\implies H_2 = 11$); Option C ignores `dilation=3` in layer 2 ($16 - 3 + 1 = 14$).",
      sourceSection: "# Convolutions - extensions"
    },
    {
      id: "04-q16",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "LeNet5 Feature Extractor on 32x32 Input",
      difficulty: "medium",
      question: "A batch `x` of shape `(64, 1, 32, 32)` (original LeNet-5 input size) is passed through the layers below (defaults: `stride=1, padding=0, dilation=1`):\n```python\nc1 = nn.Conv2d(1, 6, kernel_size=5, stride=1, padding=0)\ns2 = nn.MaxPool2d(kernel_size=2, stride=2)\nc3 = nn.Conv2d(6, 16, kernel_size=5, stride=1, padding=0)\ns4 = nn.MaxPool2d(kernel_size=2, stride=2)\n\nh_flat = s4(F.relu(c3(s2(F.relu(c1(x)))))).flatten(start_dim=1)\n```\nWhat is the shape of `h_flat`?",
      options: [
        "`(64, 576)`",
        "`(64, 400)`",
        "`(64, 256)`"
      ],
      answerIndex: 1,
      explanation: "Step-by-step:\n- `c1` (`k=5, p=0, s=1`): $32 - 5 + 1 = 28 \\implies$ `(64, 6, 28, 28)`.\n- `s2` (`MaxPool2d(2, 2)`): $28 / 2 = 14 \\implies$ `(64, 6, 14, 14)`.\n- `c3` (`k=5, p=0, s=1`): $14 - 5 + 1 = 10 \\implies$ `(64, 16, 10, 10)`.\n- `s4` (`MaxPool2d(2, 2)`): $10 / 2 = 5 \\implies$ `(64, 16, 5, 5)`.\n- `flatten(start_dim=1)`: $16 \\times 5 \\times 5 = 400 \\implies$ `(64, 400)`.\nOption A (`576 = 16 * 6 * 6`) assumes `padding=2` on `c1` (`32 -> 16 -> 12 -> 6`); Option C (`256 = 16 * 4 * 4`) mistakenly starts from `28x28` with `padding=0`.",
      sourceSection: "# LeNet5"
    },
    {
      id: "04-q17",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Non-Square Input Floor Division & Dilation Trace",
      difficulty: "hard",
      question: "Given a rectangular input `x` of shape `(16, 3, 29, 35)`, what is the exact final output tensor shape of `net(x)` below (defaults: `dilation=1` unless specified)?\n```python\nnet = nn.Sequential(\n    nn.Conv2d(3, 12, kernel_size=4, stride=2, padding=1),\n    nn.MaxPool2d(kernel_size=2, stride=2),\n    nn.Conv2d(12, 24, kernel_size=3, stride=1, padding=0, dilation=2)\n)\n```",
      options: [
        "`(16, 24, 5, 6)`",
        "`(16, 24, 3, 5)`",
        "`(16, 24, 3, 4)`"
      ],
      answerIndex: 2,
      explanation: "Trace height and width step by step:\n1. `Conv2d(3, 12, k=4, s=2, p=1)`: $H_1 = \\lfloor (29 + 2(1) - 4)/2 \\rfloor + 1 = \\lfloor 27/2 \\rfloor + 1 = 14$; $W_1 = \\lfloor (35 + 2(1) - 4)/2 \\rfloor + 1 = \\lfloor 33/2 \\rfloor + 1 = 17 \\implies$ `(16, 12, 14, 17)`.\n2. `MaxPool2d(k=2, s=2)`: $H_2 = \\lfloor 14 / 2 \\rfloor = 7$; $W_2 = \\lfloor 17 / 2 \\rfloor = 8 \\implies$ `(16, 12, 7, 8)`.\n3. `Conv2d(12, 24, k=3, s=1, p=0, d=2)`: effective kernel $k_{\\text{eff}} = 2(3 - 1) + 1 = 5$, so $H_3 = 7 - 5 + 1 = 3$ and $W_3 = 8 - 5 + 1 = 4 \\implies$ `(16, 24, 3, 4)`.\nOption A (`(16, 24, 5, 6)`) ignores `dilation=2` in layer 3 ($7 - 3 + 1 = 5, 8 - 3 + 1 = 6$); Option B (`(16, 24, 3, 5)`) rounds `17 / 2` up to `9` in `MaxPool2d` instead of applying floor division.",
      sourceSection: "# Convolutions - extensions"
    },
    {
      id: "04-q18",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Asymmetric Kernels, Strides & Dilation",
      difficulty: "hard",
      question: "An input tensor `x` of shape `(4, 2, 20, 30)` is passed through an asymmetric dilated convolution:\n```python\nconv = nn.Conv2d(\n    in_channels=2, out_channels=8,\n    kernel_size=(3, 5), stride=(1, 2),\n    padding=(1, 0), dilation=(2, 1)\n)\ny = conv(x)\n```\nWhat is the output shape of `y`?",
      options: [
        "`(4, 8, 20, 13)`",
        "`(4, 8, 18, 14)`",
        "`(4, 8, 18, 13)`"
      ],
      answerIndex: 2,
      explanation: "Compute height and width independently:\n- Height (`k=3, s=1, p=1, d=2`): $k_{\\text{eff},h} = 2(3 - 1) + 1 = 5$, so $H_{\\text{out}} = (20 + 2(1) - 5)/1 + 1 = 18$.\n- Width (`k=5, s=2, p=0, d=1`): $k_{\\text{eff},w} = 5$, so $W_{\\text{out}} = \\lfloor (30 + 0 - 5)/2 \\rfloor + 1 = \\lfloor 25/2 \\rfloor + 1 = 12 + 1 = 13$.\nThus `y` has shape `(4, 8, 18, 13)`. Option A forgets `dilation=2` along height; Option B rounds `25 / 2` up instead of applying floor division.",
      sourceSection: "# Convolutions - extensions"
    },
    {
      id: "04-q19",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "Mixed-Layer CNN Parameter Count",
      difficulty: "medium",
      question: "How many total **trainable** parameters does the CNN architecture below contain? (All `Conv2d` and `Linear` layers use default `bias=True`.)\n```python\nself.c1 = nn.Conv2d(1, 6, kernel_size=5, stride=1, padding=2)\nself.bn1 = nn.BatchNorm2d(6)\nself.dr1 = nn.Dropout2d(0.2)\nself.s2 = nn.MaxPool2d(2, 2)\nself.c3 = nn.Conv2d(6, 16, kernel_size=5, stride=1)\nself.bn2 = nn.BatchNorm2d(16)\nself.dr2 = nn.Dropout2d(0.2)\nself.s4 = nn.MaxPool2d(2, 2)\nself.l5 = nn.Linear(16 * 5 * 5, 10)\nself.out = nn.LogSoftmax(dim=1)\n```",
      options: [
        "`6,626`",
        "`6,670`",
        "`6,594`"
      ],
      answerIndex: 0,
      explanation: "Sum trainable parameters across every layer (`Dropout2d`, `MaxPool2d`, and `LogSoftmax` have 0; `BatchNorm2d(C)` has $2C$ trainable affine params $\\gamma, \\beta$):\n- `c1`: $6 \\times (1 \\times 5 \\times 5 + 1) = 156$.\n- `bn1`: $2 \\times 6 = 12$.\n- `c3`: $16 \\times (6 \\times 5 \\times 5 + 1) = 2,416$.\n- `bn2`: $2 \\times 16 = 32$.\n- `l5`: $10 \\times (400 + 1) = 4,010$.\nTotal = $156 + 12 + 2,416 + 32 + 4,010 = 6,626$. Option B (`6,670`) mistakenly counts the $2 \\times (6 + 16) = 44$ non-trainable BatchNorm running buffers as trainable; Option C (`6,594`) omits all $6 + 16 + 10 = 32$ bias terms.",
      sourceSection: "# Excercise 1 to # Excercise 4"
    },
    {
      id: "04-q20",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "Dilation, Bias=False & 1x1 Conv Params",
      difficulty: "hard",
      question: "How many total trainable parameters are in the following `nn.Sequential` block?\n```python\nblock = nn.Sequential(\n    nn.Conv2d(3, 16, kernel_size=3, dilation=3, bias=False),\n    nn.BatchNorm2d(16),\n    nn.ReLU(),\n    nn.Dropout2d(0.25),\n    nn.MaxPool2d(2),\n    nn.Conv2d(16, 32, kernel_size=1, bias=True)\n)\n```",
      options: [
        "`1,024`",
        "`1,008`",
        "`2,928`"
      ],
      answerIndex: 1,
      explanation: "Calculate each layer's trainable parameters:\n- `Conv2d(3, 16, k=3, dilation=3, bias=False)`: dilation adds 0 weights $\\implies 16 \\times 3 \\times 3 \\times 3 = 432$.\n- `BatchNorm2d(16)`: $2 \\times 16 = 32$.\n- `ReLU()`, `Dropout2d(0.25)`, `MaxPool2d(2)`: $0$.\n- `Conv2d(16, 32, k=1, bias=True)`: $32 \\times (16 \\times 1 \\times 1 + 1) = 32 \\times 17 = 544$.\nTotal = $432 + 32 + 544 = 1,008$. Option A (`1,024`) forgets `bias=False` on the first conv ($+16$); Option C (`2,928`) erroneously computes weights using the effective $7 \\times 7$ dilated footprint ($16 \\times 3 \\times 49 = 2,352$).",
      sourceSection: "# Convolutions - extensions"
    },
    {
      id: "04-q21",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "End-to-End Shape-Dependent Parameter Count",
      difficulty: "hard",
      question: "A compact CNN receives `(B, 1, 28, 28)` MNIST batches and passes them through:\n```python\nnet = nn.Sequential(\n    nn.Conv2d(1, 8, kernel_size=3, stride=2, padding=1, bias=False),\n    nn.BatchNorm2d(8),\n    nn.ReLU(),\n    nn.MaxPool2d(kernel_size=2, stride=2),\n    nn.Flatten(start_dim=1),\n    nn.Linear(in_features=..., out_features=10, bias=True)\n)\n```\nAssuming `in_features` is set to the exact flattened size produced by `nn.Flatten(start_dim=1)`, how many total trainable parameters does `net` have?",
      options: [
        "`4,026`",
        "`4,002`",
        "`4,018`"
      ],
      answerIndex: 2,
      explanation: "First trace the spatial shape to find `in_features`:\n- `Conv2d(k=3, s=2, p=1)`: $\\lfloor (28 + 2 - 3)/2 \\rfloor + 1 = \\lfloor 27/2 \\rfloor + 1 = 14 \\implies$ `(B, 8, 14, 14)`.\n- `MaxPool2d(2, 2)`: `(B, 8, 7, 7)` $\\implies$ `Flatten` gives $8 \\times 7 \\times 7 = 392$.\nNow sum trainable parameters:\n- `Conv2d(1, 8, k=3, bias=False)`: $8 \\times 1 \\times 3 \\times 3 = 72$.\n- `BatchNorm2d(8)`: $2 \\times 8 = 16$.\n- `Linear(392, 10, bias=True)`: $10 \\times (392 + 1) = 3,930$.\nTotal = $72 + 16 + 3,930 = 4,018$. Option A (`4,026`) forgets `bias=False` on `Conv2d` ($+8$); Option B (`4,002`) forgets `BatchNorm2d(8)` ($-16$).",
      sourceSection: "# LeNet5"
    },
    {
      id: "04-q22",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "Parameter Efficiency: Conv2d vs Linear",
      difficulty: "medium",
      question: "Two layers both map a `(B, 3, 32, 32)` RGB image to an output with `16 * 32 * 32` activations (both using `bias=True`):\n1. `nn.Conv2d(3, 16, kernel_size=5, stride=1, padding=2, bias=True)`\n2. `nn.Linear(3 * 32 * 32, 16 * 32 * 32, bias=True)` on the flattened image.\nWhat are their exact trainable parameter counts?",
      options: [
        "`Conv2d`: `1,216`; `Linear`: `50,348,032`",
        "`Conv2d`: `1,200`; `Linear`: `50,331,648`",
        "`Conv2d`: `1,216`; `Linear`: `50,334,720`"
      ],
      answerIndex: 0,
      explanation: "Calculate both layers explicitly:\n- `Conv2d(3, 16, k=5, bias=True)`: $16 \\times (3 \\times 5 \\times 5 + 1) = 16 \\times 76 = 1,216$ trainable parameters.\n- `Linear(3072, 16384, bias=True)`: input dim $= 3 \\times 32 \\times 32 = 3,072$, output dim $= 16 \\times 32 \\times 32 = 16,384$, giving $16,384 \\times (3,072 + 1) = 50,331,648 + 16,384 = 50,348,032$ parameters (over 41,400× larger due to lacking local receptive fields and weight sharing).\nOption B omits the bias terms on both layers (`-16` and `-16,384`); Option C mistakenly adds `in_features = 3,072` biases to `Linear` instead of `out_features = 16,384`.",
      sourceSection: "# How would you identify these images?"
    },
    {
      id: "04-q23",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Activation Maximisation Optimiser Bug",
      difficulty: "medium",
      question: "A student writes the following activation maximisation loop to visualise filter `fi` of a pretrained `model`:\n```python\nx = nn.Parameter(torch.randn(1, 1, 28, 28))\noptimizer = torch.optim.Adam(model.parameters(), lr=0.1)\nfor step in range(200):\n    optimizer.zero_grad()\n    f = model.get_feature_map(x)\n    loss = -f[0, fi, 4, 4] + 0.01 * total_variation(x)\n    loss.backward()\n    optimizer.step()\n```\nWhat happens when this loop runs?",
      options: [
        "The synthetic input `x` remains untouched random noise while `optimizer.step()` overwrites and corrupts the pretrained `model` weights to boost `f[0, fi, 4, 4]`.",
        "PyTorch raises a `RuntimeError` during `loss.backward()` because `x` is wrapped in `nn.Parameter` without being registered inside an `nn.Module` subclass.",
        "Both `x` and `model.parameters()` are updated simultaneously by `Adam`, causing the total variation penalty to shrink all convolutional filter weights to zero."
      ],
      answerIndex: 0,
      explanation: "`optimizer` was constructed with `model.parameters()` rather than `[x]`. Consequently, `loss.backward()` computes gradients for both `x` and the model, but `optimizer.step()` only mutates the pretrained model's weights—leaving `x` unchanged as random noise. Fix: pass `[x]` to `Adam` and freeze `model.parameters()`. Option B is false (standalone `nn.Parameter` tensors backpropagate cleanly); Option C is false (`Adam` only steps over the parameters explicitly passed to it).",
      sourceSection: "## Excercise — Feature Maps, Activation Maximisation & Saliency Maps"
    },
    {
      id: "04-q24",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Saliency Map torch.no_grad() Bug",
      difficulty: "hard",
      question: "Examine this saliency map snippet for a single batched image `x` of shape `(1, 1, 28, 28)`:\n```python\nmodel.eval()\nx = x.clone().detach().requires_grad_(True)\nwith torch.no_grad():\n    logp = model(x)\npred = logp.argmax(dim=1).item()\nsaliency = torch.autograd.grad(logp[0, pred], x)[0]\n```\nWhat occurs when this code executes?",
      options: [
        "It succeeds without error, but returns an all-zero saliency map because `model.eval()` freezes BatchNorm and disables gradient propagation through convolutional layers.",
        "It raises a `RuntimeError` on `torch.autograd.grad(...)` because executing `model(x)` inside `torch.no_grad()` prevents PyTorch from recording `logp`'s autograd graph.",
        "It computes gradients for `model.parameters()` instead of `x`, because `x.clone().detach()` permanently severs `x` from the computation graph even after `requires_grad_(True)`."
      ],
      answerIndex: 1,
      explanation: "Although `x` has `requires_grad=True`, wrapping `model(x)` inside `with torch.no_grad():` disables autograd tracking during the forward pass, so `logp` has `requires_grad=False` and no `grad_fn`. Calling `torch.autograd.grad(logp[0, pred], x)` immediately raises a `RuntimeError`. Option A is false (`model.eval()` does not disable autograd); Option C is false (calling `.requires_grad_(True)` after `.clone().detach()` is the standard way to make a leaf tensor differentiable).",
      sourceSection: "## Excercise — Feature Maps, Activation Maximisation & Saliency Maps"
    },
    {
      id: "04-q25",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Softmax + CrossEntropyLoss Double Normalisation Bug",
      difficulty: "hard",
      question: "A student modifies a 10-class MNIST CNN classifier by replacing `nn.LogSoftmax(dim=1)` with `nn.Softmax(dim=1)` at the end of `forward`, and switches the loss from `nn.NLLLoss()` to `nn.CrossEntropyLoss()`. What happens during training?",
      options: [
        "PyTorch raises a `ValueError` on the first batch because `nn.CrossEntropyLoss()` checks that inputs are unbounded logits and rejects tensors summing to `1.0`.",
        "Training is mathematically unchanged because `nn.CrossEntropyLoss()` detects that probabilities already sum to `1.0` and skips its internal `LogSoftmax` step.",
        "Training runs silently, but `CrossEntropyLoss` applies `LogSoftmax` a second time to probabilities in `[0, 1]`, capping confidence and preventing training loss from dropping below ~1.46."
      ],
      answerIndex: 2,
      explanation: "`nn.CrossEntropyLoss()` unconditionally applies `LogSoftmax` + `NLLLoss` to its inputs. Feeding already-normalised probabilities $p \\in [0, 1]$ squashes the best possible 10-class prediction `(1, 0, ..., 0)` through `LogSoftmax`, giving a theoretical loss floor of $-\\log\\left(\\frac{e^1}{e^1 + 9e^0}\\right) \\approx 1.461$ and severely weakening gradients. Option A is false (it fails silently with no error); Option B is false (`CrossEntropyLoss` never skips `LogSoftmax`—unlike `LogSoftmax` itself, which *is* idempotent, `Softmax` before `CrossEntropyLoss` degrades training).",
      sourceSection: "# LeNet5"
    },
    {
      id: "04-q26",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Debugging Unbatched Tensor & Missing Input Grad",
      difficulty: "medium",
      question: "A student retrieves one test sample `img, label = test_dataset[0]` (where `img` is a `float32` tensor of shape `(1, 28, 28)` with `requires_grad=False`) and runs the following saliency snippet on a trained CNN `model` containing `Conv2d` and `BatchNorm2d` layers:\n```python\nmodel.eval()\nlogp = model(img)\npred = logp.argmax(dim=1).item()\nsaliency = torch.autograd.grad(logp[0, pred], img)[0]\n```\nWhich **pair** of bugs causes this snippet to fail?",
      options: [
        "`img` lacks a leading batch dimension (3D instead of 4D), and `model.eval()` disables autograd tracking so `logp` has no `grad_fn` for backpropagation.",
        "`img` lacks a leading batch dimension (3D `(1, 28, 28)` instead of 4D `(1, 1, 28, 28)`), and `img` has `requires_grad=False` so `autograd.grad` cannot differentiate w.r.t. `img`.",
        "`logp.argmax(dim=1)` detaches `logp` from the computation graph, and `test_dataset[0]` returns a `uint8` tensor that `Conv2d` rejects before `autograd.grad` runs."
      ],
      answerIndex: 1,
      explanation: "First, `img` is 3D `(1, 28, 28)` rather than 4D `(1, 1, 28, 28)`, so `BatchNorm2d` in `model` rejects it (and even without BatchNorm, `logp` would lack the batch axis for `argmax(dim=1)` and `logp[0, pred]`). Second, dataset tensors default to `requires_grad=False`, so `torch.autograd.grad(..., x)` raises a `RuntimeError` unless we prepare `x = img.unsqueeze(0).clone().detach().requires_grad_(True)`. Option A is false (`model.eval()` does not disable autograd); Option C is false (`argmax` only computes an integer index without detaching `logp`, and `ToTensor()` returns `float32`).",
      sourceSection: "## Excercise — Feature Maps, Activation Maximisation & Saliency Maps"
    },
    {
      id: "04-q27",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Sobel Edge Filters & Directional Response",
      difficulty: "medium",
      question: "A grayscale image is convolved (`bias=False`) with the $3 \\times 3$ Sobel filter `w = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]`. What response does this filter produce over a uniform constant-intensity region, and what visual feature yields a large-magnitude output?",
      options: [
        "It outputs the local mean intensity over uniform regions and fires most strongly along horizontal edges where pixel brightness changes sharply from top to bottom.",
        "It outputs `0` over any uniform region and fires most strongly along vertical edges where pixel brightness changes sharply from left to right.",
        "It outputs `0` over uniform regions only when inputs are zero-centred, and fires equally strongly along horizontal, vertical, and diagonal edges of any orientation."
      ],
      answerIndex: 1,
      explanation: "The filter weights sum to $-1 - 2 - 1 + 1 + 2 + 1 = 0$, so any constant patch $c$ produces $c \\cdot 0 = 0$ regardless of whether inputs are zero-centred. Because negative weights sit on the left column and positive weights on the right column, the filter computes a horizontal intensity difference—producing strong positive or negative responses along vertical edges (left-to-right brightness transitions). Option A describes a vertical difference filter (`[[-1,-2,-1],[0,0,0],[1,2,1]]`) and misstates the uniform response; Option C falsely claims zero-centring is required and ignores directional selectivity.",
      sourceSection: "# How would you identify these images?"
    },
    {
      id: "04-q28",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Hierarchical Representations & Channel-Spatial Trade-Off",
      difficulty: "medium",
      question: "In a multi-stage CNN classifier, why do feature maps typically decrease in spatial resolution `(H, W)` while increasing in channel depth `C` from early layers to deeper layers?",
      options: [
        "Early layers require fewer channels because `MaxPool2d` duplicates existing feature maps, whereas deeper layers increase channels only to keep total activation memory constant.",
        "Early layers shrink channels to fit inside GPU cache, whereas deeper layers expand channels solely so the final `nn.Linear` layer has more trainable weights than the convolutions.",
        "Early layers need fine spatial resolution to detect simple local edges, whereas deeper layers trade spatial precision for more channels encoding complex, compositional parts."
      ],
      answerIndex: 2,
      explanation: "CNNs build hierarchical representations: early layers detect a small vocabulary of simple local patterns (edges, colour gradients) across fine spatial coordinates, while deeper layers combine them into a much richer vocabulary of abstract object parts and semantic motifs over larger receptive fields—requiring more channels `C` at coarser spatial resolution `(H, W)`. Option A is false (`MaxPool2d` preserves channel count); Option B misstates the architectural motivation.",
      sourceSection: "## Excercise — Feature Maps, Activation Maximisation & Saliency Maps"
    },
    {
      id: "04-q29",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "1x1 Convolutions as Cross-Channel Projections",
      difficulty: "hard",
      question: "What operation does `nn.Conv2d(in_channels=64, out_channels=16, kernel_size=1, stride=1, padding=0)` perform on an input feature map of shape `(B, 64, H, W)`?",
      options: [
        "It applies one shared `64 -> 16` linear projection at every pixel `(h, w)`, mixing channels without combining spatial neighbours.",
        "It averages each channel across all `H * W` spatial locations independently before multiplying every channel by a single learned scalar scaling factor.",
        "It selects the 16 highest-norm channels from the 64 input feature maps and drops the remaining 48 channels without performing any cross-channel linear combination."
      ],
      answerIndex: 0,
      explanation: "With `kernel_size=1`, each of the 16 filters has shape `(64, 1, 1)` and takes a dot product across the 64 channels at a single spatial coordinate `(h, w)`—mathematically equivalent to applying an identical `nn.Linear(64, 16)` layer at every pixel while preserving `(H, W)`. Option B describes global average pooling + scaling; Option C describes hard channel pruning rather than a learned linear projection.",
      sourceSection: "# Convolutions - extensions"
    },
    {
      id: "04-q30",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Signed vs Absolute Saliency Map Gradients",
      difficulty: "hard",
      question: "For a trained digit classifier, you compute the signed input gradient `g = torch.autograd.grad(logp[0, pred], x)[0]` on a single image `x`. What distinguishes a large **positive** entry `g[0, 0, i, j] > 0` from a large **negative** entry `g[0, 0, i, j] < 0`?",
      options: [
        "Positive values indicate pixels where the first-layer `ReLU` was active, whereas negative values indicate dead `ReLU` pixels whose activations were clipped to zero.",
        "Positive values indicate bright foreground pixels (`x > 0`), whereas negative values indicate dark background pixels (`x <= 0`) after dataset normalisation.",
        "Positive values mean brightening pixel `(i, j)` raises `logp[0, pred]`, whereas negative values mean brightening it lowers `logp[0, pred]`."
      ],
      answerIndex: 2,
      explanation: "By definition of a first-order partial derivative $\\frac{\\partial \\log p(\\hat{y} \\mid x)}{\\partial x_{ij}}$, a positive gradient means slightly brightening pixel `(i, j)` locally increases the predicted class log-probability, whereas a negative gradient means brightening that pixel decreases it (darkening it increases the score). Taking `|g|` shows overall sensitivity magnitude regardless of direction. Option A is false (a dead ReLU produces zero gradient, not negative); Option B confuses gradient sign with input intensity sign.",
      sourceSection: "## Excercise — Feature Maps, Activation Maximisation & Saliency Maps"
    },
    {
      id: "04-q31",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Redundancy of Conv2d Bias Before BatchNorm2d",
      difficulty: "medium",
      question: "Why do modern CNN blocks commonly set `bias=False` on an `nn.Conv2d` layer whenever it is immediately followed by `nn.BatchNorm2d`?",
      options: [
        "Because `BatchNorm2d` raises a `RuntimeError` if its input channel mean is non-zero, so any non-zero `Conv2d` bias destabilises the variance denominator.",
        "Because `BatchNorm2d` subtracts each channel's batch mean, cancelling any constant `Conv2d` bias while its own learnable shift $\\beta$ plays the exact same role.",
        "Because `Conv2d` biases are shared across all spatial positions and channels simultaneously, which prevents `BatchNorm2d` from learning independent per-channel scales $\\gamma$."
      ],
      answerIndex: 1,
      explanation: "Adding a per-channel bias $b_c$ to feature map $z_c$ shifts both $z_c$ and its batch mean $\\mu_c$ by $+b_c$, so $(z_c + b_c) - (\\mu_c + b_c) = z_c - \\mu_c$ cancels $b_c$ completely. BatchNorm's learnable shift parameter $\\beta_c$ already provides the per-channel offset after normalisation, making the `Conv2d` bias redundant. Option A is false (`BatchNorm2d` handles arbitrary non-zero means); Option C is false (`Conv2d` biases are per output channel, not shared across channels).",
      sourceSection: "# Excercise 1 to # Excercise 4"
    },
    {
      id: "04-q32",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Confusion Matrix & Per-Class Bottleneck Analysis",
      difficulty: "medium",
      question: "A CNN trained on 10-class FashionMNIST reaches 88% overall test accuracy. Inspecting the confusion matrix shows >96% recall on `Trouser` and `Bag`, but only ~62% recall on `Shirt`, with most misclassified `Shirt` images predicted as `T-shirt/top`, `Pullover`, or `Coat`. What is the most appropriate conclusion?",
      options: [
        "Overall accuracy masks a fine-grained upper-body silhouette bottleneck; improving performance requires richer mid-level features or longer training rather than fixing class imbalance.",
        "The training loop has a label-indexing bug swapping `Shirt` with `T-shirt/top`, because a healthy CNN would distribute its 12% error uniformly across all 10 classes.",
        "The model is severely overfitting `Trouser` and `Bag`, so increasing `Dropout2d` to `p=0.8` will transfer capacity directly from those classes to `Shirt`."
      ],
      answerIndex: 0,
      explanation: "FashionMNIST is balanced across all 10 classes, so low recall on `Shirt` reflects genuine visual similarity among upper-body garments (`Shirt`, `T-shirt/top`, `Pullover`, `Coat`) at coarse $28 \\times 28$ resolution. Confusion matrices reveal where errors concentrate so practitioners can increase depth/capacity or train longer to learn finer collar/sleeve cues. Option B falsely expects uniform error across classes; Option C misdiagnoses easy classes as overfitting and prescribes extreme dropout that causes underfitting.",
      sourceSection: "# Excercise 1 to # Excercise 4"
    },
    {
      id: "04-q33",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Excessive Dropout2d on Narrow Convolutional Layers",
      difficulty: "hard",
      question: "A compact CNN starts with `Conv2d(1, 6, kernel_size=5, padding=2) -> BatchNorm2d(6) -> ReLU -> Dropout2d(p)`. Increasing `p` from `0.1` to `0.7` causes both training accuracy and test accuracy to drop sharply from ~88% to ~68%. Why is `Dropout2d(0.7)` especially damaging in this early layer?",
      options: [
        "Because `Dropout2d(0.7)` remains active during `model.eval()`, permanently discarding 70% of the first-layer channels at test time and breaking the downstream classifier.",
        "Because `Dropout2d(0.7)` zeroes 70% of the `BatchNorm2d` affine parameters $\\gamma$ and $\\beta$ during `optimizer.step()`, preventing the layer from updating its weights.",
        "Because dropping 70% of only 6 channels frequently leaves 0–2 active channels per sample, starving deeper layers of basic edge features and causing severe underfitting."
      ],
      answerIndex: 2,
      explanation: "With only 6 channels in the first layer, `Dropout2d(0.7)` zeroes an average of 4.2 entire feature maps per sample—and with probability $0.7^6 \\approx 11.8\\%$ zeroes *all 6 channels* at once! That severe information bottleneck prevents downstream layers from learning reliable representations, causing high bias (underfitting). Option A is false (`Dropout2d` is off in `eval()`); Option B confuses zeroing activations with zeroing parameters.",
      sourceSection: "# Excercise 1 to # Excercise 4"
    },
    {
      id: "04-q34",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Label-Preserving vs Label-Destroying Augmentations",
      difficulty: "hard",
      question: "A practitioner trains two CNNs—one on handwritten digits (MNIST) and one on clothing items (FashionMNIST)—and proposes adding `RandomHorizontalFlip(p=0.5)` and `RandomVerticalFlip(p=0.5)` to both training pipelines. Which outcome should you expect?",
      options: [
        "Both datasets benefit equally because CNNs are inherently rotation- and reflection-equivariant, so flipping simply doubles the effective dataset size without altering semantics.",
        "Both transforms inject label-destroying distortions on MNIST (flipping asymmetric digits like `2`, `3`, `6`, `9`), while vertical flipping also creates unrealistic upside-down FashionMNIST garments.",
        "MNIST benefits strongly because mirrored digits still match canonical test digits, whereas FashionMNIST degrades because `RandomHorizontalFlip` swaps left and right sleeves."
      ],
      answerIndex: 1,
      explanation: "Data augmentation must preserve class semantics and remain consistent with the test distribution. Horizontally or vertically flipping handwritten digits produces mirrored characters that never appear in MNIST (and turns `6` into `9` under 180° flips), while vertically flipping garments creates upside-down boots/coats absent from the upright FashionMNIST test set (whereas *horizontal* flips are label-preserving for FashionMNIST). Option A falsely claims CNNs are reflection-equivariant and ignores semantic validity; Option C reverses the two datasets.",
      sourceSection: "# Excercise 1 to # Excercise 4"
    },
    {
      id: "04-q35",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Same Padding & Strided MaxPool2d Trace",
      difficulty: "medium",
      question: "Trace an input tensor `x` of shape `(8, 12, 24, 24)` through the sequential block below (defaults: `dilation=1`):\n```python\nblock = nn.Sequential(\n    nn.Conv2d(12, 24, kernel_size=3, stride=1, padding='same'),\n    nn.ReLU(),\n    nn.MaxPool2d(kernel_size=3, stride=2, padding=1),\n    nn.Conv2d(24, 32, kernel_size=3, stride=2, padding=0)\n)\ny = block(x)\n```\nWhat is the exact shape of `y`?",
      options: [
        "`(8, 32, 5, 5)`",
        "`(8, 32, 6, 6)`",
        "`(8, 32, 4, 4)`"
      ],
      answerIndex: 0,
      explanation: "Trace each spatial layer step by step:\n1. `Conv2d(12, 24, k=3, s=1, padding='same')`: preserves spatial size $\\implies$ `(8, 24, 24, 24)`.\n2. `MaxPool2d(k=3, s=2, p=1)`: $H_2 = \\lfloor (24 + 2(1) - 3)/2 \\rfloor + 1 = \\lfloor 23/2 \\rfloor + 1 = 11 + 1 = 12 \\implies$ `(8, 24, 12, 12)`.\n3. `Conv2d(24, 32, k=3, s=2, p=0)`: $H_3 = \\lfloor (12 + 0 - 3)/2 \\rfloor + 1 = \\lfloor 9/2 \\rfloor + 1 = 4 + 1 = 5 \\implies$ `(8, 32, 5, 5)`.\nOption B rounds `9 / 2` up to `5` (`5 + 1 = 6`); Option C forgets the `+1` in the final convolution formula.",
      sourceSection: "# Convolutions - extensions"
    },
    {
      id: "04-q36",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Functional Conv2d & Partial Spatial Flatten Trace",
      difficulty: "hard",
      question: "Given an input batch `x` and weight tensor `w` below, what are the exact shapes of `h` and `out`?\n```python\nx = torch.randn(4, 3, 20, 20)\nw = torch.randn(10, 3, 5, 5)\nh = F.conv2d(x, w, stride=2, padding=1)\nout = h.flatten(start_dim=2)\n```",
      options: [
        "`h`: `(4, 10, 8, 8)`, `out`: `(4, 640)`",
        "`h`: `(4, 10, 9, 9)`, `out`: `(4, 810)`",
        "`h`: `(4, 10, 9, 9)`, `out`: `(4, 10, 81)`"
      ],
      answerIndex: 2,
      explanation: "First, `w` has shape `(out_channels, in_channels, k_h, k_w) = (10, 3, 5, 5)`. With `stride=2, padding=1, dilation=1`:\n$$H_{\\text{out}} = \\left\\lfloor \\frac{20 + 2(1) - 5}{2} \\right\\rfloor + 1 = \\left\\lfloor \\frac{17}{2} \\right\\rfloor + 1 = 8 + 1 = 9$$\nSo `h` has shape `(4, 10, 9, 9)`. Calling `h.flatten(start_dim=2)` preserves axes `0` (batch) and `1` (channels) and flattens only axes `2` and `3` ($9 \\times 9 = 81$), yielding `out` of shape `(4, 10, 81)`. Option A miscomputes $H_{\\text{out}}$ as `8` and assumes `start_dim=1`; Option B assumes `start_dim=1` (`10 * 81 = 810`).",
      sourceSection: "# How would you identify these images?"
    },
    {
      id: "04-q37",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "CNN with AvgPool2d & AdaptiveAvgPool2d Params",
      difficulty: "medium",
      question: "How many total **trainable** parameters does the CNN below contain?\n```python\nnet = nn.Sequential(\n    nn.Conv2d(3, 12, kernel_size=3, padding=1, bias=False),\n    nn.BatchNorm2d(12),\n    nn.ReLU(),\n    nn.AvgPool2d(kernel_size=2, stride=2),\n    nn.Conv2d(12, 24, kernel_size=5, padding=0, bias=True),\n    nn.BatchNorm2d(24),\n    nn.ReLU(),\n    nn.AdaptiveAvgPool2d((1, 1)),\n    nn.Flatten(start_dim=1),\n    nn.Linear(24, 5, bias=True)\n)\n```",
      options: [
        "`7,757`",
        "`7,745`",
        "`7,673`"
      ],
      answerIndex: 1,
      explanation: "Sum trainable parameters across every layer (`ReLU`, `AvgPool2d`, `AdaptiveAvgPool2d`, and `Flatten` have 0):\n- `Conv2d(3, 12, k=3, bias=False)`: $12 \\times 3 \\times 3 \\times 3 = 324$.\n- `BatchNorm2d(12)`: $2 \\times 12 = 24$.\n- `Conv2d(12, 24, k=5, bias=True)`: $24 \\times (12 \\times 5 \\times 5 + 1) = 24 \\times 301 = 7,224$.\n- `BatchNorm2d(24)`: $2 \\times 24 = 48$.\n- `Linear(24, 5, bias=True)`: $5 \\times (24 + 1) = 125$.\nTotal $= 324 + 24 + 7,224 + 48 + 125 = 7,745$. Option A (`7,757`) forgets `bias=False` on the first conv ($+12$); Option C (`7,673`) omits both `BatchNorm2d` layers ($-72$).",
      sourceSection: "# LeNet5"
    },
    {
      id: "04-q38",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Omitted Padding & Flattened Linear Shape Mismatch",
      difficulty: "medium",
      question: "A student implements a LeNet-style CNN for `(64, 1, 28, 28)` MNIST batches, accidentally leaving default `padding=0` on `self.c1`:\n```python\nself.c1 = nn.Conv2d(1, 6, kernel_size=5, stride=1)      # padding=0\nself.s2 = nn.MaxPool2d(kernel_size=2, stride=2)\nself.c3 = nn.Conv2d(6, 16, kernel_size=5, stride=1)     # padding=0\nself.s4 = nn.MaxPool2d(kernel_size=2, stride=2)\nself.fc = nn.Linear(16 * 5 * 5, 10)\n# In forward(x):\nx = self.s4(F.relu(self.c3(self.s2(F.relu(self.c1(x))))))\nx = x.view(-1, 16 * 5 * 5)\nreturn self.fc(x)\n```\nWhat happens on the first forward pass with `x` of shape `(64, 1, 28, 28)`?",
      options: [
        "`self.c1` succeeds, `x.view(-1, 400)` zero-pads the missing border pixels automatically, and `self.fc` outputs `(64, 10)` with slightly degraded accuracy.",
        "`self.s4` raises a `RuntimeError` because the feature map shrinks below `2 x 2` before the second `MaxPool2d(2, 2)` can execute.",
        "`self.s4` outputs `(64, 16, 4, 4)` (`16,384` elements), which is not divisible by `400`, so `x.view(-1, 400)` raises a `RuntimeError`."
      ],
      answerIndex: 2,
      explanation: "Without `padding=2` on `c1`, the spatial dimensions shrink as: `28 -> 24` (`c1`) `-> 12` (`s2`) `-> 8` (`c3`) `-> 4` (`s4`), giving `(64, 16, 4, 4)` with `256` features per image (`64 * 256 = 16,384` total elements). Because `16,384` is not divisible by `400`, `x.view(-1, 400)` immediately raises a `RuntimeError` (fix: either add `padding=2` to `c1` or change `fc` to `Linear(16 * 4 * 4, 10)`). Option A is false (`.view()` never pads); Option B is false (`8 x 8` is easily pooled to `4 x 4`).",
      sourceSection: "# LeNet5"
    },
    {
      id: "04-q39",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Sign Error in Activation Maximisation Objective",
      difficulty: "hard",
      question: "To visualise the pattern that maximally activates filter `fi` of a frozen pretrained CNN's pre-ReLU convolutional layer `model.middle_feature(x)`, a student writes:\n```python\nx = nn.Parameter(torch.randn(1, 1, 28, 28))\noptimizer = torch.optim.Adam([x], lr=1e-2)\nfor step in range(2000):\n    optimizer.zero_grad()\n    f = model.middle_feature(x)\n    loss = f[0, fi, 4, 4] + 0.015 * total_variation(x)\n    loss.backward()\n    optimizer.step()\n```\nWhat happens during optimisation?",
      options: [
        "Because `Adam` performs gradient descent, it *minimises* `f[0, fi, 4, 4]`, driving `x` toward patterns that strongly suppress filter `fi` instead of activating it.",
        "PyTorch raises a `RuntimeError` during `loss.backward()` because `f[0, fi, 4, 4]` can become negative without a leading minus sign.",
        "`Adam` automatically detects that `x` is a synthetic image parameter and switches to gradient ascent, so the visualisation still converges normally."
      ],
      answerIndex: 0,
      explanation: "PyTorch optimisers always perform gradient *descent* (`maximize=False` by default). Omitting the negative sign on `f[0, fi, 4, 4]` causes `Adam` to minimise the target filter response—optimising `x` into an anti-pattern that drives `f[0, fi, 4, 4]` strongly negative (inhibiting the filter) rather than maximally activating it. Fix: negate the feature term (`-f[0, fi, 4, 4]`). Option B is false (autograd handles negative scalar losses freely); Option C is false (`Adam` never auto-switches to ascent).",
      sourceSection: "## Excercise — Feature Maps, Activation Maximisation & Saliency Maps"
    },
    {
      id: "04-q40",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Exact Receptive Field Calculation",
      difficulty: "hard",
      question: "Consider the sequential CNN backbone below (defaults: `dilation=1`, `stride=1` for `Conv2d`):\n```python\nnet = nn.Sequential(\n    nn.Conv2d(3, 16, kernel_size=3, padding=1),\n    nn.MaxPool2d(kernel_size=2, stride=2),\n    nn.Conv2d(16, 32, kernel_size=3, padding=1),\n    nn.Conv2d(32, 64, kernel_size=3, padding=1),\n)\n```\nUsing the recurrence $r_l = r_{l-1} + (k_l - 1) \\cdot j_{l-1}$ with effective stride $j_l = j_{l-1} \\cdot s_l$ (starting from $r_0 = 1, j_0 = 1$), what is the receptive field of a single output pixel after the final `Conv2d` layer?",
      options: [
        "$8 \\times 8$ input pixels",
        "$10 \\times 10$ input pixels",
        "$12 \\times 12$ input pixels"
      ],
      answerIndex: 2,
      explanation: "Track $(r_l, j_l)$ layer by layer from $(r_0, j_0) = (1, 1)$: (1) `Conv2d(k=3, s=1)` gives $r_1 = 1 + (3-1)\\cdot 1 = 3$, $j_1 = 1$; (2) `MaxPool2d(k=2, s=2)` gives $r_2 = 3 + (2-1)\\cdot 1 = 4$, $j_2 = 1 \\cdot 2 = 2$; (3) second `Conv2d(k=3, s=1)` gives $r_3 = 4 + (3-1)\\cdot 2 = 8$, $j_3 = 2$; (4) third `Conv2d(k=3, s=1)` gives $r_4 = 8 + (3-1)\\cdot 2 = 12$, $j_4 = 2$. Thus the receptive field is $12 \\times 12$. Option A stops after the second `Conv2d` ($r_3 = 8$); Option B forgets that `MaxPool2d` increases $r$ from $3$ to $4$ (or forgets to scale by $j = 2$ on one conv).",
      sourceSection: "## 5. CNN receptive field"
    }
  ]
});

window.QUIZ_BANK = window.QUIZ_BANK || [];
window.QUIZ_BANK.push({
  moduleId: "03",
  moduleTitle: "03 - PyTorch Mechanics, Datasets & Workflows",
  sourceFiles: [
    "notes_md/Day02-Intro_to_Pytorch_afternoon_solutions.md",
    "notes_md/Day03-Intro_to_Pytorch_morning_solutions.md"
  ],
  questions: [
    {
      id: "03-q01",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "nn.Module OOP & __call__ vs forward()",
      difficulty: "medium",
      question: "When invoking a custom `nn.Module` subclass in PyTorch, why is `model(x)` strongly preferred over calling `model.forward(x)` directly?",
      options: [
        "`model(x)` routes through `nn.Module.__call__`, which triggers registered forward/backward hooks and module bookkeeping before calling `forward(x)`.",
        "`model.forward(x)` ignores `model.eval()` so Dropout and BatchNorm stay in training mode, whereas `model(x)` enforces the current module mode.",
        "`model.forward(x)` bypasses PyTorch's autograd engine and returns detached outputs, whereas `model(x)` builds the computation graph for backpropagation."
      ],
      answerIndex: 0,
      explanation: "`nn.Module.__call__` executes PyTorch's hook pipeline (pre-forward, forward, and backward hooks) and internal tracing/profiling bookkeeping before delegating to `forward(x)`. Calling `model.forward(x)` directly silently skips all registered hooks. Options B and C are common misconceptions (`forward(x)` still respects `self.training` and still tracks autograd).",
      sourceSection: "## Recap of Classes in Python"
    },
    {
      id: "03-q02",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Dataset vs DataLoader & Lazy Loading",
      difficulty: "medium",
      question: "How does PyTorch divide responsibilities between `Dataset` and `DataLoader`, and why is a custom lazy `Dataset` preferred over `TensorDataset` for large image collections?",
      options: [
        "`Dataset` handles multi-worker prefetching and mini-batch collation, while `DataLoader` applies per-sample transforms; `TensorDataset` is slower because it streams files from disk.",
        "`Dataset` defines `__getitem__`, `__len__`, and lazy transforms, while `DataLoader` handles batching and shuffling; `TensorDataset` requires all data in RAM.",
        "`TensorDataset` only supports 1D tabular vectors and cannot store 4D image tensors, whereas a custom `Dataset` automatically compresses images onto GPU memory."
      ],
      answerIndex: 1,
      explanation: "PyTorch decouples single-item access (`Dataset`) from mini-batch iteration (`DataLoader`: batching, shuffling, multiprocessing). `TensorDataset` wraps pre-loaded tensors that must fit completely in RAM, whereas a lazy `Dataset` reads and transforms each image on demand inside `__getitem__`. Options A and C invert or misstate these roles.",
      sourceSection: "## Data Handling with Torchvision's KMNIST"
    },
    {
      id: "03-q03",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Shuffling & Batch Size in Train vs Val/Test Loaders",
      difficulty: "medium",
      question: "Why is `shuffle=True` standard for `train_loader`, whereas `shuffle=False` and a larger `batch_size` are commonly used for `val_loader` and `test_loader`?",
      options: [
        "Using a larger `batch_size` in `val_loader` improves validation accuracy by reducing BatchNorm variance, while `shuffle=True` in validation leaks class order into training.",
        "PyTorch's `DataLoader` disables `torch.no_grad()` whenever `shuffle=True` is active, so validation requires `shuffle=False` to avoid out-of-memory errors.",
        "Training needs shuffling to avoid class-ordered mini-batch bias, while validation updates no weights—larger batches only speed inference."
      ],
      answerIndex: 2,
      explanation: "Shuffling training samples every epoch ensures mini-batch gradient estimates are unbiased rather than cycling through ordered classes. During validation/testing, no weights or gradients are updated, so sample order does not affect metrics (`shuffle=False` keeps evaluation deterministic) and larger batches exploit GPU parallelism (with extra memory freed by `torch.no_grad()`). Options A and B are false.",
      sourceSection: "## Batch Handling with DataLoader"
    },
    {
      id: "03-q04",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Subset & The 4-Step Training Loop",
      difficulty: "hard",
      question: "How does `torch.utils.data.Subset(dataset, indices)` split a dataset, and how do `loss.backward()` and `optimizer.step()` divide work inside the training loop?",
      options: [
        "`Subset` wraps indices without copying data; `loss.backward()` populates `.grad`, and `optimizer.step()` updates weights from `.grad`.",
        "`Subset` deep-copies the indexed tensors into a new dataset so transforms stay isolated; `loss.backward()` updates weights immediately, while `optimizer.step()` clears `.grad`.",
        "`Subset` slices the underlying `.data` array in-place; `optimizer.step()` runs reverse-mode autograd to compute gradients, while `loss.backward()` scales them by the learning rate."
      ],
      answerIndex: 0,
      explanation: "`Subset` wraps the original `Dataset` and remaps indices without duplicating memory (note: this also means any `transform` on the underlying `dataset` is shared unless separate dataset instances are used). In the 4-step loop, `loss.backward()` computes $\\nabla_\\theta L$ into `.grad`, and `optimizer.step()` applies the update rule using `.grad` without clearing it. Options B and C misstate both `Subset` and the backprop/step division.",
      sourceSection: "## Training workflow: Dataset and Dataloader in Perspective"
    },
    {
      id: "03-q05",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "ImageFolder, WeightedRandomSampler & LR Schedulers",
      difficulty: "medium",
      question: "Which statement accurately describes the roles of `ImageFolder`, `WeightedRandomSampler`, and learning-rate schedulers (annealing) in PyTorch?",
      options: [
        "`ImageFolder` parses class labels from image filenames; `WeightedRandomSampler` reweights `CrossEntropyLoss` per class; LR schedulers raise `lr` each epoch to escape local minima.",
        "`ImageFolder` maps subfolders (`root/class/img.png`) to labels; `WeightedRandomSampler` rebalances class draws; LR schedulers decay `lr` over epochs.",
        "`ImageFolder` pre-loads all images into a `TensorDataset`; `WeightedRandomSampler` deletes excess majority-class samples permanently; LR schedulers freeze early layers after epoch 10."
      ],
      answerIndex: 1,
      explanation: "`torchvision.datasets.ImageFolder` assigns each subdirectory under `root/` a class index. `WeightedRandomSampler` adjusts per-sample draw probabilities in `DataLoader` to counter class imbalance without altering the loss formula or deleting data. LR schedulers anneal (decay) the learning rate over epochs so training takes large exploratory steps early and fine-grained steps near convergence. Options A and C misdescribe all three utilities.",
      sourceSection: "## Deeper into Datasets"
    },
    {
      id: "03-q06",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "On-the-Fly Masking in a Custom Image Dataset",
      difficulty: "hard",
      question: "In a custom PyTorch image-inpainting `Dataset` (for `28 x 28` chest X-ray images), a helper method generates a random binary missing-pixel mask **inside `__getitem__`** each time an image is fetched, instead of pre-computing one fixed mask per image inside `__init__`. What is the main trade-off of this design?",
      options: [
        "Pre-computing masks in `__init__` would prevent `DataLoader(shuffle=True)` from randomising sample order across epochs, whereas `__getitem__` enables shuffling.",
        "PyTorch forbids calling random number generators like `torch.randint` inside `Dataset.__init__`, so dynamic masking in `__getitem__` is strictly required for code to run.",
        "Fresh masks per `__getitem__` act as dynamic augmentation against fixed-hole overfitting, though validation masks vary unless fixed."
      ],
      answerIndex: 2,
      explanation: "Sampling a fresh random mask inside `__getitem__` exposes the network to different missing-pixel patterns on the same X-ray every epoch—acting as dynamic augmentation so the model learns general inpainting rather than memorising static holes. The subtle trade-off is that validation loss will include small mask-sampling noise across epochs unless validation uses fixed/seeded masks. Options A and B are false.",
      sourceSection: "## 2. Create a custom dataset"
    },
    {
      id: "03-q07",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Reconstruction FFN Output Activation & Loss",
      difficulty: "medium",
      question: "When adapting a feed-forward network from 10-class MNIST digit classification (raw logits + `nn.CrossEntropyLoss()`) to `28 x 28` (`784`-pixel) grayscale image reconstruction (clean pixel intensities in $[0, 1]$), why should the output layer and loss be switched to `784` units with a `Sigmoid` activation and `nn.MSELoss()`?",
      options: [
        "Each output predicts a continuous pixel intensity in $[0, 1]$: `Sigmoid` bounds predictions to match the target range, and `MSELoss` penalises continuous squared pixel error.",
        "`nn.MSELoss()` raises a `RuntimeError` if predictions fall outside $[0, 1]$, and `nn.CrossEntropyLoss()` cannot accept tensors with `784` output features.",
        "`Sigmoid` enforces that all `784` reconstructed pixel intensities sum to `1.0`, while `MSELoss` converts continuous errors into top-1 pixel classification accuracy."
      ],
      answerIndex: 0,
      explanation: "Image inpainting is continuous pixel-wise regression rather than discrete classification. `Sigmoid` naturally restricts the 784 continuous outputs to $(0, 1)$ matching the normalised X-ray intensities, and `nn.MSELoss()` measures mean squared pixel discrepancy (whereas `argmax` classification accuracy is meaningless here). Option B is false (`MSELoss` accepts any real floats and `CrossEntropyLoss` supports 784 classes), and Option C confuses `Sigmoid` with `Softmax`.",
      sourceSection: "## 3. Modify our simpleFFN model"
    },
    {
      id: "03-q08",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Saving & Loading state_dict Checkpoints",
      difficulty: "hard",
      question: "When checkpointing a PyTorch `Adam` training run, what is the difference between `model.state_dict()` and `optimiser.state_dict()`, and what happens if you resume `Adam` training after reloading *only* `model.state_dict()`?",
      options: [
        "`model.state_dict()` stores weights/buffers while `optimiser.state_dict()` stores `param_groups` and Adam's moment buffers ($m_t, v_t$); omitting optimiser state resets moments and causes a brief loss spike.",
        "`model.state_dict()` stores only trainable weights while `optimiser.state_dict()` stores BatchNorm running stats; omitting optimiser state raises a `RuntimeError` on the first `optimizer.step()`.",
        "`model.state_dict()` stores the full Python class definition and weights while `optimiser.state_dict()` stores only the learning rate; omitting optimiser state leaves training identical if `lr` matches."
      ],
      answerIndex: 0,
      explanation: "`model.state_dict()` maps parameter and buffer names (weights, biases, BatchNorm running stats) to tensors, whereas `optimiser.state_dict()` stores `param_groups` (lr, weight decay) and per-parameter state such as Adam's running first/second moment estimates ($m_t, v_t$) and step counts. Reloading only `model.state_dict()` resets Adam's moments to zero, causing poorly scaled initial steps and a temporary loss spike upon resuming (and for inference, always call `model.eval()` after `load_state_dict`). Option B misplaces BatchNorm stats and invents a `RuntimeError`; Option C falsely claims `state_dict()` saves the Python class definition and ignores Adam's adaptive moments.",
      sourceSection: "## 7. Save model to disk and load"
    },
    {
      id: "03-q09",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Lazy Transforms on Torchvision Datasets",
      difficulty: "hard",
      question: "You load `train_ds = KMNIST(..., transform=Compose([ToTensor(), Normalize(mean, std)]))` (using the full dataset `mean` and `std`) and wrap it in `train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)`. Inspecting `train_ds.data` shows `uint8` values in `[0, 255]`, whereas `next(iter(train_loader))[0]` is `float32` in `[-0.55, 2.32]` with `mean ≈ -0.036` and `std ≈ 0.974`. Why do they disagree, and why is the batch mean not *exactly* `0.0`?",
      options: [
        "`ToTensor()` converts `.data` on disk rather than in memory, and `mean ≈ -0.036` indicates `Normalize` received the wrong grayscale channel count.",
        "`Compose(...)` runs lazily in `__getitem__` without mutating `.data`; a single 32-image batch naturally deviates slightly from dataset mean `0` and std `1`.",
        "`DataLoader` overrides `train_ds.transform` with its own default standardisation, while `train_ds.data` stays `[0, 255]` because `uint8` tensors are immutable in PyTorch."
      ],
      answerIndex: 1,
      explanation: "Torchvision datasets keep raw arrays untouched in `.data` and apply `transform` lazily inside `__getitem__` when the `DataLoader` fetches items (`ToTensor()` maps `uint8 [0, 255]` to `float32 [0, 1]` `(C, H, W)`, then `Normalize` standardises). Because `mean` and `std` are computed over the full dataset, any single 32-image mini-batch will have sample mean/std close to—but not identically equal to—`0.0` and `1.0`. Options A and C are false.",
      sourceSection: "## Data Handling with Torchvision's KMNIST"
    },
    {
      id: "03-q10",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Blurry FFN Reconstructions on Image Inpainting",
      difficulty: "hard",
      question: "A `28 x 28` X-ray inpainting FFN (`784 -> 150 -> 50 -> 50 -> 150 -> 784`, `Mish` hidden activations, `Sigmoid` output, trained with `nn.MSELoss()`) achieves low MSE (`0.005` train, `0.006–0.007` val) and fills missing pixels, yet reconstructed X-rays look visibly **blurry** with weak fine detail. What explains this?",
      options: [
        "`0.006` validation MSE indicates severe underfitting; shrinking the middle bottleneck from `50` to `10` neurons will force sharper high-frequency anatomical edges.",
        "Using `Sigmoid` on the output layer compresses pixel contrasts toward `0.5`, mathematically preventing the network from outputting sharp dark or bright pixels.",
        "Pixel-wise `MSELoss` is minimised by predicting the conditional average over plausible completions (washing out sharp edges), and a flat FFN discards 2D local spatial structure."
      ],
      answerIndex: 2,
      explanation: "Two fundamental limitations produce blurry reconstructions: (1) under uncertainty about exact missing details, predicting the mean of plausible completions minimises expected squared error (`MSELoss`) at the expense of sharpness; (2) flattening 2D images into 1D vectors discards local spatial neighbourhoods (unlike CNNs/U-Nets). Option A is false (shrinking the bottleneck worsens detail loss), and Option B is false (`Sigmoid` can output arbitrarily close to `0` and `1`).",
      sourceSection: "## 6. Train and validate..."
    },
    {
      id: "03-q11",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Sampling With Replacement in Random Pixel Masks",
      difficulty: "medium",
      question: "To randomly zero out `40%` (`313`) of the `784` pixels in a `28 x 28` grayscale image, a dataset helper draws `313` row indices and `313` column indices using `torch.randint(0, 28, (313,))` and sets those `(row, col)` positions in the mask to `0`. Yet inspecting a masked image shows slightly *fewer* than `313` zeroed pixels. Why?",
      options: [
        "`torch.randint` samples coordinates **with replacement**, so duplicate `(row, col)` pairs collide and zero the same pixel more than once, leaving fewer unique masked pixels.",
        "`torch.randint(0, 28, ...)` excludes both `0` and `27`, leaving the outer border pixels permanently unmasked and reducing the total masked count.",
        "Element-wise multiplication by the binary mask is rounded by `float32` precision inside `DataLoader`, restoring roughly 5% of zeroed pixels back to non-zero intensities."
      ],
      answerIndex: 0,
      explanation: "Independent draws from `torch.randint(0, 28, ...)` sample with replacement; whenever two draws land on the same `(row, col)` coordinate, that pixel is set to `0` twice, reducing the number of distinct zeroed pixels below `313`. Option B is false (`0` is inclusive and `27` is included since `28` is the exclusive upper bound), and Option C is false.",
      sourceSection: "## 2. Create a custom dataset"
    },
    {
      id: "03-q12",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Lifecycle of layer.weight.grad",
      difficulty: "hard",
      question: "You instantiate `layer = nn.Linear(784, 200)` and execute: (1) a forward pass, (2) `loss.backward()`, and (3) `optimizer.step()`. What is `layer.weight.grad` immediately after each of those three steps?",
      options: [
        "Zeros of shape `(200, 784)` after (1); updated gradient tensor of shape `(200, 784)` after (2); automatically cleared to `None` after (3).",
        "`None` after (1); populated `(200, 784)` gradient tensor after (2); still that same populated `(200, 784)` tensor after (3) until `optimizer.zero_grad()` is called.",
        "`None` after (1); populated `(784, 200)` gradient tensor after (2); reset to all zeros of shape `(784, 200)` after (3)."
      ],
      answerIndex: 1,
      explanation: "Before `loss.backward()`, `.grad` is `None` (no gradient buffer is allocated yet). Calling `loss.backward()` allocates and populates `layer.weight.grad` with the exact shape of `layer.weight`, i.e., `(200, 784)`. Calling `optimizer.step()` updates `layer.weight` in-place using `.grad` but leaves `.grad` intact until `optimizer.zero_grad()` clears it. Options A and C misstate the shape or wrongly claim `step()` clears `.grad`.",
      sourceSection: "### Training and Validation Loops"
    },
    {
      id: "03-q13",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "model.eval() vs torch.no_grad() vs .detach()",
      difficulty: "medium",
      question: "In a validation loop for a model containing `Dropout` and `BatchNorm`, what specifically goes wrong in **Case A** (using `model.eval()` *without* `with torch.no_grad():`) versus **Case B** (using `with torch.no_grad():` *without* `model.eval()`)?",
      options: [
        "Case A silently corrupts validation accuracy via active `Dropout`, whereas Case B computes exact validation metrics while wasting GPU memory on autograd graphs.",
        "Both Case A and Case B produce identical validation metrics and memory usage because `model.eval()` and `torch.no_grad()` are aliases for disabling gradients.",
        "Case A gives right metrics but wastes memory building unused autograd graphs, whereas Case B saves memory but keeps `Dropout` active and mutates `BatchNorm`."
      ],
      answerIndex: 2,
      explanation: "`model.eval()` toggles stateful layers (`Dropout` off, `BatchNorm` uses frozen running stats) without disabling autograd, so Case A produces numerically correct metrics but wastes GPU memory/compute storing intermediate activations (risking OOM). `torch.no_grad()` disables autograd graph construction without toggling `self.training`, so Case B saves memory but leaves `Dropout` active and updates `BatchNorm` running stats with validation batches. Option A swaps Cases A and B; Option B falsely treats `eval()` and `no_grad()` as aliases.",
      sourceSection: "### Training and Validation Loops"
    },
    {
      id: "03-q14",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "flatten(start_dim=1) vs flatten() & permute()",
      difficulty: "medium",
      question: "Given `x = torch.randn(32, 1, 28, 28)` and `img = torch.randn(3, 64, 64)`, what are the exact shapes of `a`, `b`, and `c`?\n```python\na = x.flatten(start_dim=1)\nb = x.flatten()\nc = img.permute(1, 2, 0)\n```",
      options: [
        "`a`: `(32, 784)`, `b`: `(32, 784)`, `c`: `(64, 3, 64)`",
        "`a`: `(32, 1, 784)`, `b`: `(25088,)`, `c`: `(64, 64, 3)`",
        "`a`: `(32, 784)`, `b`: `(25088,)`, `c`: `(64, 64, 3)`"
      ],
      answerIndex: 2,
      explanation: "- `x.flatten(start_dim=1)` preserves `dim=0` (`32`) and merges `1 * 28 * 28 = 784` $\\to$ `(32, 784)`.\n- `x.flatten()` defaults to `start_dim=0`, collapsing all dimensions into `32 * 1 * 28 * 28 = 25,088` $\\to$ `(25088,)`.\n- `img.permute(1, 2, 0)` reorders `(C, H, W) = (3, 64, 64)` to `(H, W, C) = (64, 64, 3)` for `matplotlib.imshow`.\nOption A forgets that `flatten()` collapses the batch dimension; Option B confuses `start_dim=1` with `start_dim=2`.",
      sourceSection: "## Basic functionalities: Tensor Handling like Numpy Arrays"
    },
    {
      id: "03-q15",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "make_grid Output Channels & Dimensions",
      difficulty: "hard",
      question: "A KMNIST grayscale mini-batch `imgs` has shape `(32, 1, 28, 28)`. You call:\n```python\ngrid = torchvision.utils.make_grid(imgs, nrow=8, padding=3)\n```\nWhat is the exact shape of `grid`?",
      options: [
        "`(3, 127, 251)`",
        "`(1, 127, 251)`",
        "`(3, 121, 245)`"
      ],
      answerIndex: 0,
      explanation: "`torchvision.utils.make_grid` always expands 1-channel grayscale batches to 3-channel `(3, H_grid, W_grid)` RGB tensors. With `32` images and `nrow=8` (8 columns), there are $32 / 8 = 4$ rows. `padding=3` is placed both between tiles and around the outer border: $H_{\\text{grid}} = 4 \\times 28 + (4 + 1) \\times 3 = 112 + 15 = 127$, and $W_{\\text{grid}} = 8 \\times 28 + (8 + 1) \\times 3 = 224 + 27 = 251$. Option B forgets the 1-to-3 channel expansion; Option C forgets the outer border padding ($4 \\times 28 + 3 \\times 3 = 121$, $8 \\times 28 + 7 \\times 3 = 245$).",
      sourceSection: "## Batch Handling with DataLoader"
    },
    {
      id: "03-q16",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Adding Channel & Batch Dimensions With unsqueeze()",
      difficulty: "medium",
      question: "A dataset of raw `28 x 28` grayscale images loads as `raw_data` with shape `(78468, 28, 28)`. Trace:\n```python\ndata = raw_data.unsqueeze(1)    # Add channel dimension\nsample = data[0]                # Single image\nbatched = sample.unsqueeze(0)   # Single-image inference\n```\nWhat are the exact shapes of `data`, `sample`, and `batched`?",
      options: [
        "`(1, 78468, 28, 28)`, `(78468, 28, 28)`, `(1, 78468, 28, 28)`",
        "`(78468, 1, 28, 28)`, `(1, 28, 28)`, `(1, 1, 28, 28)`",
        "`(78468, 28, 28, 1)`, `(28, 28, 1)`, `(1, 28, 28, 1)`"
      ],
      answerIndex: 1,
      explanation: "`raw_data.unsqueeze(1)` inserts a size-1 channel dimension at axis `1`, yielding `(78468, 1, 28, 28)`. Indexing `data[0]` removes axis `0`, giving `(1, 28, 28)`. Calling `sample.unsqueeze(0)` prepends a size-1 batch dimension at axis `0`, giving `(1, 1, 28, 28)`. Option A confuses `unsqueeze(1)` with `unsqueeze(0)`; Option C places the channel at `dim=-1`.",
      sourceSection: "## 1. Download and inspect the data"
    },
    {
      id: "03-q17",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "nn.Linear Weight & Gradient Tensor Shapes",
      difficulty: "hard",
      question: "Consider `fc = nn.Linear(784, 200, bias=True)` after a forward pass and `loss.backward()`. What are the exact shapes of `fc.weight`, `fc.bias`, and `fc.weight.grad`?",
      options: [
        "`fc.weight`: `(784, 200)`, `fc.bias`: `(200,)`, `fc.weight.grad`: `(784, 200)`",
        "`fc.weight`: `(200, 784)`, `fc.bias`: `(200,)`, `fc.weight.grad`: `(784, 200)`",
        "`fc.weight`: `(200, 784)`, `fc.bias`: `(200,)`, `fc.weight.grad`: `(200, 784)`"
      ],
      answerIndex: 2,
      explanation: "Because `nn.Linear` computes $x W^T + b$, PyTorch stores `fc.weight` with shape `(out_features, in_features) = (200, 784)` and `fc.bias` with shape `(out_features,) = (200,)`. Every parameter's `.grad` always matches the exact shape of the parameter itself, so `fc.weight.grad` is also `(200, 784)`. Option A reverses `(out_features, in_features)`; Option B mismatches `weight` and `weight.grad`.",
      sourceSection: "## Training workflow: Dataset and Dataloader in Perspective"
    },
    {
      id: "03-q18",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Image Reconstruction FFN Shape Trace",
      difficulty: "medium",
      question: "A single masked `28 x 28` grayscale image `img` has shape `(1, 28, 28)`. It is wrapped as `X = img.unsqueeze(0)` and passed into:\n```python\ndef forward(self, X):\n    x  = X.view(-1, 28 * 28)\n    h1 = F.mish(self.fc1(x))         # Linear(784, 150)\n    h2 = F.mish(self.fc2(h1))        # Linear(150, 50)\n    h3 = F.mish(self.fc3(h2))        # Linear(50, 50)\n    h4 = F.mish(self.fc4(h3))        # Linear(50, 150)\n    y  = torch.sigmoid(self.fc5(h4)) # Linear(150, 784)\n    return y.view(X.shape)\n```\nWhat are the shapes of `X`, `h2`, and the return tensor—and what happens if you pass `img` directly without `.unsqueeze(0)`?",
      options: [
        "`(1, 1, 28, 28)`, `(1, 50)`, `(1, 1, 28, 28)`; passing `img` directly still runs via `view(-1, 784)` and returns `(1, 28, 28)`.",
        "`(1, 1, 28, 28)`, `(1, 50)`, `(1, 784)`; passing `img` directly raises a `RuntimeError` because `X.view(-1, 784)` requires a 4D tensor.",
        "`(1, 28, 28, 1)`, `(1, 150)`, `(1, 28, 28, 1)`; passing `img` directly raises a `RuntimeError` at `y.view(X.shape)` due to missing channels."
      ],
      answerIndex: 0,
      explanation: "`img.unsqueeze(0)` prepends a batch axis to give `X` of shape `(1, 1, 28, 28)`. Then `x` is `(1, 784)`, `h1` is `(1, 150)`, `h2` is `(1, 50)`, `y` is `(1, 784)`, and `y.view(X.shape)` restores `(1, 1, 28, 28)`. If `img` `(1, 28, 28)` is passed directly, `view(-1, 784)` still reshapes `1 * 28 * 28` to `(1, 784)` and `y.view(img.shape)` returns `(1, 28, 28)` without error (unlike layers such as `BatchNorm1d` in `train()` mode). Option B ignores `y.view(X.shape)` and falsely claims `view` requires 4D input; Option C places `unsqueeze(0)` at the end and misidentifies `h2`.",
      sourceSection: "## 3. Modify our simpleFFN model"
    },
    {
      id: "03-q19",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "Image Reconstruction FFN Parameter Count",
      difficulty: "medium",
      question: "How many trainable parameters does a `28 x 28` image reconstruction FFN with architecture `784 -> 150 -> 50 -> 50 -> 150 -> 784` (`bias=False` on all `nn.Linear` layers, `Mish` hidden activations, `Sigmoid` output) contain?",
      options: [
        "`252,700`",
        "`253,884`",
        "`250,200`"
      ],
      answerIndex: 0,
      explanation: "With `bias=False` and parameter-free activations:\n- `784 -> 150`: $784 \\times 150 = 117,600$\n- `150 -> 50`: $150 \\times 50 = 7,500$\n- `50 -> 50`: $50 \\times 50 = 2,500$\n- `50 -> 150`: $50 \\times 150 = 7,500$\n- `150 -> 784`: $150 \\times 784 = 117,600$\nTotal = $117,600 + 7,500 + 2,500 + 7,500 + 117,600 = 252,700$. Option B (`253,884`) adds $150 + 50 + 50 + 150 + 784 = 1,184$ biases despite `bias=False`; Option C (`250,200`) drops the middle `50 -> 50` (`2,500`) layer.",
      sourceSection: "## 3. Modify our simpleFFN model"
    },
    {
      id: "03-q20",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "Reconstruction FFN With bias=True",
      difficulty: "hard",
      question: "A `28 x 28` image reconstruction FFN has architecture `784 -> 200 -> 100 -> 100 -> 200 -> 784` with `Mish` hidden activations and a `Sigmoid` output. If **every** `nn.Linear` layer uses PyTorch's default `bias=True`, what is the exact total number of trainable parameters?",
      options: [
        "`363,600`",
        "`364,984`",
        "`364,200`"
      ],
      answerIndex: 1,
      explanation: "Weights sum to: $784(200) + 200(100) + 100(100) + 100(200) + 200(784) = 156,800 + 20,000 + 10,000 + 20,000 + 156,800 = 363,600$. Biases across all 5 linear layers sum to: $200 + 100 + 100 + 200 + 784 = 1,384$. Total = $363,600 + 1,384 = 364,984$. Option A (`363,600`) omits all biases; Option C (`364,200`) forgets the `784` biases on the final output layer.",
      sourceSection: "## 3. Modify our simpleFFN model"
    },
    {
      id: "03-q21",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "Counting Trainable vs Frozen Parameters",
      difficulty: "medium",
      question: "Given the KMNIST classifier below (`nn.Linear` default: `bias=True`), the first layer is frozen before counting trainable parameters:\n```python\nmodel = nn.Sequential(nn.Linear(784, 100), nn.ReLU(), nn.Linear(100, 10))\nfor p in model[0].parameters():\n    p.requires_grad = False\ncount = sum(p.numel() for p in model.parameters() if p.requires_grad)\n```\nWhat integer value does `count` hold?",
      options: [
        "`79,510`",
        "`1,000`",
        "`1,010`"
      ],
      answerIndex: 2,
      explanation: "Because `model[0]` (`Linear(784, 100)`, `78,500` params) has `requires_grad = False` on both its weight and bias, the generator expression skips it and counts only `model[2]` (`Linear(100, 10)`, `bias=True`): $100 \\times 10 + 10 = 1,010$. Option A (`79,510`) counts all parameters ignoring `if p.requires_grad`; Option B (`1,000`) forgets the `10` bias parameters on `model[2]`.",
      sourceSection: "## Training workflow: Dataset and Dataloader in Perspective"
    },
    {
      id: "03-q22",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "Symmetric Reconstruction FFN Parameters & Memory",
      difficulty: "hard",
      question: "Consider a symmetric image reconstruction FFN `784 -> 64 -> 64 -> 784` with `Mish` and `Sigmoid` activations. What are its exact trainable parameter counts with `bias=False` vs `bias=True` on all `nn.Linear` layers, and approximately how much memory do the `bias=True` parameters occupy in `float32` (`4` bytes each)?",
      options: [
        "`104,448` (`bias=False`), `104,576` (`bias=True`), `≈ 0.42 MB` in `float32`",
        "`104,448` (`bias=False`), `105,360` (`bias=True`), `≈ 0.42 MB` in `float32`",
        "`104,448` (`bias=False`), `105,360` (`bias=True`), `≈ 0.84 MB` in `float32`"
      ],
      answerIndex: 1,
      explanation: "With `bias=False`: $784(64) + 64(64) + 64(784) = 50,176 + 4,096 + 50,176 = 104,448$. With `bias=True`, adding biases across all 3 linear layers ($64 + 64 + 784 = 912$) gives $104,448 + 912 = 105,360$. At `4` bytes per `float32` parameter, memory is $105,360 \\times 4 = 421,440$ bytes $\\approx 0.42\\text{ MB}$ (`0.40 MiB`). Option A (`104,576`) omits the `784` biases on the final output layer ($+128$ instead of $+912$); Option C (`0.84 MB`) multiplies by `8` bytes (`float64`) instead of `4` bytes (`float32`).",
      sourceSection: "## 3. Modify our simpleFFN model"
    },
    {
      id: "03-q23",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Missing super().__init__() in nn.Module",
      difficulty: "medium",
      question: "A student writes a custom PyTorch model:\n```python\nclass Net(nn.Module):\n    def __init__(self):\n        self.fc = nn.Linear(784, 10)\n    def forward(self, x):\n        return self.fc(x)\n```\nWhat happens when `model = Net()` runs?",
      options: [
        "PyTorch immediately raises `AttributeError: cannot assign module before Module.__init__() call` because `super().__init__()` was omitted before `self.fc = ...`.",
        "`model = Net()` succeeds silently, but `model.parameters()` returns an empty iterator so the optimiser updates zero weights during training.",
        "`model = Net()` succeeds on CPU, and only raises an `AttributeError` later when `model.to('cuda')` tries to move unregistered submodules."
      ],
      answerIndex: 0,
      explanation: "`nn.Module.__setattr__` intercepts attribute assignments of `nn.Module` instances (`self.fc = nn.Linear(...)`) and registers them into internal dictionaries (`_modules`) initialised by `Module.__init__()`. Without `super().__init__()`, `_modules` does not exist and PyTorch immediately raises `AttributeError: cannot assign module before Module.__init__() call`. Options B and C falsely assume instantiation succeeds.",
      sourceSection: "## Recap of Classes in Python"
    },
    {
      id: "03-q24",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "View Memory Aliasing & Batch-Collapsing Flatten",
      difficulty: "hard",
      question: "Examine these two operations on `x = torch.zeros(32, 1, 28, 28)`:\n```python\n# Snippet 1\ny = x.view(-1, 784)\ny[0, 0] = 5.0\n\n# Snippet 2\nz = x.flatten()\n```\nWhat two subtle consequences occur?",
      options: [
        "In Snippet 1, `y` is a contiguous copy so `x` stays all zeros; in Snippet 2, `x.flatten()` preserves `dim=0` by default and returns shape `(32, 784)`.",
        "In Snippet 1, `view()` shares storage with `x` so `y[0, 0] = 5.0` mutates `x` in-place; in Snippet 2, `x.flatten()` defaults to `start_dim=0`, collapsing `z` to `(25088,)`.",
        "In Snippet 1, assigning to a `.view()` tensor raises a `RuntimeError` because views are read-only; in Snippet 2, `x.flatten()` drops only size-1 axes, giving `(32, 28, 28)`."
      ],
      answerIndex: 1,
      explanation: "`tensor.view(...)` returns a reshaped view sharing the **same** underlying storage, so mutating `y[0, 0]` silently mutates `x[0, 0, 0, 0]` (use `.clone()` for an independent copy). Meanwhile, `x.flatten()` defaults to `start_dim=0`, flattening all axes into a 1D tensor of shape `(25088,)` instead of preserving the batch dimension via `x.flatten(start_dim=1)`. Options A and C misstate both behaviours.",
      sourceSection: "## Basic functionalities: Tensor Handling like Numpy Arrays"
    },
    {
      id: "03-q25",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Checkpointing & Architecture Mismatch Bugs",
      difficulty: "hard",
      question: "After training an FFN `model = FFN(num_hidden=(150, 50, 50, 150))` (where `num_hidden` sets the hidden-layer widths) with an Adam `optimiser`, a student saves and reloads checkpoints:\n```python\ntorch.save(model.state_dict(), 'model.pth')\ntorch.save(model.state_dict(), 'optimiser.pth')\n\nmodel_new = FFN(num_hidden=(200, 100, 100, 200))\nmodel_new.load_state_dict(torch.load('model.pth'))\n```\nWhat two bugs are present in this snippet?",
      options: [
        "`torch.save` overwrites `'model.pth'` when saving twice in the same directory, and `load_state_dict` silently truncates `model_new` layers from `200` down to `150`.",
        "`torch.load('model.pth')` returns raw NumPy arrays that require `torch.tensor(...)`, and `load_state_dict` automatically switches `model_new` to `.eval()` mode.",
        "Line 2 saves `model.state_dict()` instead of `optimiser.state_dict()`, and `load_state_dict` raises a `RuntimeError` shape mismatch on `model_new`."
      ],
      answerIndex: 2,
      explanation: "Two bugs appear here: (1) saving `model.state_dict()` to `'optimiser.pth'` instead of `optimiser.state_dict()` loses Adam's state and `param_groups`; (2) `load_state_dict` requires exact tensor shape agreement, so loading `(150, 50, 50, 150)` weights into a `(200, 100, 100, 200)` instance raises a `RuntimeError` size mismatch (and note `load_state_dict` also leaves `model_new` in `.train()` mode). Options A and B are false.",
      sourceSection: "## 7. Save model to disk and load"
    },
    {
      id: "03-q26",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Debugging a Custom PyTorch Dataset",
      difficulty: "medium",
      question: "Inspect the custom `Dataset` below, where `raw_imgs` has shape `(1000, 28, 28)`:\n```python\nclass BrokenImageDataset(Dataset):\n    def __init__(self, raw_imgs):\n        self.data = raw_imgs\n    def __getitem__(self, idx):\n        img = self.data[idx]\n        return img * 0.5, img\n```\nWhat two errors occur when wrapping this dataset in `DataLoader(ds, batch_size=32, shuffle=True)` and passing a batch into `nn.Conv2d(1, 16, kernel_size=3)`?",
      options: [
        "`DataLoader` succeeds by inferring `len(self.data)` automatically, and `Conv2d` succeeds by broadcasting `(32, 28, 28)` into `(32, 1, 28, 28)`.",
        "Missing `__len__` causes `DataLoader` to return an empty iterator, and `img * 0.5` converts `self.data` to `float64`, causing a dtype error in `Conv2d`.",
        "Missing `__len__` raises `TypeError` in `RandomSampler`, and even after fixing it, `(32, 28, 28)` fails in `Conv2d(1, 16, 3)` because `C=32 != 1` without `unsqueeze(1)`."
      ],
      answerIndex: 2,
      explanation: "First, `DataLoader(..., shuffle=True)` creates a `RandomSampler(ds)` that calls `len(ds)`, immediately raising `TypeError: object of type 'BrokenImageDataset' has no len()` until `def __len__(self): return len(self.data)` is added. Second, without `self.data = raw_imgs.unsqueeze(1)`, each item is `(28, 28)` so a batch of 32 is 3D `(32, 28, 28)`; `nn.Conv2d(1, 16, 3)` interprets a 3D input as an unbatched `(C, H, W)` image with `C=32 != 1`, raising a `RuntimeError`. Options A and B both misstate how `DataLoader` and `Conv2d` handle missing `__len__` and missing channel dimensions.",
      sourceSection: "## 2. Create a custom dataset"
    },
    {
      id: "03-q27",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Shared Transforms Pitfall With torch.utils.data.Subset",
      difficulty: "medium",
      question: "A developer instantiates `full_ds = KMNIST(..., transform=train_aug)` with random noise/rotation augmentations, then creates `train_sub = Subset(full_ds, train_idx)` and `val_sub = Subset(full_ds, val_idx)`. Why does `val_sub` unexpectedly receive random augmentations, and how should this be fixed?",
      options: [
        "`Subset` copies `train_aug` only when `shuffle=True` is passed to `DataLoader`; setting `shuffle=False` on `val_loader` automatically disables random transforms.",
        "`Subset` calls `__getitem__` on the shared `full_ds`; create two separate dataset instances (train vs clean transforms) before wrapping.",
        "`Subset` strips all `torchvision.transforms` from `val_sub` by default unless `val_sub.transform = None` is explicitly assigned after splitting."
      ],
      answerIndex: 1,
      explanation: "Because `Subset(dataset, indices)` holds a direct reference to `dataset` without copying it, mutating `val_sub.dataset.transform = None` would also wipe `train_sub`'s transforms, while leaving it untouched applies `train_aug` to validation samples. The clean fix is to create two separate dataset instances (sharing the same files on disk) with different `transform` pipelines and wrap each in `Subset` with its respective indices. Options A and C are false.",
      sourceSection: "## Training workflow: Dataset and Dataloader in Perspective"
    },
    {
      id: "03-q28",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Kaiming Uniform Default Weight Initialisation",
      difficulty: "hard",
      question: "Why does PyTorch initialise `nn.Linear` weights by default using **Kaiming Uniform** (whose bound scales inversely with $\\sqrt{\\text{fan\\_in}}$) rather than drawing all weights from a fixed $\\mathcal{N}(0, 1)$ distribution?",
      options: [
        "Scaling weights by $1/\\sqrt{\\text{fan\\_in}}$ keeps activation and gradient variances stable instead of exploding with width.",
        "Fixed $\\mathcal{N}(0, 1)$ weights cannot be differentiated by PyTorch's autograd engine because Gaussian samples have unbounded support.",
        "Kaiming Uniform guarantees that every initial `ReLU` pre-activation is strictly positive, preventing any neuron from outputting `0` on epoch 1."
      ],
      answerIndex: 0,
      explanation: "If each of `fan_in` weights has variance $1$ (as in $\\mathcal{N}(0, 1)$), the weighted sum $\\sum_{i=1}^{\\text{fan\\_in}} w_i x_i$ has variance proportional to `fan_in`, causing activations and gradients to explode or saturate in wide/deep networks. Kaiming initialisation scales weight variance inversely with `fan_in` to preserve signal variance across layers. Option B is false, and Option C is false (Kaiming Uniform is symmetric around `0`).",
      sourceSection: "## Further considerations"
    },
    {
      id: "03-q29",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "transforms.ToTensor() vs torch.from_numpy()",
      difficulty: "medium",
      question: "How does `torchvision.transforms.ToTensor()` differ from `torch.from_numpy(arr)` when converting an `8`-bit NumPy RGB image `arr` of shape `(28, 28, 3)` and dtype `uint8` (`[0, 255]`)?",
      options: [
        "Both convert `(28, 28, 3)` `uint8` into `(3, 28, 28)` `float32` in `[0.0, 1.0]`, differing only in whether the resulting tensor lives on GPU or CPU.",
        "`torch.from_numpy(arr)` rescales pixels to `[0.0, 1.0]` and transposes to `(3, 28, 28)`, whereas `ToTensor()` preserves `uint8` values and `(H, W, C)` layout.",
        "`ToTensor()` converts to `float32` in `[0.0, 1.0]` and permutes to `(3, 28, 28)`, whereas `torch.from_numpy(arr)` keeps `uint8` `[0, 255]` and `(28, 28, 3)`."
      ],
      answerIndex: 2,
      explanation: "`transforms.ToTensor()` specifically handles image conversion: it permutes `(H, W, C) -> (C, H, W)` and converts `uint8 [0, 255]` to `float32 [0.0, 1.0]`. By contrast, `torch.from_numpy(arr)` creates a tensor sharing memory with `arr` while preserving its exact shape `(28, 28, 3)` and dtype `uint8` (which is why manual `/ 255.0` scaling and `.unsqueeze(1)` are required when loading raw `.npz` arrays). Options A and B invert or conflate these behaviours.",
      sourceSection: "## Data Handling with Torchvision's KMNIST"
    },
    {
      id: "03-q30",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "nn.ModuleList vs Plain Python list Inside nn.Module",
      difficulty: "hard",
      question: "Inside a custom `nn.Module.__init__`, a student stores three linear layers in a plain Python list (`self.layers = [nn.Linear(64, 64) for _ in range(3)]`) instead of `nn.ModuleList(...)`. What goes wrong during training on a GPU?",
      options: [
        "Python raises a `TypeError` inside `__init__` because `nn.Module` forbids storing `nn.Linear` instances inside standard Python lists.",
        "Plain lists are not registered by `nn.Module`, so `model.parameters()` skips them and `model.to('cuda')` leaves them on CPU.",
        "The layers register properly in `model.parameters()`, but calling `model.eval()` cannot reach them so their weights stay frozen."
      ],
      answerIndex: 1,
      explanation: "`nn.Module.__setattr__` only registers direct `nn.Module` attributes (or containers like `nn.ModuleList` / `nn.Sequential`) into `_modules`. Layers hidden inside a plain Python `list` are invisible to `model.parameters()`, `model.state_dict()`, `model.to(device)`, and `model.eval()`—so the optimiser never updates them and `model.to('cuda')` triggers a CPU/GPU mismatch. Options A and C are false.",
      sourceSection: "## Recap of Classes in Python"
    },
    {
      id: "03-q31",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Reconstruction Losses: MSE vs L1 & Structural Metrics",
      difficulty: "medium",
      question: "When training an image reconstruction network on continuous `[0, 1]` grayscale scans, why is classification accuracy unsuitable, and how does `nn.L1Loss()` (MAE) behave differently from `nn.MSELoss()` ($L_2$)?",
      options: [
        "Continuous pixel regression has no discrete classes for accuracy; `L1Loss` penalises errors linearly (less sensitive to outliers, often sharper) than `MSELoss`.",
        "Classification accuracy requires `float64` targets; `L1Loss` squares large pixel errors more aggressively than `MSELoss`, producing smoother blurry edges.",
        "Accuracy works only for `Sigmoid` outputs; `L1Loss` measures structural patch correlation directly like `SSIM`, whereas `MSELoss` ignores spatial alignment."
      ],
      answerIndex: 0,
      explanation: "Image reconstruction predicts continuous pixel intensities rather than discrete class indices, so classification accuracy (`argmax`) does not apply. `MSELoss` penalises squared error $(y - \\hat{y})^2$ (heavily weighting outliers and encouraging conditional-mean blur), whereas `L1Loss` penalises $|y - \\hat{y}|$ linearly (median-seeking, less outlier-sensitive, and often sharper—complemented by structural metrics like `SSIM`). Options B and C mischaracterise `L1Loss`, `MSELoss`, and accuracy.",
      sourceSection: "## 5. Modify training and validation functions"
    },
    {
      id: "03-q32",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "DataLoader Multiprocessing & transforms.Lambda Pickling",
      difficulty: "hard",
      question: "A lazy image `Dataset` uses `transform = Compose([Lambda(lambda x: x / 255.0)])`. It runs cleanly with `DataLoader(..., num_workers=0)`, but increasing `num_workers=4` to speed up data loading immediately raises `AttributeError` / `PicklingError: Can't pickle <function <lambda>>`. Why?",
      options: [
        "`DataLoader` disables all `torchvision.transforms` when `num_workers > 0` because worker subprocesses cannot import `torchvision`.",
        "`Lambda` transforms only accept `uint8` inputs when `num_workers=0`, and dividing by `255.0` inside a worker process creates a CUDA context conflict.",
        "With `num_workers > 0`, worker spawning pickles the `Dataset`, and Python `lambda` functions cannot be pickled; use a top-level `def`."
      ],
      answerIndex: 2,
      explanation: "With `num_workers=0`, data loading runs in the main process with no serialisation. With `num_workers > 0`, Python's multiprocessing (especially `spawn`) must pickle the `Dataset` and its `transform` pipeline to send to worker processes—anonymous `lambda` functions cannot be pickled, whereas a named top-level function `def scale_255(x): return x / 255.0` pickles cleanly. Options A and B are false.",
      sourceSection: "## 4. Prepare parameters and hyperparameters for training"
    },
    {
      id: "03-q33",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Default .train() Mode After load_state_dict()",
      difficulty: "medium",
      question: "After saving a trained classifier (containing `nn.Dropout(p=0.5)` and `nn.BatchNorm1d`) via `torch.save(model.state_dict(), 'best.pth')`, a teammate instantiates a fresh `model = Net()`, calls `model.load_state_dict(torch.load('best.pth'))`, and runs test inference inside `with torch.no_grad():`. Test accuracy fluctuates across runs and is 6% lower than expected. Why?",
      options: [
        "`torch.save(model.state_dict(), ...)` omits `BatchNorm1d` running statistics by default, forcing `model` to re-estimate them from test batches.",
        "Fresh `nn.Module` instances start in `.train()` mode and `load_state_dict()` keeps it; omitting `model.eval()` leaves `Dropout` active.",
        "`torch.load('best.pth')` reloads weights in `float16` precision unless `model.float()` is called before entering `torch.no_grad()`."
      ],
      answerIndex: 1,
      explanation: "Every newly created `nn.Module` defaults to `training=True`, and `load_state_dict()` only copies tensor values without altering `self.training`. Forgetting `model.eval()` leaves `Dropout` randomly zeroing units on every test pass (causing fluctuating, degraded accuracy) and keeps `BatchNorm1d` using batch stats. Option A is false (`state_dict()` includes BatchNorm running buffers), and Option C is false.",
      sourceSection: "## 7. Save model to disk and load"
    },
    {
      id: "03-q34",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Stale Optimiser Reference After Model Re-Instantiation",
      difficulty: "hard",
      question: "A script runs:\n```python\nmodel = Net().to(device)\noptim = torch.optim.Adam(model.parameters(), lr=1e-3)\nmodel = Net().to(device)  # Re-initialise with a new seed\n```\nIt then trains for 20 epochs without error, yet both training loss and validation accuracy remain completely frozen at epoch-0 values. What is the root cause?",
      options: [
        "`optim` still holds references to the first `model`'s parameter tensors, so `optim.step()` never updates the newly instantiated `model`'s weights.",
        "Re-instantiating `model` on the same GPU device automatically sets `requires_grad=False` on the new parameters to prevent memory aliasing.",
        "`torch.optim.Adam` zeroes out its learning rate whenever `model.parameters()` is replaced without calling `optim.zero_grad()` first."
      ],
      answerIndex: 0,
      explanation: "When `Adam(model.parameters(), ...)` is constructed, it stores references to the exact `nn.Parameter` tensor objects of that `model` instance. Rebinding the variable `model = Net().to(device)` creates brand-new parameter tensors; `loss.backward()` populates `.grad` on the new model, while `optim.step()` silently steps the old orphaned tensors (whose `.grad` is `None`). Options B and C are false.",
      sourceSection: "## Training workflow: Dataset and Dataloader in Perspective"
    },
    {
      id: "03-q35",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "view() vs reshape() After permute() (Non-Contiguous Memory)",
      difficulty: "medium",
      question: "Given `x = torch.randn(4, 3, 28, 28)` (a batch of 4 RGB images), trace:\n```python\ny = x.permute(0, 2, 3, 1)\na = y.reshape(4, -1)\nb = y.view(4, -1)\n```\nWhat happens on each line?",
      options: [
        "`y` is `(4, 28, 28, 3)`, `a` is `(4, 2352)`, and `b` is `(4, 2352)` because `view()` and `reshape()` behave identically after `permute()`.",
        "`y` is `(4, 28, 28, 3)`, `a` is `(4, 2352)`, and `y.view(4, -1)` raises a `RuntimeError` because `y` is non-contiguous in memory.",
        "`y` is `(4, 28, 3, 28)`, `y.reshape(4, -1)` raises a `RuntimeError`, and `b` succeeds with shape `(4, 2352)`."
      ],
      answerIndex: 1,
      explanation: "`x.permute(0, 2, 3, 1)` reorders axes to `(4, 28, 28, 3)` by changing tensor strides without copying memory, making `y` **non-contiguous**. Calling `y.view(4, -1)` requires contiguous memory for merging axes and raises `RuntimeError: view size is not compatible with input tensor's size and stride`. By contrast, `y.reshape(4, -1)` (or `y.contiguous().view(4, -1)`) copies when necessary and succeeds with `(4, 28 * 28 * 3) = (4, 2352)`. Options A and C misstate `view`/`reshape` contiguity rules.",
      sourceSection: "## Basic functionalities: Tensor Handling like Numpy Arrays"
    },
    {
      id: "03-q36",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Multi-Channel Mask Construction & repeat() Shapes",
      difficulty: "hard",
      question: "In a custom RGB image-masking `Dataset`, a single image `img` has shape `(3, 32, 32)`. Trace the mask generator:\n```python\nmask = torch.ones(32 * 32)\nmask[torch.randint(0, 32 * 32, (400,))] = 0\nmask_1ch = mask.view(1, 32, 32)\nmask_rgb = mask_1ch.repeat(3, 1, 1)\nmasked_img = img * mask_rgb\n```\nWhat are the shapes of `mask_1ch`, `mask_rgb`, and `masked_img`—and would `img * mask_1ch` produce the same tensor?",
      options: [
        "`(1, 32, 32)`, `(3, 32, 32)`, `(3, 32, 32)`; `img * mask_1ch` raises a `RuntimeError` because PyTorch does not broadcast channel dims.",
        "`(1, 32, 32)`, `(3, 96, 96)`, `(3, 32, 32)`; `mask_1ch.repeat(3, 1, 1)` triples spatial height and width alongside channels.",
        "`(1, 32, 32)`, `(3, 32, 32)`, `(3, 32, 32)`; `img * mask_1ch` produces the exact same `(3, 32, 32)` result via broadcasting without copying."
      ],
      answerIndex: 2,
      explanation: "`mask.view(1, 32, 32)` gives `(1, 32, 32)`. Calling `.repeat(3, 1, 1)` tiles `dim=0` by `3` and keeps `dim=1, 2` unchanged (`1x`), giving `mask_rgb` of shape `(3, 32, 32)`, so `img * mask_rgb` is `(3, 32, 32)` with identical spatial holes across all 3 RGB channels. Multiplying `img * mask_1ch` directly broadcasts `(3, 32, 32)` with `(1, 32, 32)` to produce the exact same values without allocating the repeated 3-channel copy. Options A and B misstate broadcasting and `repeat()` arguments.",
      sourceSection: "## 2. Create a custom dataset"
    },
    {
      id: "03-q37",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "FFN Parameter Count & Adam State Buffer Scalars",
      difficulty: "medium",
      question: "Consider the network below trained with `torch.optim.Adam` (`nn.Mish()` has `0` parameters; Adam stores two state tensors `exp_avg` and `exp_avg_sq` matching every trainable parameter):\n```python\nnn.Sequential(\n    nn.Linear(256, 128, bias=True),\n    nn.Mish(),\n    nn.Linear(128, 64, bias=False),\n    nn.Mish(),\n    nn.Linear(64, 32, bias=True)\n)\n```\nWhat is the exact number of trainable parameters, and how many total scalars do Adam's `exp_avg` + `exp_avg_sq` buffers store?",
      options: [
        "`43,168` trainable parameters; `86,336` scalars across Adam's `exp_avg` and `exp_avg_sq` buffers",
        "`43,232` trainable parameters; `86,464` scalars across Adam's `exp_avg` and `exp_avg_sq` buffers",
        "`43,168` trainable parameters; `43,168` scalars across Adam's `exp_avg` and `exp_avg_sq` buffers"
      ],
      answerIndex: 0,
      explanation: "Trainable parameters per layer:\n- `Linear(256, 128, bias=True)`: $256 \\times 128 + 128 = 32,768 + 128 = 32,896$\n- `Linear(128, 64, bias=False)`: $128 \\times 64 = 8,192$\n- `Linear(64, 32, bias=True)`: $64 \\times 32 + 32 = 2,048 + 32 = 2,080$\nTotal trainable parameters = $32,896 + 8,192 + 2,080 = 43,168$. Since Adam keeps both a first-moment (`exp_avg`) and a second-moment (`exp_avg_sq`) buffer of the same shape as every parameter, those buffers store $2 \\times 43,168 = 86,336$ scalars. Option B mistakenly adds `64` biases to the `bias=False` middle layer; Option C counts only one moment buffer instead of two.",
      sourceSection: "## 7. Save model to disk and load"
    },
    {
      id: "03-q38",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Loading a CUDA Checkpoint on a CPU-Only Machine",
      difficulty: "medium",
      question: "A model trained on a CUDA GPU is saved via `torch.save(model.state_dict(), 'weights.pth')`. Later, on a **CPU-only** laptop (no CUDA available), a student runs:\n```python\nstate = torch.load('weights.pth')\nmodel.load_state_dict(state)\n```\nWhat happens on the first line, and how is it fixed?",
      options: [
        "`torch.load` silently moves all tensors to CPU by default, so both lines succeed without any additional arguments.",
        "`torch.load` raises a `RuntimeError` trying to deserialize CUDA tensors without a GPU; pass `map_location=torch.device('cpu')`.",
        "`torch.load` succeeds, but `model.load_state_dict(state)` raises a `KeyError` because CUDA checkpoints prefix keys with `'cuda.'`."
      ],
      answerIndex: 1,
      explanation: "PyTorch serialises each tensor's original device storage (`cuda:0`) inside `.pth` files. Calling `torch.load('weights.pth')` on a CPU-only machine attempts to restore those tensors onto CUDA and immediately raises `RuntimeError: Attempting to deserialize object on a CUDA device but torch.cuda.is_available() is False`. Passing `map_location=torch.device('cpu')` (or `map_location='cpu'`) remaps all storages cleanly to CPU. Options A and C are false.",
      sourceSection: "## 7. Save model to disk and load"
    },
    {
      id: "03-q39",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "In-Place Mutation of Cached Dataset Tensor in __getitem__",
      difficulty: "hard",
      question: "Inspect the custom image-inpainting `Dataset` below, where `self.data` is a `float32` tensor of shape `(10000, 1, 28, 28)` in RAM:\n```python\nclass InpaintDataset(Dataset):\n    def __init__(self, imgs):\n        self.data = imgs\n    def __len__(self):\n        return len(self.data)\n    def __getitem__(self, idx):\n        sample = self.data[idx]\n        mask = (torch.rand_like(sample) > 0.4).float()\n        sample *= mask\n        return sample, self.data[idx]\n```\nWhat catastrophic bug occurs over multiple epochs?",
      options: [
        "`torch.rand_like(sample)` fails inside `__getitem__` because `DataLoader` forbids random tensor generation on `float32` slices.",
        "Returning `sample` and `self.data[idx]` creates a shape mismatch in `MSELoss` because `sample *= mask` drops the channel dimension.",
        "`self.data[idx]` is a view, so `sample *= mask` corrupts `self.data` in-place, making input equal target and erasing images."
      ],
      answerIndex: 2,
      explanation: "Indexing `self.data[idx]` returns a **view** sharing underlying storage with `self.data`. Executing `sample *= mask` in-place permanently zeroes 40% of the pixels inside `self.data[idx]` itself! As a result, (1) the returned target `self.data[idx]` is identical to the masked input (giving trivial zero loss for an identity map), and (2) across epochs, repeated masking permanently wipes the entire dataset to all zeros. Fix by using out-of-place `masked_sample = sample * mask`. Options A and B are false.",
      sourceSection: "## 2. Create a custom dataset"
    }
  ]
});

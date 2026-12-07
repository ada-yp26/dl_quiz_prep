window.QUIZ_BANK = window.QUIZ_BANK || [];
window.QUIZ_BANK.push({
  moduleId: "01",
  moduleTitle: "01 - Intro to DL, FFNs & Capacity",
  sourceFiles: [
    "notes_md/Day01-Intro_DL_FFNs_and_Colab_morning_solutions.md",
    "notes_md/Day01-Intro_DL_FFNs_and_Colab_afternoon_solutions.md"
  ],
  questions: [
    {
      id: "01-q01",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Hierarchical Representations & Depth",
      difficulty: "medium",
      question: "Why do deep feed-forward networks stack multiple hidden layers to model complex multivariate data distributions rather than relying on a single wide hidden layer?",
      options: [
        "Depth enables hierarchical composition—early layers extract low-level primitives that deeper layers combine into complex multivariate features far more efficiently than a single layer.",
        "A single hidden layer can only represent piecewise-linear functions with at most two segments, whereas stacking layers unlocks smooth curvature across higher-dimensional spaces.",
        "Stacking multiple linear layers shares weights across spatial coordinates, reducing the total parameter count compared with an equivalent single-layer fully connected network."
      ],
      answerIndex: 0,
      explanation: "Although a single arbitrarily wide hidden layer is a universal approximator for univariate functions, approximating complex multivariate distributions efficiently requires depth so the network can learn hierarchical representations (e.g., edges $\\to$ parts $\\to$ digits/faces). Option B is false (a single wide ReLU layer can represent arbitrarily many piecewise-linear regions, just inefficiently in high dimensions), and Option C is false (FFNs do not share weights across spatial coordinates—CNNs do).",
      sourceSection: "## 3. Deep Learning?"
    },
    {
      id: "01-q02",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Artificial Neuron Mechanics & Bias Geometry",
      difficulty: "medium",
      question: "In an artificial neuron computing $a = \\phi(w^T x + b)$, what is the specific geometric and functional role of the trainable bias parameter $b$?",
      options: [
        "It rescales the Euclidean norm of the weight vector $w$ so that the pre-activation $w^T x$ stays bounded inside the non-saturating region of $\\phi$.",
        "It shifts the neuron's linear hyperplane away from the origin, allowing activation thresholds to vary independently of feature scaling.",
        "It introduces a non-linear interaction term between pairs of input features so the neuron can separate concentric regions without hidden layers."
      ],
      answerIndex: 1,
      explanation: "Without a bias term ($b = 0$), the hyperplane $w^T x = 0$ is forced to pass through the origin, restricting where the activation threshold can sit. Adding $b$ translates the hyperplane freely across input space, giving each neuron independent threshold flexibility. Option A is false (bias shifts rather than rescales $w$ and does not prevent saturation), and Option C is false (bias is purely additive/affine and creates no multiplicative feature interactions).",
      sourceSection: "## 3. Deep Learning?"
    },
    {
      id: "01-q03",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Local Optimisation & PyTorch Autograd",
      difficulty: "hard",
      question: "Why does deep learning rely on local gradient-based optimisation with automatic differentiation instead of global search (such as dense grid or Monte Carlo sampling) over the loss hypersurface?",
      options: [
        "Dense grid search cannot be parallelised on modern GPU accelerators, whereas backpropagation evaluates all parameter gradients simultaneously in a single forward pass.",
        "Neural network loss hypersurfaces are non-differentiable at random initialisations, so Monte Carlo sampling fails to evaluate the objective accurately at high dimensions.",
        "The loss hypersurface lives in a space of thousands to billions of parameter dimensions where global sampling is infeasible, while autograd computes local $\\nabla_\\theta L$ efficiently."
      ],
      answerIndex: 2,
      explanation: "Because the loss hypersurface has one dimension per trainable parameter, dense or Monte Carlo global search suffers catastrophically from the curse of dimensionality. Local optimisation (gradient descent) combined with automatic differentiation (backpropagation) computes exact local gradients $\\nabla_\\theta L$ in time proportional to a forward pass for arbitrary architectures. Option A is false (evaluating candidate points in parallel on a GPU is trivial, and backprop requires both a forward and backward pass), and Option B is false (the objective can be evaluated at any point; the bottleneck is dimensional volume, not differentiability).",
      sourceSection: "## 4. Why PyTorch?"
    },
    {
      id: "01-q04",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Data Standardisation & Stratified Splits",
      difficulty: "medium",
      question: "When preprocessing 8-bit grayscale MNIST images (`[0, 255]`, dataset mean `0.1307`, std `0.3081`), inputs are standardised via `(X / 255.0 - 0.1307) / 0.3081` and split with `StratifiedShuffleSplit(test_size=0.1)`. What do these two steps accomplish?",
      options: [
        "Standardisation centres features near zero mean and unit variance to speed convergence, while stratification preserves class proportions across splits.",
        "Standardisation bounds pixel intensities strictly inside $[0, 1]$ to match Sigmoid outputs, while stratification oversamples harder digits so every class has equal batch frequency.",
        "Standardisation removes correlations between adjacent pixels like PCA whitening, while stratification ensures no digit written by the same author appears in both splits."
      ],
      answerIndex: 0,
      explanation: "Standardising to zero mean and unit standard deviation improves conditioning of the optimisation landscape and accelerates convergence, while `StratifiedShuffleSplit` guarantees the 54,000 train and 6,000 validation images maintain the exact class proportions of MNIST without touching the 10,000 test images. Option B is false (standardised values span negative and positive numbers outside $[0, 1]$, and stratification does not oversample), and Option C is false (per-dataset scalar standardisation does not decorrelate pixels or group by writer).",
      sourceSection: "## 5. A simple feed-forward network (FFN) with PyTorch"
    },
    {
      id: "01-q05",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Logistic Regression Equivalence",
      difficulty: "medium",
      question: "On a 2D two-class Spiral classification task with raw coordinates $(x_1, x_2)$ as inputs, why can a neural network with **zero hidden layers** and a **Sigmoid** output activation never separate the two intertwined spirals, regardless of learning rate or number of epochs?",
      options: [
        "Because Sigmoid outputs lie strictly inside $(0, 1)$, preventing the weight updates from ever reversing sign once the decision boundary passes through the origin.",
        "Because without hidden layers the model is equivalent to logistic regression, and applying monotonic Sigmoid to $w_1 x_1 + w_2 x_2 + b$ still yields only a linear boundary.",
        "Because zero hidden layers leaves only bias terms to be updated by backpropagation, so the network cannot rotate its decision boundary to match the spiral arms."
      ],
      answerIndex: 1,
      explanation: "With no hidden layers, the network computes $\\sigma(w_1 x_1 + w_2 x_2 + b)$. Because $\\sigma$ is strictly monotonic, the classification contour $\\sigma(z) = 0.5$ corresponds to $w_1 x_1 + w_2 x_2 + b = 0$, which is strictly a straight line in $(x_1, x_2)$ space—mathematically identical to logistic regression. Option A is false (weight gradients can be positive or negative), and Option C is false (input-to-output weights $w_1, w_2$ are still trained).",
      sourceSection: "## 1. Tensorflow exercises"
    },
    {
      id: "01-q06",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Sigmoid Saturation vs ReLU",
      difficulty: "hard",
      question: "Why does switching hidden-layer activations from `Sigmoid` to `ReLU` dramatically accelerate convergence in a 3-hidden-layer feed-forward network trained on a 2D non-linear classification task (such as intertwined spirals)?",
      options: [
        "`ReLU` maintains a strictly positive derivative for every real input, preventing any neuron from ever receiving a zero gradient during backpropagation.",
        "`Sigmoid` maps inputs into $(0, 1)$ which causes forward activations to explode exponentially across layers, whereas `ReLU` normalises layer outputs to unit variance.",
        "`Sigmoid` derivatives vanish at extreme inputs and shrink gradients across layers, whereas `ReLU` has constant slope $1$ for $x > 0$ and avoids positive saturation."
      ],
      answerIndex: 2,
      explanation: "The Sigmoid derivative $\\sigma'(z) = \\sigma(z)(1 - \\sigma(z))$ peaks at $0.25$ and approaches $0$ for large $|z|$. Multiplying these small derivatives across multiple hidden layers via the chain rule stalls early-layer updates. `ReLU` ($\\max(0, x)$) does not saturate for positive inputs (derivative $= 1$), preserving strong gradient flow. Option A is false (`ReLU` has derivative $0$ for $x < 0$, which can cause dead neurons), and Option B is false (`Sigmoid` bounds outputs rather than exploding them, and `ReLU` does not normalise variance).",
      sourceSection: "## 1. Tensorflow exercises"
    },
    {
      id: "01-q07",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Feature Engineering vs Overfitting",
      difficulty: "hard",
      question: "Feeding 7 engineered features ($x_1, x_2, x_1^2, x_2^2, x_1 x_2, \\sin x_1, \\sin x_2$) instead of raw $(x_1, x_2)$ into a 3-hidden-layer `ReLU` FFN (8 units per hidden layer, trained on 350 noisy 2D spiral points) cuts convergence from ~3400 epochs to <200 epochs, yet test loss rises to ~$4\\times$ training loss. Why?",
      options: [
        "Pre-computed non-linear basis features make the spiral easier to separate early, but the higher input dimension adds parameters and lets the model fit training noise.",
        "Periodic features like $\\sin x_1$ force ReLU units into their negative region half the time, causing early convergence to a high-bias underfitted local minimum.",
        "Adding quadratic and trigonometric inputs violates the independence assumption of mini-batch SGD, preventing the optimiser from lowering training loss after epoch 200."
      ],
      answerIndex: 0,
      explanation: "Supplying non-linear basis functions gives the first layer immediate access to curved/periodic geometry, dramatically speeding up fitting (<200 epochs). However, expanding inputs from 2 to 7 increases parameter count (`177` $\\to$ `217`) and effective flexibility, making the model overfit the 350 training points (test loss ~$4\\times$ train loss). Option B is false (the model overfits rather than underfits), and Option C is false (training loss drops very low; it is the test–train gap that widens).",
      sourceSection: "## 1. Tensorflow exercises"
    },
    {
      id: "01-q08",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Capacity vs Generalisation in Shallow vs Deep FFNs",
      difficulty: "hard",
      question: "When training a 10-class MNIST FFN (`784` flattened pixel inputs, `bias=False`, `Sigmoid` activations, 30 epochs), simplifying the architecture from two hidden layers (`784 -> 200 -> 50 -> 10`, `167,300` parameters) to a single hidden layer (`784 -> 128 -> 10`, `101,632` parameters) improves validation accuracy (`0.935` $\\to$ `0.944`) and test accuracy (`0.9374` $\\to$ `0.9449`). Which explanation best accounts for this result?",
      options: [
        "Two hidden layers exceed MNIST's intrinsic rank of 128, so the `200 -> 50` bottleneck permanently discards discriminative pixel features before the output layer.",
        "Removing one saturating `Sigmoid` layer eases vanishing gradients while dropping excess parameters (`167,300` $\\to$ `101,632`) improves generalisation.",
        "A single hidden layer is strictly superior to two hidden layers on MNIST regardless of activation choice, even when `ReLU` and regularisation are added."
      ],
      answerIndex: 1,
      explanation: "Two mechanisms explain why `(128,)` beat `(200, 50)` under `Sigmoid`: (1) removing a saturating `Sigmoid` layer shortens the chain-rule path so stronger gradients reach the first layer within 30 epochs, and (2) reducing parameters from `167,300` to `101,632` lowers excess capacity and improves the bias–variance trade-off. Option A is false (a `50`-unit bottleneck can still represent MNIST well—`200 -> 50` with `Mish` later exceeds 98% accuracy), and Option C is false (with `ReLU` and proper regularisation, a 2-hidden-layer FFN has stronger hierarchical expressivity and typically outperforms a single hidden layer).",
      sourceSection: "## 2. simpleFFN exercise"
    },
    {
      id: "01-q09",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Output Activation Before CrossEntropyLoss",
      difficulty: "hard",
      question: "A 10-class MNIST classifier (`batch_size=64`, `SGD(lr=1e-2, momentum=0.9)`) is defined as:\n```python\nmodel = nn.Sequential(\n    nn.Linear(784, 200, bias=False), nn.Sigmoid(),\n    nn.Linear(200, 50,  bias=False), nn.Sigmoid(),\n    nn.Linear(50,  10,  bias=False), nn.Sigmoid()\n)\n```\nIt reaches ~94% MNIST accuracy, yet its `nn.CrossEntropyLoss()` stalls at `1.526` (train) and `1.528` (val) instead of approaching `0.1`. What explains this high loss floor?",
      options: [
        "Using `bias=False` on the final `Linear(50, 10)` layer constrains the logits to sum to zero, placing a theoretical lower bound near $\\ln(5) \\approx 1.61$ on Cross-Entropy loss.",
        "Applying `nn.Sigmoid()` before `nn.CrossEntropyLoss()` bounds logits to $(0, 1)$, capping post-Softmax confidence near $0.232$ and flooring loss near $1.46$.",
        "Training with `SGD(lr=1e-2, momentum=0.9)` and `batch_size=64` causes the optimiser to overshoot narrow minima, keeping validation loss elevated while argmax labels remain correct."
      ],
      answerIndex: 1,
      explanation: "`nn.CrossEntropyLoss()` internally applies `LogSoftmax` to raw unbounded logits. Passing `Sigmoid` outputs in $(0, 1)$ severely restricts the maximum possible logit gap to $1 - 0 = 1$. Even for an ideal prediction (`1` on the true class, `0` on the other 9), Softmax assigns probability $e^1 / (e^1 + 9e^0) \\approx 0.232$, yielding a minimum possible Cross-Entropy loss of $-\\ln(0.232) \\approx 1.46$. Option A is false (`bias=False` does not force logits to sum to zero or bound logit magnitude), and Option C is false (momentum does not create a hard `~1.5` floor when accuracy is stable at 94%).",
      sourceSection: "## 5. A simple feed-forward network (FFN) with PyTorch"
    },
    {
      id: "01-q10",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Confusion Matrix Diagnosis",
      difficulty: "medium",
      question: "On the 10-class MNIST test set (split from the training data using `StratifiedShuffleSplit`), a fully connected FFN trained on flattened `28 x 28` pixel vectors reaches `93.74%` overall accuracy, while the confusion matrix shows digit `1` has `98.6%` recall, digit `5` has `88.9%` recall (often predicted as `3`), and digit `9` has `89.7%` recall (often predicted as `4`). What does this diagnose?",
      options: [
        "Severe class imbalance in MNIST caused digits `5` and `9` to appear far less frequently during training than digits `0` and `1`, biasing gradient updates against them.",
        "Using `StratifiedShuffleSplit` placed a disproportionately noisy subset of digits `5` and `9` into the validation split, reducing the effective training data for those two classes.",
        "Aggregate accuracy masks class-specific errors: visually similar curved strokes (`5`/`3`, `9`/`4`) overlap heavily in flattened pixel space where an FFN lacks spatial invariance."
      ],
      answerIndex: 2,
      explanation: "Overall accuracy averages across all 10 classes and hides systematic confusion between visually similar digits (`5` vs `3`, `9` vs `4`), whereas simple strokes (`0`, `1`) are easily separated even in flattened pixel space. Option A is false (MNIST classes are roughly balanced), and Option B is false (`StratifiedShuffleSplit` preserves class proportions equally across all 10 digits).",
      sourceSection: "## 5. A simple feed-forward network (FFN) with PyTorch"
    },
    {
      id: "01-q11",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Batch Size & Gradient Variance",
      difficulty: "medium",
      question: "When training a 3-hidden-layer `ReLU` FFN on a 2D Spiral classification dataset, reducing `batch_size` from `30` (final test loss `0.004`) to `1` causes the training loss curve to spike sharply upward even after reaching a low value. Why?",
      options: [
        "With `batch_size=1`, each update follows a single sample's high-variance gradient that can point away from the dataset minimum, whereas `batch_size=30` averages out per-sample noise.",
        "With `batch_size=1`, PyTorch scales the loss by `1 / N` instead of `1 / B`, making each step $30\\times$ too small to remain inside a narrow valley.",
        "With `batch_size=30`, mini-batch averaging makes the non-convex Spiral loss surface strictly convex, eliminating all upward oscillations during gradient descent."
      ],
      answerIndex: 0,
      explanation: "Pure SGD (`batch_size=1`) estimates the gradient from one point at a time, introducing high variance; an outlier or boundary point can push parameters sharply uphill even after approaching a minimum. Averaging gradients over `batch_size=30` reduces variance, yielding smoother descent and lower test loss (`0.004` vs `0.036` at `bs=10`). Option B is false (losses are averaged over the batch of size `1`, not `N`), and Option C is false (averaging gradients smooths steps but never makes a deep network's loss surface convex).",
      sourceSection: "## 1. Tensorflow exercises"
    },
    {
      id: "01-q12",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Random Initialisation & Label Noise",
      difficulty: "hard",
      question: "Two training runs of an identical 3-hidden-layer `ReLU` FFN on a 2D Spiral dataset with the same hyperparameters (but different random seeds) converge to different final test losses. Separately, increasing the synthetic input noise level from `0` to `50` widens the train–test loss gap. What explains both observations?",
      options: [
        "Random initialisation only alters convergence speed toward the same unique minimum, while high data noise increases model bias by preventing the network from fitting the training set.",
        "Random initialisation starts gradient descent at different basins of a non-convex loss surface, while high data noise causes a high-capacity model to fit random training fluctuations (variance).",
        "Mini-batch shuffling changes the global minimum of the loss function between runs, while high data noise reduces effective parameter count by killing ReLU neurons."
      ],
      answerIndex: 1,
      explanation: "Neural network loss surfaces are non-convex with many local minima and saddle points, so different random weight initialisations follow different trajectories to different solutions. When data noise is raised to `50`, a high-capacity FFN can still fit the noisy training points closely, but those random fluctuations do not exist in the test set—widening the generalisation gap (higher variance). Option A gets both mechanisms wrong, and Option C falsely claims shuffling changes the underlying objective's global minimum.",
      sourceSection: "## 1. Tensorflow exercises"
    },
    {
      id: "01-q13",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Diagnosing Underfitting, Good Fit & Overfitting on Spiral",
      difficulty: "medium",
      question: "Consider three `ReLU` models trained on a 2D two-class Spiral dataset (`350` train / `150` test, `lr=0.03`, `batch_size=10`):\n- **Model A** (1 hidden layer $\\times$ 8, 2 raw inputs): High train and test loss even after 3500 epochs.\n- **Model B** (2 hidden layers $\\times$ 8, 2 raw inputs): Train loss `0.019`, test loss `0.050`, both falling together.\n- **Model C** (3 hidden layers $\\times$ 8, 7 engineered inputs): Converges in <200 epochs, test loss ~$4\\times$ train loss.\n\nWhich diagnosis and primary remedy pairing is most accurate?",
      options: [
        "Model A suffers from high variance (add $L_2$ regularisation); Model B is well-generalised; Model C suffers from high bias (add more hidden layers).",
        "Model A is underfitting due to `lr=0.03` being too large (lower `lr`); Model B is overfitting (`0.050 > 0.019`); Model C is optimal because it converges fastest.",
        "Model A suffers from high bias/underfitting (increase depth/capacity); Model B is well-generalised; Model C overfits (add regularisation or reduce capacity)."
      ],
      answerIndex: 2,
      explanation: "Model A's persistently high train and test losses indicate high bias / underfitting because a single 8-unit layer (`33` params) lacks the depth to separate intertwined spirals; the remedy is more depth/capacity. Model B's low, co-decreasing train (`0.019`) and test (`0.050`) losses reflect a good fit. Model C's rapid convergence with test loss ~$4\\times$ train loss indicates high variance / overfitting; the remedy is regularisation ($L_2$, dropout), fewer features/parameters, or more data. Option A swaps high bias and high variance between Models A and C; Option B misdiagnoses Model A's capacity bottleneck and mistakes fast training convergence in Model C for good generalisation.",
      sourceSection: "## 1. Tensorflow exercises"
    },
    {
      id: "01-q14",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Flattening, FFN Forward Pass & Argmax Shapes",
      difficulty: "medium",
      question: "An MNIST mini-batch `X` has shape `(64, 1, 28, 28)` and passes through (`nn.Linear` default: `bias=True`):\n```python\nx = X.view(X.size(0), -1)\nh = torch.sigmoid(nn.Linear(784, 200)(x))\nlogits = nn.Linear(200, 10)(h)\npreds = torch.argmax(logits, dim=1, keepdim=True)\n```\nWhat are the exact shapes of `x`, `logits`, and `preds`?",
      options: [
        "`x`: `(64, 1, 784)`, `logits`: `(64, 1, 10)`, `preds`: `(64, 1)`",
        "`x`: `(64, 784)`, `logits`: `(64, 10)`, `preds`: `(64,)`",
        "`x`: `(64, 784)`, `logits`: `(64, 10)`, `preds`: `(64, 1)`"
      ],
      answerIndex: 2,
      explanation: "`X.view(X.size(0), -1)` keeps `dim=0` (`64`) and flattens all remaining dimensions (`1 * 28 * 28 = 784`) into `dim=1`, yielding `x` of shape `(64, 784)`. Passing through `Linear(784, 200)` and `Linear(200, 10)` yields `logits` of shape `(64, 10)`. Because `keepdim=True` is passed to `torch.argmax(..., dim=1, keepdim=True)`, the reduced axis is retained as size `1`, giving `preds` of shape `(64, 1)`. Option A confuses `view(64, -1)` with preserving the channel dim; Option B ignores `keepdim=True`.",
      sourceSection: "## 5. A simple feed-forward network (FFN) with PyTorch"
    },
    {
      id: "01-q15",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Higher-Rank Inputs to nn.Linear",
      difficulty: "hard",
      question: "A 3D tensor `x = torch.randn(4, 3, 784)` is passed through a feed-forward network `model` (`Linear(784, 200) -> Sigmoid -> Linear(200, 50) -> Sigmoid -> Linear(50, 10)`), and then averaged over `dim=1`:\n```python\nout = model(x)\npooled = out.mean(dim=1)\n```\nWhat are the exact shapes of `out` and `pooled`?",
      options: [
        "`out`: `(4, 3, 10)`, `pooled`: `(4, 10)`",
        "`out`: `(12, 10)`, `pooled`: `(12,)`",
        "`out`: `(4, 3, 10)`, `pooled`: `(3, 10)`"
      ],
      answerIndex: 0,
      explanation: "`nn.Linear(in_features, out_features)` operates exclusively on the last dimension and preserves all leading dimensions: `(4, 3, 784) -> (4, 3, 200) -> (4, 3, 50) -> (4, 3, 10)`. Calling `out.mean(dim=1)` (default `keepdim=False`) averages across axis `1` (size `3`), producing `(4, 10)`. Option B falsely assumes `nn.Linear` flattens leading dimensions; Option C reduces `dim=0` instead of `dim=1`.",
      sourceSection: "## 5. A simple feed-forward network (FFN) with PyTorch"
    },
    {
      id: "01-q16",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Diagnosing a Shape Mismatch in FFN Forward Pass",
      difficulty: "medium",
      question: "Given an MNIST batch `X` of shape `(32, 28, 28)`, trace the snippet below (`nn.Linear` default: `bias=True`):\n```python\nx  = X.view(-1, 28 * 28)          # Line 1\nh1 = torch.relu(fc1(x))           # Line 2: fc1 = nn.Linear(784, 200)\nh2 = torch.relu(fc2(h1))          # Line 3: fc2 = nn.Linear(200, 50)\nout = fc3(h2.T)                   # Line 4: fc3 = nn.Linear(50, 10)\n```\nWhich line raises a `RuntimeError`, and why?",
      options: [
        "Line 1, because `X` lacks a channel dimension so `X.view(-1, 28 * 28)` cannot infer the batch size `32`.",
        "Line 4, because `h2.T` transposes `(32, 50)` to `(50, 32)`, giving last dimension `32` instead of `50` required by `fc3`.",
        "Line 2, because `nn.Linear(784, 200)` expects column vectors of shape `(784, 32)` rather than row-batched `(32, 784)`."
      ],
      answerIndex: 1,
      explanation: "Line 1 produces `(32, 784)`, Line 2 produces `(32, 200)`, and Line 3 produces `h2` of shape `(32, 50)`. On Line 4, `h2.T` transposes `h2` to `(50, 32)`. Since `fc3 = nn.Linear(50, 10)` multiplies along the **last** dimension expecting `50`, receiving `32` immediately raises a `RuntimeError` (`mat1 and mat2 shapes cannot be multiplied (50x32 and 50x10)`). Option A is false (`32 * 28 * 28 / 784 = 32`), and Option C is false (PyTorch uses batch-first `(B, in_features)`).",
      sourceSection: "## 5. A simple feed-forward network (FFN) with PyTorch"
    },
    {
      id: "01-q17",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Final Incomplete Batch & Argmax Shape",
      difficulty: "hard",
      question: "An MNIST validation set of `6,000` grayscale images (`28 x 28` each) is loaded with `DataLoader(..., batch_size=64, drop_last=False)`. On the **final (94th) mini-batch**, `X` is flattened to `784` features and passed through a 10-class FFN (`Linear(784, 128) -> Sigmoid -> Linear(128, 10)`), followed by `preds = torch.argmax(logits, dim=1)`. What are the shapes of `X`, `logits`, and `preds`?",
      options: [
        "`X`: `(64, 28, 28)`, `logits`: `(64, 10)`, `preds`: `(64,)`",
        "`X`: `(48, 28, 28)`, `logits`: `(48, 10)`, `preds`: `(48, 1)`",
        "`X`: `(48, 28, 28)`, `logits`: `(48, 10)`, `preds`: `(48,)`"
      ],
      answerIndex: 2,
      explanation: "Since $64 \\times 93 = 5,952$, the remaining final batch contains $6,000 - 5,952 = 48$ images (`drop_last=False` does not pad or drop it). Thus `X` is `(48, 28, 28)`, `logits` is `(48, 10)`, and `torch.argmax(logits, dim=1)` (default `keepdim=False`) collapses `dim=1` to produce `(48,)`. Option A wrongly assumes PyTorch pads incomplete batches to `64`; Option B wrongly assumes `keepdim=True`.",
      sourceSection: "## 2. simpleFFN exercise"
    },
    {
      id: "01-q18",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Debugging Flatten & Reshape Mismatches",
      difficulty: "hard",
      question: "An MNIST batch `X` has shape `(64, 1, 28, 28)` and `fc1 = nn.Linear(784, 128)`. Why do both `fc1(X)` and `fc1(X.view(784, -1))` raise a `RuntimeError`, and what reshape fixes it?",
      options: [
        "Both fail because `fc1` requires last dim `784` (not `28` or `64`), and `X.view(784, -1)` also scrambles batch/pixel order; use `X.view(-1, 784)` for `(64, 128)`.",
        "`fc1(X)` fails only because `X` is 4D, whereas `X.view(784, -1)` is valid 2D and fails only because `64` is not divisible by `128`; use `X.view(128, -1)` instead.",
        "`fc1(X)` fails because `nn.Linear` cannot accept channels of size `1`, while `X.view(784, -1)` succeeds and outputs `(128, 64)`; use `X.squeeze(1)` for `(64, 128)`."
      ],
      answerIndex: 0,
      explanation: "`nn.Linear(784, 128)` multiplies along the **last** dimension expecting `784`. Raw `X` has shape `(64, 1, 28, 28)` (last dim `28 != 784`), and `X.view(784, -1)` reshapes to `(784, 64)` (last dim `64 != 784`, while also mixing pixels across samples). Using `X.view(-1, 784)` (or `X.flatten(start_dim=1)`) produces `(64, 784)`, which `fc1` maps to `(64, 128)`. Option B is false (`nn.Linear` accepts 4D tensors if the last dim matches, and `64` vs `128` is unrelated), and Option C is false (`X.squeeze(1)` still leaves `(64, 28, 28)` with last dim `28`).",
      sourceSection: "## 5. A simple feed-forward network (FFN) with PyTorch"
    },
    {
      id: "01-q19",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "Mixed Bias FFN Parameter Count",
      difficulty: "medium",
      question: "How many trainable parameters does the following feed-forward network contain?\n```python\nnn.Sequential(\n    nn.Linear(784, 200, bias=False), nn.Sigmoid(),\n    nn.Linear(200, 50,  bias=True),  nn.Sigmoid(),\n    nn.Linear(50,  10,  bias=False), nn.Sigmoid()\n)\n```",
      options: [
        "`167,350`",
        "`167,300`",
        "`167,560`"
      ],
      answerIndex: 0,
      explanation: "`nn.Sigmoid()` has `0` trainable parameters. Computing each `nn.Linear` layer:\n- `Linear(784, 200, bias=False)`: $784 \\times 200 = 156,800$\n- `Linear(200, 50, bias=True)`: $200 \\times 50 + 50 = 10,050$\n- `Linear(50, 10, bias=False)`: $50 \\times 10 = 500$\nTotal = $156,800 + 10,050 + 500 = 167,350$. Option B (`167,300`) forgets the 50 biases on the middle layer; Option C (`167,560`) mistakenly adds biases to all three layers ($+200 + 50 + 10$).",
      sourceSection: "## 5. A simple feed-forward network (FFN) with PyTorch"
    },
    {
      id: "01-q20",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "Parameter Delta From Engineered Spiral Features",
      difficulty: "medium",
      question: "All `nn.Linear` layers below use PyTorch's default `bias=True` (and `nn.ReLU()` has `0` parameters). How many **additional** trainable parameters are introduced when upgrading from **Model 1** (`2 -> 8 -> 8 -> 1`) to **Model 2** (`7 -> 8 -> 8 -> 8 -> 1`)?",
      options: [
        "`104`",
        "`112`",
        "`72`"
      ],
      answerIndex: 1,
      explanation: "Using `out * (in + 1)` per layer:\n- **Model 1** (`2 -> 8 -> 8 -> 1`): $8(3) + 8(9) + 1(9) = 24 + 72 + 9 = 105$.\n- **Model 2** (`7 -> 8 -> 8 -> 8 -> 1`): $8(8) + 8(9) + 8(9) + 1(9) = 64 + 72 + 72 + 9 = 217$.\nAdditional parameters = $217 - 105 = 112$ (equivalently: $5 \\times 8 = 40$ new input weights + $8 \\times 9 = 72$ for the new hidden layer). Option A (`104`) omits the 8 bias terms of the added `8 -> 8` layer; Option C (`72`) counts only the added hidden layer and forgets the 5 extra input features.",
      sourceSection: "## 1. Tensorflow exercises"
    },
    {
      id: "01-q21",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "Parameter Reduction Across FFN Variants",
      difficulty: "hard",
      question: "Compare two 10-class MNIST FFN architectures with `Sigmoid` activations:\n- **Model A**: `784 -> 200 -> 50 -> 10` with `bias=True` on all `nn.Linear` layers.\n- **Model B**: `784 -> 128 -> 10` with `bias=False` on all `nn.Linear` layers.\n\nExactly how many fewer trainable parameters does **Model B** have compared to **Model A**?",
      options: [
        "`65,668`",
        "`65,790`",
        "`65,928`"
      ],
      answerIndex: 2,
      explanation: "- **Model A (`bias=True`)**: $(784 \\times 200 + 200) + (200 \\times 50 + 50) + (50 \\times 10 + 10) = 157,000 + 10,050 + 510 = 167,560$.\n- **Model B (`bias=False`)**: $784 \\times 128 + 128 \\times 10 = 100,352 + 1,280 = 101,632$.\n- **Difference**: $167,560 - 101,632 = 65,928$.\nOption A (`65,668`) treats Model A as `bias=False` (`167,300 - 101,632`); Option B (`65,790`) treats Model B as `bias=True` (`167,560 - 101,770`).",
      sourceSection: "## 2. simpleFFN exercise"
    },
    {
      id: "01-q22",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "Multi-Layer FFN With Mixed Bias & Dropout",
      difficulty: "medium",
      question: "Consider the network below (`nn.ReLU` and `nn.Dropout` have `0` parameters; `nn.BatchNorm1d(C)` has `2 * C` trainable affine parameters):\n```python\nnn.Sequential(\n    nn.Linear(784, 128, bias=True),\n    nn.ReLU(),\n    nn.Dropout(p=0.2),\n    nn.Linear(128, 64, bias=True),\n    nn.ReLU(),\n    nn.Linear(64, 10, bias=False)\n)\n```\nWhat is its exact trainable parameter count, and what does the total become if `nn.BatchNorm1d(128)` is inserted immediately after the first `Linear` layer?",
      options: [
        "`109,386` originally; `109,642` after inserting `nn.BatchNorm1d(128)`",
        "`109,376` originally; `109,632` after inserting `nn.BatchNorm1d(128)`",
        "`109,376` originally; `109,888` after inserting `nn.BatchNorm1d(128)`"
      ],
      answerIndex: 1,
      explanation: "Layer-by-layer trainable parameters:\n- `Linear(784, 128, bias=True)`: $784 \\times 128 + 128 = 100,480$\n- `Linear(128, 64, bias=True)`: $128 \\times 64 + 64 = 8,256$\n- `Linear(64, 10, bias=False)`: $64 \\times 10 = 640$\n- `ReLU` and `Dropout`: `0`\nOriginal total = $100,480 + 8,256 + 640 = 109,376$. Inserting `nn.BatchNorm1d(128)` adds $2 \\times 128 = 256$ trainable parameters ($\\gamma, \\beta$), giving $109,376 + 256 = 109,632$. Option A mistakenly adds `10` biases to the `bias=False` final layer (`+10` on both totals); Option C mistakenly counts `BatchNorm1d`'s `256` non-trainable running mean/variance buffers as trainable (`+512` instead of `+256`).",
      sourceSection: "## 5. A simple feed-forward network (FFN) with PyTorch"
    },
    {
      id: "01-q23",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Single-Element Tuple Bug in FFN Constructor",
      difficulty: "medium",
      question: "Consider a configurable FFN class whose constructor expects a tuple of hidden-layer widths:\n```python\nclass FFN(nn.Module):\n    def __init__(self, num_hidden=(200, 50)):\n        super().__init__()\n        self.len_hidden = len(num_hidden)\n```\nA student instantiates `model = FFN(num_hidden=(128))`. What actually happens?",
      options: [
        "Python parses `(128)` as an `int`, raising `TypeError: object of type 'int' has no len()`; a 1-tuple requires a trailing comma `(128,)`.",
        "Python parses `(128)` as a 1-element tuple so `len(num_hidden)` returns `1`, but indexing `num_hidden[0]` fails inside PyTorch's `nn.ModuleList`.",
        "Python treats `(128)` as a generator of length `128`, causing `__init__` to allocate 128 hidden layers and fail with a shape mismatch."
      ],
      answerIndex: 0,
      explanation: "In Python, parentheses around a single expression without a trailing comma are grouping parentheses, not a tuple literal—`(128)` evaluates to the integer `128`. Calling `len(128)` immediately raises `TypeError: object of type 'int' has no len()`. Writing `num_hidden=(128,)` constructs a 1-element tuple. Options B and C misdescribe Python's tuple syntax.",
      sourceSection: "## 2. simpleFFN exercise"
    },
    {
      id: "01-q24",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Silent Gradient Accumulation Without zero_grad()",
      difficulty: "hard",
      question: "A training loop omits `optimizer.zero_grad()`:\n```python\nfor X, y in train_loader:\n    y_pred = model(X.view(-1, 784))\n    loss = criterion(y_pred, y)\n    loss.backward()\n    optimizer.step()\n```\nWhat happens when this loop executes across an epoch?",
      options: [
        "PyTorch raises a `RuntimeError` on the second batch because `loss.backward()` cannot write into non-empty `.grad` buffers without `retain_graph=True`.",
        "The loop runs without error, but `.grad` sums gradients across all prior mini-batches, distorting step directions and inflating effective update magnitudes.",
        "The loop trains identically to a standard loop because `optimizer.step()` automatically resets each parameter's `.grad` tensor to zero after updating weights."
      ],
      answerIndex: 1,
      explanation: "PyTorch intentionally accumulates (`+=`) new gradients into existing `.grad` buffers on every `loss.backward()` call (useful for gradient accumulation across micro-batches). Omitting `optimizer.zero_grad()` causes no error, but mixes stale gradients from earlier weight states with current gradients and inflates update magnitudes. Option A confuses `.grad` buffers with intermediate autograd graphs (`retain_graph`), and Option C is a classic misconception (`optimizer.step()` never clears `.grad`).",
      sourceSection: "## 5. A simple feed-forward network (FFN) with PyTorch"
    },
    {
      id: "01-q25",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Autograd Graph & .numpy() Conversion",
      difficulty: "medium",
      question: "Inside a training loop (outside `torch.no_grad()`), a student logs predictions via:\n```python\ny_pred = model(X.view(-1, 784))\nloss = criterion(y_pred, y)\npreds_np = y_pred.cpu().numpy()\n```\nWhat happens on the third line?",
      options: [
        "Calling `.cpu()` implicitly detaches `y_pred` from the GPU graph, so `.numpy()` succeeds but silently prevents `loss.backward()` from updating GPU weights.",
        "Calling `.numpy()` succeeds if the model is already on CPU, and only raises a `RuntimeError` when `y_pred` originates on a CUDA device.",
        "PyTorch raises a `RuntimeError` on both CPU and GPU because `.numpy()` requires a detached tensor; the fix is `y_pred.detach().cpu().numpy()`."
      ],
      answerIndex: 2,
      explanation: "Because `y_pred` has `requires_grad=True` (attached to the autograd graph), `.numpy()` fails regardless of device (`RuntimeError: Can't call numpy() on Tensor that requires grad`). Calling `.detach()` creates a view excluded from autograd without affecting `loss.backward()`. Option A is false (`.cpu()` preserves `requires_grad=True` as a differentiable device transfer), and Option B is false (the check applies on CPU too).",
      sourceSection: "## 5. A simple feed-forward network (FFN) with PyTorch"
    },
    {
      id: "01-q26",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Exact vs Biased Epoch Loss Aggregation",
      difficulty: "hard",
      question: "`criterion = nn.CrossEntropyLoss()` (default `reduction='mean'`) is evaluated on a `100`-sample validation set with `batch_size=64` (`drop_last=False`). Batch 1 (`64` samples) has mean loss `0.20`, and Batch 2 (`36` samples) has mean loss `0.60`.\n```python\nepoch_loss_A = sum(batch_means) / len(val_loader)\nepoch_loss_B = sum(m * b_size for m, b_size in batches) / len(val_loader.dataset)\n```\nWhat are the values of `epoch_loss_A` and `epoch_loss_B`, and what happens if `loss` tensors are summed without `.item()`?",
      options: [
        "`epoch_loss_A = 0.400` (over-weights the 36-sample tail batch), `epoch_loss_B = 0.344` (exact); omitting `.item()` retains autograd graphs across batches and risks OOM.",
        "`epoch_loss_A = 0.344` (exact), `epoch_loss_B = 0.400` (double-counts sample sizes); omitting `.item()` only slows CPU logging without increasing GPU memory usage.",
        "`epoch_loss_A = 0.400` and `epoch_loss_B = 0.344`, but both are biased unless `drop_last=True`; omitting `.item()` raises a `RuntimeError` on the second batch."
      ],
      answerIndex: 0,
      explanation: "`epoch_loss_A` averages batch means equally: $(0.20 + 0.60) / 2 = 0.400$, giving the 36-sample tail batch 50% weight instead of 36%. `epoch_loss_B` weights each batch mean by its size before dividing by `100`: $(64 \\times 0.20 + 36 \\times 0.60) / 100 = (12.8 + 21.6) / 100 = 0.344$, recovering the exact dataset mean. Accumulating raw `loss` tensors without `.item()` keeps every mini-batch's computation graph alive in memory for the entire epoch, causing memory leaks / OOM crashes. Option B swaps the two values and understates the memory leak; Option C wrongly claims `epoch_loss_B` is biased and falsely claims missing `.item()` raises an immediate `RuntimeError`.",
      sourceSection: "## 5. A simple feed-forward network (FFN) with PyTorch"
    }
  ]
});

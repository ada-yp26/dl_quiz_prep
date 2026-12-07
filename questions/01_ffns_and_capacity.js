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
    },
    {
      id: "01-q27",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Dying ReLU Mechanism",
      difficulty: "medium",
      question: "Although `ReLU` avoids positive saturation, a `ReLU` hidden unit can suffer from the **dying ReLU** problem during gradient-based training. What causes a `ReLU` neuron to become permanently inactive?",
      options: [
        "Repeated large positive pre-activations push the neuron into a flat upper asymptote where its derivative decays exponentially toward zero across all training samples.",
        "The discontinuity of `ReLU` at $z = 0$ causes PyTorch's automatic differentiation engine to assign `NaN` gradients whenever any input sample yields a zero pre-activation.",
        "A large negative update shifts pre-activations below $0$ for every training sample, fixing the slope at $0$ and blocking all incoming weight and bias updates."
      ],
      answerIndex: 2,
      explanation: "For $z < 0$, $\\text{ReLU}(z) = 0$ and its derivative is identically $0$. If a large gradient step (e.g., from a high learning rate) pushes a neuron's weights/bias such that $w^T x + b < 0$ for every sample in the dataset, its local gradient is always $0$, so no further gradient updates can ever revive it. Option A is false (`ReLU` has no upper asymptote—its slope stays $1$ for all $z > 0$), and Option B is false (frameworks define a subgradient of `0` at $z = 0$, never `NaN`).",
      sourceSection: "## 1. Tensorflow exercises"
    },
    {
      id: "01-q28",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Symmetry Breaking & Zero Initialisation",
      difficulty: "hard",
      question: "Suppose every weight and bias in a 3-hidden-layer `ReLU` or `Sigmoid` feed-forward network (width `128` per layer) is initialised to the exact same constant `0.0` before training with SGD. What happens during training?",
      options: [
        "Every neuron in a layer produces identical activations and receives identical gradients, collapsing the entire layer to a single effective unit.",
        "PyTorch's autograd engine detects duplicate rows in each weight matrix and automatically injects Gaussian noise on the first `loss.backward()` call.",
        "The first gradient step breaks symmetry automatically because mini-batch shuffling feeds different sample orders to each hidden neuron in the layer."
      ],
      answerIndex: 0,
      explanation: "With identical (e.g., all-zero) weights, every hidden unit in a layer computes the exact same pre-activation, outputs the same activation, and receives the exact same backpropagated gradient—so all `128` units remain permanently identical (no symmetry breaking). Under `ReLU`, all-zero weights also produce zero activations and zero gradients immediately. Option B is false (autograd never injects noise automatically), and Option C is false (every neuron in a layer sees the exact same mini-batch).",
      sourceSection: "## 1. Tensorflow exercises"
    },
    {
      id: "01-q29",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Depth vs Width in Piecewise-Linear Networks",
      difficulty: "medium",
      question: "On a 2D intertwined Spiral classification problem, a 1-hidden-layer `ReLU` network with 8 neurons fails to separate the classes even after 3,500 epochs, whereas a 2-hidden-layer `ReLU` network with 8 neurons per layer achieves a clean fit. Why does adding depth help so much more than merely adding a few neurons to one layer?",
      options: [
        "Adding a second hidden layer converts piecewise-linear `ReLU` units into smooth polynomial curves capable of representing circular arcs directly.",
        "Composing `ReLU` layers folds input space hierarchically, creating far more linear regions per parameter than a single shallow layer.",
        "A single hidden layer can only partition 2D space with parallel hyperplanes, whereas a second hidden layer allows hyperplanes to intersect at arbitrary angles."
      ],
      answerIndex: 1,
      explanation: "Each `ReLU` hidden layer folds the representation produced by the previous layer; stacking layers multiplies the number of distinct piecewise-linear regions exponentially with depth, enabling complex curved boundaries like spirals with modest width. Option A is false (any composition of `ReLU` and linear layers remains piecewise-linear, not polynomial), and Option C is false (a single hidden layer's hyperplanes can already have arbitrary orientations and intersect).",
      sourceSection: "## 1. Tensorflow exercises"
    },
    {
      id: "01-q30",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Lack of Spatial Invariance in Flattened FFNs",
      difficulty: "hard",
      question: "When an FFN classifies `28 x 28` grayscale digit images by flattening them into `784`-element vectors, why does shifting a test digit by just 3 pixels to the right often degrade accuracy sharply compared to centred digits?",
      options: [
        "Flattening a 2D image via `X.view(-1, 784)` discards pixel intensity ordering and rounds sub-pixel coordinates to binary values before the first linear layer.",
        "Standardisation with dataset mean and standard deviation assumes every digit stroke passes through the central pixel `(14, 14)` during inference.",
        "Each input weight is tied to one fixed pixel index, so shifting the digit activates different weights that lack shared spatial detectors."
      ],
      answerIndex: 2,
      explanation: "A fully connected `Linear(784, H)` layer assigns an independent weight to every absolute pixel position `(r, c)`. Because weights are not shared across spatial coordinates, translating a digit by 3 pixels routes its strokes into completely different input weights than those trained on centred digits. Option A is false (`view` preserves exact floating-point intensities), and Option B is false (global scalar standardisation makes no positional assumption).",
      sourceSection: "## 5. A simple feed-forward network (FFN) with PyTorch"
    },
    {
      id: "01-q31",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Why ReLU Is Avoided on Classification Output Layers",
      difficulty: "medium",
      question: "Although `ReLU` is the default choice for hidden layers in feed-forward networks, why is it **avoided** on the final output layer of a 10-class classifier trained with `nn.CrossEntropyLoss()`?",
      options: [
        "`ReLU` clamps all negative logits to `0`, erasing relative differences among negative class scores and stalling gradients for suppressed classes.",
        "`ReLU` outputs unbounded positive values, which causes `nn.CrossEntropyLoss()` to raise a `ValueError` whenever any logit exceeds `1.0`.",
        "`ReLU` cannot be differentiated at the output of a network because `CrossEntropyLoss` requires strictly bounded activations in $(0, 1)$."
      ],
      answerIndex: 0,
      explanation: "`nn.CrossEntropyLoss()` expects raw unbounded real-valued logits in $(-\\infty, +\\infty)$ so `LogSoftmax` can assign arbitrarily small probabilities to wrong classes via negative logits. Placing `ReLU` on the output truncates all negative logits to `0` (capping how strongly wrong classes can be suppressed and zeroing their gradients). Option B is false (`CrossEntropyLoss` accepts unbounded real logits), and Option C is false (bounded $(0, 1)$ outputs actually hurt `CrossEntropyLoss`).",
      sourceSection: "## 1. Tensorflow exercises"
    },
    {
      id: "01-q32",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Standardising Validation & Test Splits Correctly",
      difficulty: "hard",
      question: "A practitioner standardises `X_train` using its mean and standard deviation $(\\mu_{\\text{train}}, \\sigma_{\\text{train}})$, but standardises `X_val` and `X_test` using each split's *own* mean and standard deviation. Why is this a methodological error?",
      options: [
        "Using separate means and standard deviations changes the tensor dtype of `X_val` and `X_test` to `float64`, causing a precision mismatch with `float32` weights.",
        "It leaks test distribution stats and shifts the input coordinate frame across splits—even breaking single-sample inference where $\\sigma$ is undefined.",
        "Standardising `X_val` with its own statistics guarantees that validation accuracy will always be strictly lower than training accuracy on every epoch."
      ],
      answerIndex: 1,
      explanation: "Validation and test inputs must be transformed using the exact $(\\mu_{\\text{train}}, \\sigma_{\\text{train}})$ fitted on the training set. Computing fresh stats on `X_test` leaks information about the test distribution and maps identical raw pixel values to different standardised numbers across splits (and fails completely at single-sample deployment). Option A is false (dtype is unaffected), and Option C is false (it does not deterministically lower accuracy).",
      sourceSection: "## 5. A simple feed-forward network (FFN) with PyTorch"
    },
    {
      id: "01-q33",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "GPU Reproducibility & cuDNN Benchmark Trade-off",
      difficulty: "medium",
      question: "To reproduce an FFN experiment identically across GPU runs, a helper sets `random.seed`, `np.random.seed`, `torch.manual_seed`, `torch.cuda.manual_seed_all`, and `torch.backends.cudnn.benchmark = False`. Why is `cudnn.benchmark = False` included, and what is its trade-off?",
      options: [
        "It prevents PyTorch from using GPU memory for mini-batches, guaranteeing deterministic CPU execution at the cost of disabling CUDA acceleration.",
        "It freezes random weight initialisation across epochs so weights never diverge, at the cost of requiring a fixed `batch_size=1` during training.",
        "It disables cuDNN's runtime kernel auto-tuner so algorithm choice stays consistent across runs, trading away some potential GPU speedup."
      ],
      answerIndex: 2,
      explanation: "When `cudnn.benchmark = True`, cuDNN profiles multiple low-level GPU kernels at runtime and picks the fastest one for the current input shape, which can vary across runs and introduce slight floating-point non-determinism. Setting it to `False` improves run-to-run reproducibility at the expense of potentially slower kernel execution. Options A and B misstate what `cudnn.benchmark` controls.",
      sourceSection: "## 2. simpleFFN exercise"
    },
    {
      id: "01-q34",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Diagnosing Learning-Rate Extremes From Loss Curves",
      difficulty: "hard",
      question: "Two identical 3-hidden-layer `ReLU` FFNs are trained with SGD (`batch_size=64`) on the same standardised dataset using different learning rates:\n- **Run 1**: Training loss oscillates violently and explodes to `NaN` by epoch 3.\n- **Run 2**: Training loss decreases smoothly from `2.30` to `2.18` over 30 epochs with validation accuracy stuck near `25%`.\n\nWhat is the most likely diagnosis?",
      options: [
        "Run 1's learning rate is too large (overshooting valley walls into divergence), while Run 2's learning rate is too small (taking tiny steps).",
        "Run 1 suffers from severe overfitting due to high capacity, while Run 2 suffers from exploding gradients caused by `ReLU` having unbounded slope.",
        "Run 1 uses `batch_size=64` which is too large for SGD, while Run 2 has converged to the global minimum of the non-convex loss surface."
      ],
      answerIndex: 0,
      explanation: "An overly large learning rate causes gradient steps to overshoot the minimum and bounce progressively higher up the loss walls until floating-point overflow (`NaN`). An overly small learning rate makes minuscule updates per step, leaving both training and validation loss near initialisation after 30 epochs. Option B misdiagnoses divergence as overfitting and slow progress as exploding gradients; Option C is false on both counts.",
      sourceSection: "## 1. Tensorflow exercises"
    },
    {
      id: "01-q35",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "LogSoftmax & .max(dim=1) Tuple Unpacking",
      difficulty: "medium",
      question: "In an MNIST classification loop, `logits` has shape `(64, 10)` (`torch.float32`). Trace:\n```python\nlogp = F.log_softmax(logits, dim=1)\nmax_out = logp.max(dim=1)\nvals, preds = max_out[0], max_out[1]\n```\nWhat are the exact shapes and dtypes of `vals` and `preds`?",
      options: [
        "`vals`: `(64, 1)` `float32`, `preds`: `(64, 1)` `int64`",
        "`vals`: `(64,)` `float32`, `preds`: `(64,)` `int64`",
        "`vals`: `(10,)` `float32`, `preds`: `(10,)` `int64`"
      ],
      answerIndex: 1,
      explanation: "`F.log_softmax(logits, dim=1)` preserves shape `(64, 10)`. Calling `.max(dim=1)` (default `keepdim=False`) returns a named tuple `(values, indices)` reduced along axis `1`: `vals` holds the maximum log-probability per sample with shape `(64,)` (`float32`), and `preds` holds the argmax class index per sample with shape `(64,)` (`int64` / `torch.long`). Option A wrongly assumes `keepdim=True`; Option C reduces along `dim=0` instead of `dim=1`.",
      sourceSection: "## 5. A simple feed-forward network (FFN) with PyTorch"
    },
    {
      id: "01-q36",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Parallel Two-Branch FFN Concatenation",
      difficulty: "hard",
      question: "An input batch `x` has shape `(16, 2, 14, 14)` and passes through two parallel linear branches (`bias=True` default):\n```python\nx_flat = x.view(x.size(0), -1)\nb1 = torch.relu(nn.Linear(392, 64)(x_flat))\nb2 = torch.relu(nn.Linear(392, 32)(x_flat))\nmerged = torch.cat([b1, b2], dim=1)\nout = nn.Linear(96, 5)(merged)\n```\nWhat are the exact shapes of `x_flat`, `merged`, and `out`?",
      options: [
        "`x_flat`: `(16, 196)`, `merged`: `(32, 96)`, `out`: `(32, 5)`",
        "`x_flat`: `(16, 392)`, `merged`: `(16, 64, 32)`, `out`: `(16, 5)`",
        "`x_flat`: `(16, 392)`, `merged`: `(16, 96)`, `out`: `(16, 5)`"
      ],
      answerIndex: 2,
      explanation: "`x.view(16, -1)` flattens `2 * 14 * 14 = 392`, yielding `x_flat` of shape `(16, 392)`. Branch outputs `b1` `(16, 64)` and `b2` `(16, 32)` concatenated along `dim=1` produce `merged` of shape `(16, 64 + 32) = (16, 96)`. Passing `merged` into `nn.Linear(96, 5)` yields `out` of shape `(16, 5)`. Option A forgets the factor of `2` in `2 * 14 * 14` and concatenates on `dim=0`; Option B confuses `torch.cat` with stacking/outer-product dimensions.",
      sourceSection: "## 5. A simple feed-forward network (FFN) with PyTorch"
    },
    {
      id: "01-q37",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "4-Layer Mixed-Bias ReLU FFN Parameter Count",
      difficulty: "medium",
      question: "How many trainable parameters does the following feed-forward network contain (`nn.ReLU()` has `0` parameters)?\n```python\nnn.Sequential(\n    nn.Linear(64, 128, bias=True),\n    nn.ReLU(),\n    nn.Linear(128, 64, bias=False),\n    nn.ReLU(),\n    nn.Linear(64, 16, bias=True),\n    nn.ReLU(),\n    nn.Linear(16, 4, bias=True)\n)\n```",
      options: [
        "`17,620`",
        "`17,684`",
        "`17,472`"
      ],
      answerIndex: 0,
      explanation: "Computing layer by layer:\n- `Linear(64, 128, bias=True)`: $64 \\times 128 + 128 = 8,192 + 128 = 8,320$\n- `Linear(128, 64, bias=False)`: $128 \\times 64 = 8,192$\n- `Linear(64, 16, bias=True)`: $64 \\times 16 + 16 = 1,024 + 16 = 1,040$\n- `Linear(16, 4, bias=True)`: $16 \\times 4 + 4 = 64 + 4 = 68$\nTotal = $8,320 + 8,192 + 1,040 + 68 = 17,620$. Option B (`17,684`) mistakenly adds `64` biases to the `bias=False` second layer; Option C (`17,472`) omits all biases (`8,192 + 8,192 + 1,024 + 64`).",
      sourceSection: "## 5. A simple feed-forward network (FFN) with PyTorch"
    },
    {
      id: "01-q38",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "CPU/GPU Device Mismatch on Targets",
      difficulty: "medium",
      question: "A model is moved to GPU via `model = model.to('cuda')`, and the training loop executes:\n```python\nfor X, y in train_loader:\n    X = X.to('cuda')\n    optimizer.zero_grad()\n    logits = model(X.view(-1, 784))\n    loss = criterion(logits, y)\n    loss.backward()\n    optimizer.step()\n```\nWhat happens when this loop runs?",
      options: [
        "PyTorch automatically copies `y` to `'cuda'` inside `criterion(logits, y)` with a slight slowdown, so training completes normally.",
        "`criterion(logits, y)` raises a `RuntimeError` because `logits` is on `'cuda'` while `y` remained on `'cpu'`.",
        "`criterion(logits, y)` succeeds on CPU by moving `logits` off GPU, but `loss.backward()` then fails to update GPU weights."
      ],
      answerIndex: 1,
      explanation: "PyTorch never implicitly transfers tensors across devices during operations. Because `X` and `model` are on `'cuda'`, `logits` is a CUDA tensor, whereas `y` was never moved with `y = y.to('cuda')`. Calling `criterion(logits, y)` immediately raises `RuntimeError: Expected all tensors to be on the same device`. Options A and C falsely assume automatic device transfers.",
      sourceSection: "## 5. A simple feed-forward network (FFN) with PyTorch"
    },
    {
      id: "01-q39",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "In-Place Division on uint8 Image Tensors",
      difficulty: "hard",
      question: "Raw 8-bit grayscale images `raw_X` have dtype `torch.uint8` (`[0, 255]`). A student writes:\n```python\ndef apply_standardization(X):\n    X /= 255.0\n    X -= 0.1307\n    X /= 0.3081\n    return X\n\nX_train = apply_standardization(raw_X)\n```\nWhy does this fail, and what secondary hazard remains even if `raw_X.float()` is passed?",
      options: [
        "In-place `/=` silently truncates `uint8` values to `0` without raising an error, and passing `raw_X.float()` still mutates `raw_X` in-place because `.float()` returns a view.",
        "In-place `/=` succeeds on `uint8` by promoting `raw_X` to `float32`, but `X -= 0.1307` fails because negative floats cannot be stored in unsigned tensors.",
        "`X /= 255.0` raises a `RuntimeError` (`Float` cannot cast in-place into `Byte`), and in-place ops mutate any existing `float32` tensor if called twice."
      ],
      answerIndex: 2,
      explanation: "In PyTorch, in-place division `X /= 255.0` on a `torch.uint8` (`Byte`) tensor cannot change the tensor's dtype in-place and immediately raises `RuntimeError: result type Float can't be cast to the desired output type Byte`. Even when `X` is already `float32`, mutating `X` in-place means calling `apply_standardization(X)` a second time silently double-standardises the data. Option A is false (PyTorch raises a `RuntimeError` rather than silently truncating, and `.float()` on `uint8` allocates a new copy), and Option B is false (`X /= 255.0` never promotes dtype in-place).",
      sourceSection: "## 5. A simple feed-forward network (FFN) with PyTorch"
    },
    {
      id: "01-q40",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Sigmoid Gradient Attenuation",
      difficulty: "hard",
      question: "A student argues that a 6-layer Sigmoid FFN will avoid vanishing gradients as long as every layer's pre-activations $z$ are carefully initialised near $0$ (well inside the unsaturated central region of $\\sigma(z) = \\frac{1}{1+e^{-z}}$). Given $\\sigma'(z) = \\sigma(z)(1 - \\sigma(z))$, why is this argument still flawed when weights have unit scale?",
      options: [
        "At $z = 0$, $\\sigma'(0) = 0.5$ causes gradients to oscillate in sign across layers, cancelling updates whenever the network depth is even.",
        "The derivative peaks at $\\sigma'(0) = 0.25$, so chaining 6 layers multiplies backpropagated gradients by at most $0.25^6 \\approx 2.4 \\times 10^{-4}$ even without saturation.",
        "Because $\\sigma(0) = 0.5$ is strictly positive, every hidden bias receives an identical constant gradient that forces all neurons to collapse onto the same hyperplane."
      ],
      answerIndex: 1,
      explanation: "The Sigmoid derivative $\\sigma'(z) = \\sigma(z)(1 - \\sigma(z))$ attains its global maximum at $z = 0$, where $\\sigma(0) = 0.5$ and $\\sigma'(0) = 0.25$. Even if every neuron stays right at $z = 0$ (zero saturation), backpropagating through 6 layers multiplies the gradient by $0.25^6 \\approx 2.44 \\times 10^{-4}$ (assuming unit-scale weights), severely attenuating early-layer gradients. Option A miscomputes $\\sigma'(0)$ and invents sign oscillation ($\\sigma'(z) > 0$ everywhere); Option C confuses non-zero-centred activations (which cause zig-zagging weight updates) with weight symmetry collapse.",
      sourceSection: "## 1. Tensorflow exercises"
    }
  ]
});

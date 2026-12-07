window.QUIZ_BANK = window.QUIZ_BANK || [];
window.QUIZ_BANK.push({
  moduleId: "02",
  moduleTitle: "02 - Optimization, Losses & Regularisation",
  sourceFiles: [
    "notes_md/Day02-DL_concepts_morning_solutions.md",
    "notes_md/Day02-DL_concepts_additional_solutions.md"
  ],
  questions: [
    {
      id: "02-q01",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Supervised vs Unsupervised Learning",
      difficulty: "medium",
      question: "How do the learning objectives of **supervised** and **unsupervised** deep learning differ in probabilistic and functional terms?",
      options: [
        "Supervised learning uses paired $(x, y)$ targets to approximate $x \\to y$ or $p(y \\mid x)$, whereas unsupervised learning models unlabelled data structure or density $p(x)$.",
        "Supervised learning estimates the marginal input density $p(x)$ via Cross-Entropy, whereas unsupervised learning learns $p(y \\mid x)$ by clustering hidden activations.",
        "Supervised learning optimises differentiable loss functions via backpropagation, whereas unsupervised learning cannot use gradient descent because no scalar loss exists without labels."
      ],
      answerIndex: 0,
      explanation: "Supervised learning trains on labelled pairs $(x, y)$ to predict targets (classification/regression, i.e., $p(y \\mid x)$), whereas unsupervised learning operates on unlabelled inputs $x$ to discover latent structure, clusters, or the data distribution $p(x)$. Option B reverses $p(y \\mid x)$ and $p(x)$, and Option C is false (deep unsupervised models such as autoencoders, VAEs, and GANs are all trained with differentiable losses and backpropagation).",
      sourceSection: "## 1. Supervised VS unsupervised learning"
    },
    {
      id: "02-q02",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Hyperparameter Search: Random vs Grid",
      difficulty: "medium",
      question: "Given a fixed budget of 25 training runs to tune both learning rate (highly sensitive) and weight decay (weakly sensitive), why does **random search** typically outperform a $5 \\times 5$ **grid search**?",
      options: [
        "Random search uses backpropagation to update hyperparameters after every epoch, whereas grid search evaluates all 25 configurations in parallel without feedback.",
        "Grid search tests only 5 distinct learning rates across 25 runs, whereas random search samples 25 unique values along every dimension.",
        "Random search guarantees locating the global optimum of validation loss, whereas grid search can only locate saddle points on non-convex hyperparameter surfaces."
      ],
      answerIndex: 1,
      explanation: "On a $5 \\times 5$ grid, each of the 5 learning-rate values is repeated 5 times across a less influential dimension, wasting budget when one hyperparameter dominates performance. Random search samples 25 distinct values of every hyperparameter simultaneously, covering the important axis much more densely. Option A is false (standard random search is non-adaptive and does not backpropagate through hyperparameters), and Option C is false (neither method guarantees a global optimum).",
      sourceSection: "## 2. Parameters and hyperparameters of a network"
    },
    {
      id: "02-q03",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Collapse of Stacked Linear Layers",
      difficulty: "hard",
      question: "Suppose you build a 10-layer network consisting solely of `nn.Linear(..., bias=True)` layers with **no** non-linear activation functions between them. What is true about the class of functions this network can represent?",
      options: [
        "Including `bias=True` on every layer breaks pure linearity and lets the 10-layer stack represent piecewise-linear decision boundaries with up to 10 bends.",
        "Stacking 10 linear layers without activations causes backpropagation gradients to vanish to zero at layer 1, preventing the network from fitting even linear datasets.",
        "Composing affine maps $W_2(W_1 x + b_1) + b_2$ collapses to one affine map $W_{\\text{eff}} x + b_{\\text{eff}}$, matching a single linear layer."
      ],
      answerIndex: 2,
      explanation: "Affine transformations are closed under composition: multiplying matrices and combining shifted biases yields a single effective weight matrix $W_{\\text{eff}} = W_{10} \\cdots W_1$ and a single effective bias $b_{\\text{eff}}$. Thus the 10-layer network can only learn linear decision boundaries. Non-linear activations (`ReLU`, `Mish`, `tanh`, `Sigmoid`) are essential to fold/warp the input space. Option A is false (biases preserve affinity, not piecewise-linearity), and Option B is false (the stack is fully differentiable and can fit linear tasks).",
      sourceSection: "## 2.1 Activation functions"
    },
    {
      id: "02-q04",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Softmax vs Independent Sigmoids",
      difficulty: "medium",
      question: "Why does binary classification ($M = 2$) require only a single `Sigmoid` output neuron, whereas mutually exclusive multi-class classification ($M > 2$) requires `Softmax` across $M$ output neurons?",
      options: [
        "For $M = 2$, $1 - p$ fixes the second class; for $M > 2$, independent Sigmoids do not sum to $1$, whereas Softmax normalises all $M$ logits jointly.",
        "For $M > 2$, independent Sigmoids produce negative probabilities when logits are small, whereas Softmax exponentiates logits so every class probability stays positive.",
        "For $M = 2$, Sigmoid computes exact log-probabilities directly, whereas for $M > 2$, Softmax is required because `nn.Linear` cannot output more than two unbounded logits."
      ],
      answerIndex: 0,
      explanation: "With two mutually exclusive classes, knowing $p = \\sigma(z)$ completely determines $1 - p$. With $M > 2$ mutually exclusive classes, applying independent Sigmoids allows the $M$ outputs to sum anywhere in $(0, M)$ (appropriate for multi-label tasks, not mutually exclusive classes); `Softmax` normalises $\\exp(z_j) / \\sum_k \\exp(z_k)$ so probabilities are non-negative and sum to $1$. Option B is false (Sigmoid is always positive in $(0, 1)$), and Option C is false.",
      sourceSection: "## 2.2 Loss functions"
    },
    {
      id: "02-q05",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "LogSoftmax & Numerical Stability",
      difficulty: "hard",
      question: "Why does `nn.CrossEntropyLoss` internally compute `LogSoftmax` + `NLLLoss` directly from raw logits rather than computing `torch.log(torch.softmax(logits, dim=1))`?",
      options: [
        "Computing `LogSoftmax` rescales extreme logits into $[-1, 1]$ before taking gradients, preventing exploding weight updates during early epochs of training.",
        "$\\log$ is monotonic (preserving optima) while computing directly in log-space avoids `exp` overflow/underflow and `log(0)` instability.",
        "Because taking `torch.log` after `torch.softmax` changes the location of the loss minimum by biasing probabilities toward the uniform distribution."
      ],
      answerIndex: 1,
      explanation: "In floating-point arithmetic, large logits in `softmax` can overflow `exp(z)` to `inf` or underflow tiny probabilities to `0.0`, causing `log(0) = -inf` and `NaN` gradients. `LogSoftmax` uses the log-sum-exp identity directly in log-space to avoid these failures, while the strict monotonicity of $\\log$ preserves the exact argmax and optima. Option A is false (`LogSoftmax` outputs values in $(-\\infty, 0]$, not $[-1, 1]$), and Option C is mathematically false.",
      sourceSection: "## 2.2 Loss functions"
    },
    {
      id: "02-q06",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Gradient Descent & Backpropagation",
      difficulty: "medium",
      question: "In backpropagation with squared error $C = \\frac{1}{2}(a_L - y)^2$, what is the mathematical role of the chain rule and the leading factor of $\\frac{1}{2}$?",
      options: [
        "The chain rule approximates second-order curvature for Newton steps, while $\\frac{1}{2}$ prevents squared error from exceeding $1$ on normalised targets.",
        "The chain rule updates only output-layer weights per step, while $\\frac{1}{2}$ halves the effective learning rate $\\eta$ to guarantee monotonic convergence.",
        "The chain rule propagates loss derivatives backward to all upstream parameters, while $\\frac{1}{2}$ cancels the exponent $2$ upon differentiation."
      ],
      answerIndex: 2,
      explanation: "Backpropagation applies the multivariate chain rule from the scalar loss $C$ backward through activations $a_l, z_l$ to compute $\\nabla_\\theta C$ for every weight and bias, enabling updates $\\theta \\leftarrow \\theta - \\eta \\nabla_\\theta C$. Multiplying by $\\frac{1}{2}$ leaves the minimiser unchanged and cancels the factor of $2$ upon differentiation. Options A and B misstate both backpropagation and the role of the constant $\\frac{1}{2}$.",
      sourceSection: "## 3. Training is an optimisation problem: gradient descent and backpropagation"
    },
    {
      id: "02-q07",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "L1 vs L2, Dropout & BatchNorm Mechanisms",
      difficulty: "hard",
      question: "Which statement accurately contrasts the regularisation mechanisms of $L_1$, $L_2$ (weight decay), Dropout, and Batch Normalisation?",
      options: [
        "$L_1$ drives small weights to exact zero (sparsity), $L_2$ shrinks large weights smoothly, Dropout zeroes neurons only in training, and BatchNorm normalises activations with learnable $\\gamma, \\beta$.",
        "$L_2$ drives small weights to exact zero (sparsity), $L_1$ shrinks large weights proportionally, Dropout scales test activations down by $p$, and BatchNorm has zero trainable parameters.",
        "$L_1$ and $L_2$ penalise hidden activation magnitudes rather than weights, Dropout stays active in `eval()` to average predictions, and BatchNorm removes the need for non-linearities."
      ],
      answerIndex: 0,
      explanation: "$L_1$ ($\\lambda \\sum |w_i|$) has constant-magnitude gradient $\\pm \\lambda$ that pushes small weights all the way to `0` (sparsity); $L_2$ ($\\lambda \\sum w_i^2$) has gradient $2\\lambda w_i$ that shrinks weights proportionally toward zero; Dropout zeroes units with probability $p$ only during training (approximate ensemble); BatchNorm normalises mini-batch activations with trainable scale/shift $(\\gamma, \\beta)$. Options B and C swap or misstate these properties.",
      sourceSection: "## 5. Bias and variance, and regularisers:"
    },
    {
      id: "02-q08",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Train, Validation & Test Split Leakage",
      difficulty: "medium",
      question: "Suppose you evaluate 50 hyperparameter configurations on the validation set and choose the model with the highest validation accuracy (`98.4%`). Why does `98.4%` only *partly* measure true generalisation, even though the validation set was never backpropagated through?",
      options: [
        "PyTorch's `DataLoader` leaks gradient statistics from the validation set whenever `train_loader` and `val_loader` share the same normalisation constants.",
        "Validation sets are smaller than training sets, so their sample accuracy is always deterministically lower than true test-set generalisation performance.",
        "Selecting the best of 50 trials overfits the hyperparameter choice to validation-set noise, creating an optimistic bias that needs a held-out test set."
      ],
      answerIndex: 2,
      explanation: "Even without gradient updates on validation data, repeatedly evaluating 50 candidate configurations and picking the maximum selects hyperparameters that partially fit random quirks of that finite validation split (selection bias / indirect leakage). Consequently, validation accuracy becomes optimistically biased, and a completely untouched test set is required for an unbiased generalisation estimate. Option A is false (shared normalisation constants are not gradient leakage), and Option B is false (smaller size adds variance, not a deterministic downward bias).",
      sourceSection: "## 2. Parameters and hyperparameters of a network"
    },
    {
      id: "02-q09",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Rising Validation Loss With Flat Validation Accuracy",
      difficulty: "hard",
      question: "A 10-class MNIST FFN (`784 -> 200 -> 50 -> 200 -> 10` with `Mish` hidden activations and `nn.CrossEntropyLoss()`) is trained for 30 epochs. By epoch 30, training accuracy reaches `1.000` (loss `0.000`), validation accuracy stays flat at `0.982`, yet **validation loss rises from `0.081` to `0.125`**. What causes validation loss to climb while validation accuracy remains constant?",
      options: [
        "Because `Mish` saturates for large positive logits, the network stops updating weights on correctly classified digits and slowly drifts on mini-batch noise.",
        "Overfitting drives logits higher, making predictions increasingly overconfident on the ~1.8% misclassified validation samples where $-\\log p$ grows steeply.",
        "Validation accuracy staying constant at `0.982` proves generalisation is unchanged; the rising validation loss is solely caused by averaging over a smaller final validation batch."
      ],
      answerIndex: 1,
      explanation: "Once training accuracy hits 100%, continuing gradient descent pushes training logits further apart to drive training Cross-Entropy to `0.000`. On validation data, argmax predictions barely change (`0.982` accuracy), but the model assigns increasingly tiny probabilities $p$ to the true class on misclassified examples, causing $-\\log p$ (validation loss) to climb sharply—textbook high-variance overfitting. Option A is false (`Mish` is unbounded above), and Option C is false.",
      sourceSection: "## 4. Batch, mini-batch, and stochastic gradient descent"
    },
    {
      id: "02-q10",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Over-Regularisation & Bias-Variance Trade-off",
      difficulty: "hard",
      question: "Adding `weight_decay=0.01` to a 10-class MNIST FFN (`784 -> 200 -> 50 -> 200 -> 10`, `Mish` activations, `nn.CrossEntropyLoss()`) shrinks the train–val accuracy gap (`0.966` train vs `0.959` val, compared with `1.000` train vs `0.982` val unregularised), but peak validation accuracy drops from `0.982` to `0.966` (val loss `0.141`). What is the best diagnosis and next step?",
      options: [
        "The model is still overfitting because a `0.007` train–val gap remains; increase `weight_decay` to `0.1` until training and validation accuracies match exactly.",
        "Weight decay only slows optimisation without changing capacity; keep `weight_decay=0.01` and train for 100 more epochs to recover `0.982` validation accuracy.",
        "Over-regularisation: `weight_decay=0.01` shrinks weights too hard, raising bias more than variance drops; test a smaller penalty like `1e-4`."
      ],
      answerIndex: 2,
      explanation: "Both training accuracy (`1.000 -> 0.966`) and peak validation accuracy (`0.982 -> 0.966`) dropped noticeably, meaning the $L_2$ penalty suppressed necessary model capacity (higher bias / underfitting). Lowering `weight_decay` (e.g., `1e-4` or `1e-3`) targets the sweet spot of the bias–variance trade-off. Option A worsens underfitting, and Option B is false because $L_2$ shifts the objective's minimum itself, not just convergence speed.",
      sourceSection: "## 2. L2 regularisation on MNIST"
    },
    {
      id: "02-q11",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Initial Loss Sanity Checks (BCE & CE)",
      difficulty: "medium",
      question: "At epoch 0 of a balanced binary classifier (`Sigmoid` output, `BCELoss`), an untrained network with small random weights reports accuracy `0.50` and BCE loss `0.69`. For a balanced 10-class classifier trained with `nn.CrossEntropyLoss()`, what initial loss plays the analogous sanity-check role, and why?",
      options: [
        "Roughly $-\\ln(0.1) \\approx 2.30$, because unbiased random logits yield uniform post-Softmax probabilities $p_j \\approx 1/M$ (just as $-\\ln(0.5) \\approx 0.693$ for $M=2$).",
        "Roughly $0.90$, because random guessing on 10 balanced classes yields $10\\%$ accuracy and Cross-Entropy equals $1 - \\text{accuracy}$ at initialisation.",
        "Roughly $0.69$, because `nn.CrossEntropyLoss` normalises by $\\log(M)$ internally so every balanced classification problem starts at $\\ln(2)$."
      ],
      answerIndex: 0,
      explanation: "With small random weights, pre-activation logits are near zero, so `Sigmoid` outputs $p \\approx 0.5$ (BCE $\\approx -\\ln(0.5) \\approx 0.693$) and 10-class `Softmax` outputs $p_j \\approx 0.1$ (CE $\\approx -\\ln(0.1) \\approx 2.303$). Checking that epoch-0 loss is near $\\ln(M)$ confirms there are no scaling, target, or double-activation bugs. Options B and C are false.",
      sourceSection: "## 1. Half-moon classifier"
    },
    {
      id: "02-q12",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Label-Destroying Data Augmentation",
      difficulty: "medium",
      question: "A student adds random horizontal and vertical flips to MNIST training data to curb overfitting. The train–validation accuracy gap shrinks, yet **validation accuracy drops sharply**. What is the root cause?",
      options: [
        "Flattened FFNs are already invariant to horizontal and vertical reflections, so flipping images creates duplicate samples that reduce effective batch diversity.",
        "Augmentation must preserve labels: flipping digits turns `6` into `9` and mirrors digits (`3`, `5`), corrupting training labels.",
        "Applying geometric transforms inside the training loop changes the input tensor dtype to `uint8`, preventing gradients from flowing into the first linear layer."
      ],
      answerIndex: 1,
      explanation: "Data augmentation only improves generalisation when transformations preserve ground-truth class semantics (e.g., small rotations or translations on MNIST). Vertical and horizontal flips alter digit identity (`6` $\\leftrightarrow$ `9`, mirrored strokes), introducing mislabelled training data that degrades validation performance. Option A is false (FFNs are not reflection-invariant), and Option C is false.",
      sourceSection: "## 5. Bias and variance, and regularisers:"
    },
    {
      id: "02-q13",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Batch, Mini-Batch & Stochastic Gradient Descent",
      difficulty: "medium",
      question: "Training on a `54,000`-sample MNIST training split with `drop_last=False`, how many weight updates occur per epoch under Batch GD, pure SGD, and Mini-batch GD (`batch_size=64`), and how does `torch.optim.SGD` relate to them?",
      options: [
        "`1`, `54,000`, and `844` updates/epoch (`64 * 843 + 48`); `torch.optim.SGD` defines only the update rule, while `DataLoader`'s `batch_size` sets the GD regime.",
        "`1`, `54,000`, and `843` updates/epoch (incomplete tail batches are skipped); `torch.optim.SGD` forces pure SGD unless `momentum > 0` is explicitly enabled.",
        "`64`, `54,000`, and `844` updates/epoch (`54,000 / 64` rounded up); `torch.optim.SGD` can only run mini-batch GD and cannot perform full-batch gradient descent."
      ],
      answerIndex: 0,
      explanation: "Batch GD performs `1` update per epoch over all `54,000` samples; pure SGD performs `54,000` updates (1 per sample); mini-batch GD with `batch_size=64` and `drop_last=False` performs $\\lceil 54,000 / 64 \\rceil = 844$ updates (`843` full batches of `64` plus `1` final batch of `48`). `torch.optim.SGD` implements the parameter update rule $\\theta \\leftarrow \\theta - \\eta \\nabla_\\theta L$, so passing a full-dataset batch executes Batch GD and passing `batch_size=64` executes mini-batch GD. Option B wrongly drops the final batch and misstates `momentum`; Option C wrongly gives `64` updates for Batch GD and claims `torch.optim.SGD` cannot run full-batch GD.",
      sourceSection: "## 4. Batch, mini-batch, and stochastic gradient descent"
    },
    {
      id: "02-q14",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Binary Classifier Forward Pass & Target Alignment",
      difficulty: "medium",
      question: "In a 2D binary classification network, input tensor `X` has shape `(1000, 2)` and binary labels `y` have shape `(1000,)`. Trace:\n```python\na1 = torch.sigmoid(nn.Linear(2, 3)(X))\na2 = torch.sigmoid(nn.Linear(3, 5)(a1))\na3 = torch.sigmoid(nn.Linear(5, 1)(a2))\ny_col = y.unsqueeze(1)\n```\nWhat are the exact shapes of `a2`, `a3`, and `y_col`?",
      options: [
        "`a2`: `(1000, 3)`, `a3`: `(1000, 5)`, `y_col`: `(1, 1000)`",
        "`a2`: `(1000, 5)`, `a3`: `(1000,)`, `y_col`: `(1000, 1)`",
        "`a2`: `(1000, 5)`, `a3`: `(1000, 1)`, `y_col`: `(1000, 1)`"
      ],
      answerIndex: 2,
      explanation: "Each `nn.Linear(in, out)` transforms `(1000, in) -> (1000, out)` while `torch.sigmoid` preserves shape: `a1` is `(1000, 3)`, `a2` is `(1000, 5)`, and `a3` is `(1000, 1)`. Calling `y.unsqueeze(1)` inserts a trailing dimension of size `1`, aligning `y_col` to `(1000, 1)` so element-wise BCE with `a3` does not broadcast to `(1000, 1000)`. Option A shifts layers back and uses `unsqueeze(0)`; Option B wrongly squeezes `a3`.",
      sourceSection: "## 1. Half-moon classifier"
    },
    {
      id: "02-q15",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Wrong Softmax Dimension (dim=0 vs dim=1)",
      difficulty: "hard",
      question: "A classifier outputs `logits` of shape `(64, 10)` (64 samples, 10 classes). A student accidentally writes:\n```python\np = nn.Softmax(dim=0)(logits)\n```\nWhat is the shape of `p`, and what numerical invariant holds?",
      options: [
        "`p` still has shape `(64, 10)`, so no error is raised, but each class column sums to `1.0` across the 64 samples instead of each sample's 10 classes summing to `1.0`.",
        "`p` is transposed to shape `(10, 64)` because `Softmax(dim=0)` moves the normalised axis to the last dimension before computing exponentials.",
        "`p` collapses `dim=0` to shape `(10,)`, returning a single batch-averaged probability vector across the 10 classes."
      ],
      answerIndex: 0,
      explanation: "`nn.Softmax(dim=d)` is strictly shape-preserving (`(64, 10) -> (64, 10)`) and normalises slices along axis `d`. Passing `dim=0` normalises across the 64 batch samples for each of the 10 class columns (`p.sum(dim=0)` is all `1.0`s), creating a silent logic bug because no exception is thrown. Options B and C falsely assume `Softmax` changes tensor shape.",
      sourceSection: "## 2.1 Activation functions"
    },
    {
      id: "02-q16",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Mish FFN & CrossEntropyLoss Reduction Shapes",
      difficulty: "medium",
      question: "Given `X` of shape `(64, 1, 28, 28)` and integer labels `y` of shape `(64,)`, trace the 3-hidden-layer `Mish` FFN:\n```python\nh1 = F.mish(nn.Linear(784, 200)(X.view(-1, 784)))\nh2 = F.mish(nn.Linear(200, 50)(h1))\nh3 = F.mish(nn.Linear(50, 200)(h2))\nlogits = nn.Linear(200, 10)(h3)\nloss_mean = nn.CrossEntropyLoss()(logits, y)\nloss_none = nn.CrossEntropyLoss(reduction='none')(logits, y)\n```\nWhat are the shapes of `h2`, `loss_mean`, and `loss_none`?",
      options: [
        "`h2`: `(64, 200)`, `loss_mean`: `()`, `loss_none`: `(64, 10)`",
        "`h2`: `(64, 50)`, `loss_mean`: `()`, `loss_none`: `(64,)`",
        "`h2`: `(64, 50)`, `loss_mean`: `(1,)`, `loss_none`: `(64, 10)`"
      ],
      answerIndex: 1,
      explanation: "`h1` is `(64, 200)`, `h2` is `(64, 50)`, `h3` is `(64, 200)`, and `logits` is `(64, 10)`. `CrossEntropyLoss` computes one scalar loss per sample, so `reduction='none'` returns shape `(64,)` (not `(64, 10)`), and the default `reduction='mean'` averages those 64 values into a 0-D scalar tensor `()`. Option A mistakes `h2` for `h1` and assumes per-class losses; Option C assumes a 1-D `(1,)` scalar and per-class losses.",
      sourceSection: "## 4. Batch, mini-batch, and stochastic gradient descent"
    },
    {
      id: "02-q17",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "BatchNorm1d & Dropout Shapes in train() vs eval()",
      difficulty: "hard",
      question: "Consider the block below:\n```python\nblock = nn.Sequential(\n    nn.Linear(128, 64), nn.BatchNorm1d(64),\n    nn.ReLU(), nn.Dropout(p=0.5), nn.Linear(64, 10)\n)\n```\nYou pass `x_batch = torch.randn(32, 128)` and a single sample `x_one = torch.randn(1, 128)`. What happens in `block.train()` vs `block.eval()`?",
      options: [
        "In `train()`, `block(x_batch)` outputs `(32, 5)` because `Dropout(0.5)` halves features, while `block(x_one)` outputs `(1, 5)`.",
        "Both `block(x_batch)` and `block(x_one)` output `(32, 10)` and `(1, 10)` cleanly in both `train()` and `eval()` modes.",
        "`block(x_batch)` outputs `(32, 10)` in both modes, while `block(x_one)` raises a `ValueError` in `train()` (BatchNorm needs $>1$ sample) and outputs `(1, 10)` in `eval()`."
      ],
      answerIndex: 2,
      explanation: "`Dropout` zeroes entries without altering shapes, so `block(x_batch)` is always `(32, 10)`. However, in `train()` mode, `nn.BatchNorm1d` requires at least 2 samples per batch to estimate channel variance—passing `(1, 128)` raises `ValueError: Expected more than 1 value per channel when training`. In `eval()` mode, `BatchNorm1d` uses stored running statistics and cleanly outputs `(1, 10)`. Option A confuses zeroing with shrinking; Option B misses the batch-size-1 `BatchNorm1d` failure.",
      sourceSection: "## 5. Bias and variance, and regularisers:"
    },
    {
      id: "02-q18",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Broadcasting Trap & Loss Target Shapes",
      difficulty: "hard",
      question: "In a binary classifier (`batch_size=1000`), `probs` has shape `(1000, 1)` and binary targets `y` have shape `(1000,)`. What happens when evaluating `diff = y - probs`, and how do `CrossEntropyLoss` and `BCELoss` differ in target expectations?",
      options: [
        "`diff` raises a `RuntimeError` because `(1000,)` and `(1000, 1)` cannot subtract; both `CrossEntropyLoss` and `BCELoss` expect 1D `torch.long` targets.",
        "`diff` silently broadcasts to `(1000, 1000)`, corrupting loss/gradients; `CrossEntropyLoss` expects 1D `torch.long` `(B,)` whereas `BCELoss` expects `float32` matching `probs` `(B, 1)`.",
        "`diff` silently squeezes to `(1000,)`, which is numerically safe; `CrossEntropyLoss` expects one-hot `float32` `(B, C)` whereas `BCELoss` expects 1D `torch.long` `(B,)`."
      ],
      answerIndex: 1,
      explanation: "By NumPy/PyTorch broadcasting rules, `(1000,)` and `(1000, 1)` silently expand to `(1000, 1000)`, computing all $10^6$ pairwise differences instead of 1,000 matched errors (fix via `y.unsqueeze(1)` or `probs.squeeze(1)`). Furthermore, `nn.CrossEntropyLoss(logits, y)` expects 1D integer class indices `torch.long` of shape `(B,)` (for `logits` `(B, C)`), whereas `nn.BCELoss(probs, y)` expects floating-point `torch.float32` targets matching `probs`'s exact shape `(B, 1)`. Option A misses silent broadcasting and conflates loss dtypes; Option C falsely claims broadcasting squeezes safely and reverses the target formats.",
      sourceSection: "## 2.2 Loss functions"
    },
    {
      id: "02-q19",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "3-Hidden-Layer Mish FFN Parameters (bias=False)",
      difficulty: "medium",
      question: "How many trainable parameters does a feed-forward network with architecture `784 -> 200 -> 50 -> 200 -> 10` (`nn.Linear` with `bias=False` on every layer and `nn.Mish()` hidden activations) contain?",
      options: [
        "`178,800`",
        "`179,260`",
        "`168,800`"
      ],
      answerIndex: 0,
      explanation: "With `bias=False` and parameter-free `Mish` activations:\n- `784 -> 200`: $784 \\times 200 = 156,800$\n- `200 -> 50`: $200 \\times 50 = 10,000$\n- `50 -> 200`: $50 \\times 200 = 10,000$\n- `200 -> 10`: $200 \\times 10 = 2,000$\nTotal = $156,800 + 10,000 + 10,000 + 2,000 = 178,800$. Option B (`179,260`) erroneously adds $200 + 50 + 200 + 10 = 460$ biases despite `bias=False`; Option C (`168,800`) drops one of the `10,000`-parameter hidden layers.",
      sourceSection: "## 4. Batch, mini-batch, and stochastic gradient descent"
    },
    {
      id: "02-q20",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "Mixed Linear, BatchNorm1d & Dropout Parameters",
      difficulty: "hard",
      question: "Compute the exact number of **trainable** parameters in the network below (`nn.BatchNorm1d(C)` has `2 * C` trainable affine parameters $\\gamma, \\beta$, plus `2 * C` non-trainable running statistics; `Mish` and `Dropout` have `0`):\n```python\nnn.Sequential(\n    nn.Linear(2, 16, bias=False),\n    nn.BatchNorm1d(16),\n    nn.Mish(),\n    nn.Dropout(p=0.2),\n    nn.Linear(16, 8, bias=True),\n    nn.BatchNorm1d(8),\n    nn.Mish(),\n    nn.Linear(8, 1, bias=True)\n)\n```",
      options: [
        "`273`",
        "`225`",
        "`177`"
      ],
      answerIndex: 1,
      explanation: "Summing only trainable parameters:\n- `Linear(2, 16, bias=False)`: $2 \\times 16 = 32$\n- `BatchNorm1d(16)`: $2 \\times 16 = 32$ ($\\gamma, \\beta$)\n- `Linear(16, 8, bias=True)`: $16 \\times 8 + 8 = 136$\n- `BatchNorm1d(8)`: $2 \\times 8 = 16$ ($\\gamma, \\beta$)\n- `Linear(8, 1, bias=True)`: $8 \\times 1 + 1 = 9$\nTotal = $32 + 32 + 136 + 16 + 9 = 225$. Option A (`273`) wrongly counts BatchNorm's $32 + 16 = 48$ non-trainable running mean/var buffers as trainable; Option C (`177`) forgets BatchNorm's $48$ trainable $\\gamma, \\beta$ parameters.",
      sourceSection: "## 5. Bias and variance, and regularisers:"
    },
    {
      id: "02-q21",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "Mixed bias=True/False MNIST FFN",
      difficulty: "medium",
      question: "A 10-class MNIST feed-forward network with architecture `784 -> 200 -> 50 -> 200 -> 10` uses `bias=True` on all three hidden `nn.Linear` layers and `bias=False` on the final output layer (`200 -> 10`), with `Mish` activations. How many trainable parameters does it have?",
      options: [
        "`178,800`",
        "`179,260`",
        "`179,250`"
      ],
      answerIndex: 2,
      explanation: "Weights across the four layers sum to $784(200) + 200(50) + 50(200) + 200(10) = 178,800$. Only the three hidden layers have biases ($200 + 50 + 200 = 450$), since the output layer has `bias=False`. Total = $178,800 + 450 = 179,250$. Option A (`178,800`) omits all biases; Option B (`179,260`) mistakenly includes the 10 output biases.",
      sourceSection: "## 2. L2 regularisation on MNIST"
    },
    {
      id: "02-q22",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "Binary FFN With & Without BatchNorm1d",
      difficulty: "hard",
      question: "Consider a binary classification FFN with `nn.Linear` layers `2 -> 3 -> 5 -> 1` (`fc1, fc2, fc3`, all `bias=True`). If we insert `nn.BatchNorm1d(3)` after `fc1` and `nn.BatchNorm1d(5)` after `fc2` (each `BatchNorm1d(C)` has `2 * C` trainable affine parameters $\\gamma, \\beta$) while setting `bias=False` on `fc1` and `fc2` (keeping `bias=True` on `fc3`), what are the original and modified trainable parameter counts, and why is `bias=False` used before `BatchNorm1d`?",
      options: [
        "`35` original and `51` modified; `bias=False` is required only because `BatchNorm1d` raises a `RuntimeError` if the preceding linear layer has a bias term.",
        "`27` original and `43` modified; `bias=False` prevents `BatchNorm1d` from dividing by zero when computing mini-batch standard deviation during training.",
        "`35` original and `43` modified; `BatchNorm1d` subtracts the batch mean, cancelling the linear bias and replacing it with learnable $\\beta$."
      ],
      answerIndex: 2,
      explanation: "Original (`bias=True` on all 3 layers): $3(2 + 1) + 5(3 + 1) + 1(5 + 1) = 9 + 20 + 6 = 35$. Modified (`fc1, fc2` `bias=False`, plus `BatchNorm1d(3)` = `6` and `BatchNorm1d(5)` = `10`): $6 + 6 + 15 + 10 + 6 = 43$. Setting `bias=False` immediately before `BatchNorm1d` is standard because mean-subtraction cancels any constant additive shift from the linear layer, making that bias redundant with BatchNorm's own shift $\\beta$. Option A adds the 8 cancelled biases (`43 + 8 = 51`) and invents a `RuntimeError`; Option B omits all biases in the original count (`27`) and misstates why `bias=False` is used.",
      sourceSection: "## 1. Half-moon classifier"
    },
    {
      id: "02-q23",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Double Softmax Before CrossEntropyLoss",
      difficulty: "medium",
      question: "A 10-class classifier defines `forward` and `criterion` as:\n```python\ndef forward(self, x):\n    return torch.softmax(self.fc2(F.relu(self.fc1(x))), dim=1)\n\ncriterion = nn.CrossEntropyLoss()\n```\nWhat goes wrong during training and how should it be fixed?",
      options: [
        "`CrossEntropyLoss` already applies `LogSoftmax` internally, so passing Softmax probabilities compresses logits to $[0, 1]$ and weakens gradients; return raw logits instead.",
        "`CrossEntropyLoss` expects log-probabilities in $(-\\infty, 0]$ rather than raw logits, so `torch.softmax` should be replaced with `F.log_softmax` while keeping `CrossEntropyLoss`.",
        "Applying `torch.softmax` before `CrossEntropyLoss` raises a `RuntimeError` during `loss.backward()` because Softmax outputs sum to `1.0` and have a singular Jacobian."
      ],
      answerIndex: 0,
      explanation: "`nn.CrossEntropyLoss` expects raw unnormalised logits because it internally applies `LogSoftmax` + `NLLLoss`. Feeding `[0, 1]` probabilities double-normalises the outputs, bounding post-Softmax confidence and slowing/stalling training. Return raw logits (or pair `F.log_softmax(..., dim=1)` with `nn.NLLLoss()`). Option B is wrong (`F.log_softmax` goes with `NLLLoss`, NOT `CrossEntropyLoss`), and Option C is false (no error is raised; the bug is silent).",
      sourceSection: "## 2.2 Loss functions"
    },
    {
      id: "02-q24",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "IEEE-754 NaN in Manual BCE Loss",
      difficulty: "hard",
      question: "For a binary classifier whose final layer outputs `Sigmoid` probabilities `a3`, a student implements Binary Cross-Entropy manually:\n```python\ndef bce_loss(a3, y):\n    return -(y * a3.log() + (1 - y) * (1 - a3).log()).mean()\n```\nWith a high learning rate, `bce_loss` suddenly becomes `NaN` even on a correctly classified sample (`y = 1.0`, `a3 = 1.0`). Why?",
      options: [
        "Under a high learning rate, `Sigmoid` outputs slightly exceed `1.0` in `float32`, causing `(1 - a3)` to become negative so `.log()` returns `NaN`.",
        "When `a3` rounds to `1.0`, `(1 - a3).log()` is `-inf`, so `(1 - y) * (-inf) = 0.0 * (-inf)` evaluates to `NaN` in IEEE-754.",
        "PyTorch's `.log()` computes natural logarithms only for tensors with `requires_grad=False`, overflowing to `NaN` when called inside an autograd graph."
      ],
      answerIndex: 1,
      explanation: "Even when `y = 1.0` and the prediction `a3` saturates to `1.0` in `float32`, PyTorch still evaluates the unused branch `(1 - y) * (1 - a3).log() = 0.0 * log(0.0) = 0.0 * (-inf) = NaN` in IEEE-754 floating-point arithmetic, which then contaminates `.mean()` and all gradients. Fix by clamping `a3` to `[eps, 1 - eps]` or using `nn.BCEWithLogitsLoss`. Option A is false (`Sigmoid` never exceeds `1.0`), and Option C is false.",
      sourceSection: "## 1. Half-moon classifier"
    },
    {
      id: "02-q25",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Missing model.eval() Inside torch.no_grad()",
      difficulty: "hard",
      question: "A trained network containing `nn.Dropout(p=0.5)` and `nn.BatchNorm1d(200)` is evaluated with:\n```python\nwith torch.no_grad():\n    for X, y in val_loader:\n        preds = model(X).argmax(dim=1)\n```\nThe student omitted `model.eval()`. What actually happens?",
      options: [
        "PyTorch raises a `RuntimeError` because `BatchNorm1d` attempts to update its running statistics in-place while autograd is disabled by `torch.no_grad()`.",
        "Validation runs accurately because `torch.no_grad()` automatically freezes `BatchNorm1d` running statistics and disables `Dropout` inside the context block.",
        "It runs silently, but `Dropout` keeps randomly zeroing 50% of units and `BatchNorm1d` normalises with validation batch stats while mutating its running mean/variance."
      ],
      answerIndex: 2,
      explanation: "`torch.no_grad()` disables autograd graph recording only; it does **not** toggle `model.training`. Without `model.eval()`, `Dropout` stays active (degrading and randomising validation predictions) and `BatchNorm1d` uses current validation batch statistics AND updates its running buffers (leaking validation stats into the model). Option A is false (running-stat updates are not autograd operations and do not error), and Option B is a classic misconception.",
      sourceSection: "## 5. Bias and variance, and regularisers:"
    },
    {
      id: "02-q26",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Test-Set Leakage in Hyperparameter Tuning",
      difficulty: "medium",
      question: "Inspect the hyperparameter search loop below:\n```python\nbest_acc, best_wd = 0.0, None\nfor wd in [0.0, 1e-4, 1e-3, 1e-2]:\n    model = train_model(train_loader, weight_decay=wd)\n    acc = evaluate(model, test_loader)\n    if acc > best_acc:\n        best_acc, best_wd = acc, wd\n```\nWhat is the methodological bug, and how should it be corrected?",
      options: [
        "Calling `train_model` inside a loop reuses weights from previous `wd` runs; reset the random seed before each iteration while keeping `test_loader`.",
        "Tuning `wd` on `test_loader` causes test-set leakage and biases `best_acc` optimistically upward; select `best_wd` on `val_loader` and run `test_loader` once at the end.",
        "Evaluating only four `weight_decay` values biases the search; expand the grid to 50 values on `test_loader` so `best_acc` becomes statistically unbiased."
      ],
      answerIndex: 1,
      explanation: "Using `test_loader` to select `best_wd` turns the test set into a validation set (test-set leakage): choosing the maximum accuracy over multiple candidates fits the hyperparameter choice to the test set's quirks, making `best_acc` optimistically biased. The corrected workflow tunes `wd` on a separate `val_loader` and evaluates the single final chosen model on `test_loader` exactly once at the end. Option A misses the leakage entirely (`train_model` trains fresh models), and Option C worsens test-set overfitting by searching over 50 candidates on `test_loader`.",
      sourceSection: "## 2. Parameters and hyperparameters of a network"
    }
  ]
});

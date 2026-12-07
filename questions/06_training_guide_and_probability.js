window.QUIZ_BANK = window.QUIZ_BANK || [];
window.QUIZ_BANK.push({
  moduleId: "06",
  moduleTitle: "06 - Training Guide & Probability for DL",
  sourceFiles: [
    "notes_md/Day05-Training_guide.md",
    "notes_md/Day06-Probability.md"
  ],
  questions: [
    {
      id: "06-q01",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Generative Model Family Trade-Offs",
      difficulty: "medium",
      question: "Comparing Variational Autoencoders (VAEs), Generative Adversarial Networks (GANs), and Diffusion Models, which statement accurately pairs a generative model family with its core trade-off?",
      options: [
        "Diffusion Models achieve sharp samples, stable training, and lower mode collapse at the cost of slow multi-step iterative sampling at inference time.",
        "Variational Autoencoders (VAEs) achieve the sharpest samples and strongest mode coverage, at the cost of unstable adversarial min-max training dynamics.",
        "Generative Adversarial Networks (GANs) provide an explicit, smooth latent likelihood and stable convergence, at the cost of slow multi-step decoding."
      ],
      answerIndex: 0,
      explanation: "Diffusion models deliver sharp samples, stable likelihood-based training, and strong mode coverage, but require many sequential denoising passes during generation. Option B mischaracterises VAEs (which train stably and sample in one shot, but tend to produce blurrier outputs due to pixel-wise MSE + KL); Option C mischaracterises GANs (which generate sharp samples in one shot, but lack an explicit likelihood and suffer from adversarial instability and mode collapse).",
      sourceSection: "## 1. Overview of contents covered"
    },
    {
      id: "06-q02",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Sequential Architecture Trade-Offs",
      difficulty: "medium",
      question: "How do **Transformers** fundamentally differ from **RNNs** and **LSTMs** in modelling sequential data, and what is the primary trade-off of adopting a Transformer?",
      options: [
        "Transformers process tokens strictly sequentially using gating cells to prevent vanishing gradients, trading slower training throughput for drastically fewer parameters than LSTMs.",
        "Transformers process all sequence positions in parallel and model long-range dependencies directly, at the cost of higher parameter counts and data needs.",
        "Transformers eliminate long-range vanishing gradients by truncating sequences to fixed local windows, trading global context for linear memory complexity in sequence length."
      ],
      answerIndex: 1,
      explanation: "RNNs suffer from vanishing gradients over long horizons, and while LSTMs mitigate this with gated cell states, they must still process time steps sequentially. Transformers attend directly across all positions in parallel during training, capturing complex long-range relationships—at the cost of higher parameter counts and larger training data needs. Option A describes LSTMs, not Transformers; Option C describes local sliding-window models rather than full self-attention.",
      sourceSection: "## 1. Overview of contents covered"
    },
    {
      id: "06-q03",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Discriminative vs Generative Modelling",
      difficulty: "medium",
      question: "From a probabilistic perspective, why can a standard **discriminative classifier** achieve 99% accuracy on MNIST yet still be unable to synthesise new digit images or reliably flag out-of-distribution inputs?",
      options: [
        "Because discriminative classifiers model only the marginal prior $P(y)$ over class labels and discard all input pixel features $x$ after the first convolutional bottleneck.",
        "Because discriminative classifiers estimate the full data density $p(x)$ only for discrete Bernoulli pixels, which cannot be sampled continuously during inference.",
        "Because discriminative classifiers model only $P(y \\mid x)$, whereas synthesising new images requires learning the data distribution $p(x)$."
      ],
      answerIndex: 2,
      explanation: "Discriminative models focus exclusively on estimating $P(y \\mid x)$—separating classes along decision boundaries without modelling how inputs $x$ themselves are distributed. Deep generative models instead estimate $p(x)$ (or $p(x, y)$), enabling both sampling of new instances and density-based reasoning. Option A ignores $x$ conditioning; Option B falsely claims discriminative models estimate $p(x)$.",
      sourceSection: "## 1. Why do we care about probability?"
    },
    {
      id: "06-q04",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "i.i.d. Assumption & Log-Likelihood",
      difficulty: "medium",
      question: "Under the i.i.d. assumption over $N$ observations $X = \\{x^{(1)}, \\dots, x^{(N)}\\}$, why does Maximum Likelihood Estimation (MLE) maximise $\\sum_{i=1}^N \\log p_\\theta(x^{(i)})$ instead of $\\prod_{i=1}^N p_\\theta(x^{(i)})$?",
      options: [
        "Because $\\log(\\cdot)$ is strictly monotonic (preserving the exact $\\theta^*$) while turning underflowing products of small probabilities into stable sums.",
        "Because the product $\\prod_{i=1}^N p_\\theta(x^{(i)})$ is non-differentiable with respect to $\\theta$, whereas taking the logarithm makes every probability density smoothly differentiable.",
        "Because taking the logarithm down-weights extreme outliers by shifting the optimal parameter $\\theta^*$ toward the median of the data distribution rather than the sample mean."
      ],
      answerIndex: 0,
      explanation: "With i.i.d. samples, $P(X \\mid \\theta) = \\prod_{i=1}^N p_\\theta(x^{(i)})$. Multiplying thousands of small probabilities rapidly underflows floating-point precision to `0.0`. Since $\\log$ is strictly increasing, $\\arg\\max_\\theta \\prod p_\\theta(x^{(i)}) = \\arg\\max_\\theta \\sum \\log p_\\theta(x^{(i)})$, preserving the exact optimum while yielding numerically stable sums and simple additive gradients. Option B is false (products are differentiable, just unstable); Option C is false (monotonic transformations never shift the argmax).",
      sourceSection: "## 3. Maximum Likelihood Estimation"
    },
    {
      id: "06-q05",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "MAP vs MLE & Prior Regularisation",
      difficulty: "hard",
      question: "How does **Maximum A Posteriori (MAP)** estimation relate to **Maximum Likelihood Estimation (MLE)**, and what happens to the influence of the parameter prior $P(\\theta)$ in the objective $\\log P(X \\mid \\theta) + \\log P(\\theta)$ as dataset size $N \\to \\infty$?",
      options: [
        "MAP maximises $P(X \\mid \\theta)$ with a uniform constraint on $X$, and as $N \\to \\infty$ the log-prior term grows linearly with $N$ so it permanently dominates the data likelihood.",
        "MAP maximises the posterior $P(\\theta \\mid X) \\propto P(X \\mid \\theta)P(\\theta)$ (adding a regularising log-prior such as L2 for a Gaussian prior), and as $N \\to \\infty$ the data log-likelihood dominates so MAP converges to MLE.",
        "MAP minimises the prior $P(\\theta)$ alone while MLE maximises the posterior $P(\\theta \\mid X)$, so the two estimators only coincide when $N = 1$ and diverge as $N \\to \\infty$."
      ],
      answerIndex: 1,
      explanation: "By Bayes' rule, $\\arg\\max_\\theta P(\\theta \\mid X) = \\arg\\max_\\theta [\\sum_{i=1}^N \\log p(x^{(i)} \\mid \\theta) + \\log P(\\theta)]$. The log-prior acts as a regulariser (e.g., a zero-mean Gaussian prior $\\theta \\sim \\mathcal{N}(0, \\tau^2 I)$ yields an $L_2$ weight-decay penalty). Because the data log-likelihood sums over $N$ samples while $\\log P(\\theta)$ is independent of $N$, the data term dominates as $N \\to \\infty$ and MAP approaches MLE. Options A and C invert the definitions and asymptotic scaling.",
      sourceSection: "## 3. Maximum Likelihood Estimation"
    },
    {
      id: "06-q06",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "MSE as Gaussian MLE & BCE as Bernoulli MLE",
      difficulty: "hard",
      question: "Under Maximum Likelihood Estimation (MLE) for i.i.d. supervised data $\\{(x^{(i)}, y^{(i)})\\}_{i=1}^N$, which pair of conditional likelihood assumptions yields **Mean Squared Error (MSE)** and **Binary Cross-Entropy (BCE)** as equivalent negative log-likelihood objectives?",
      options: [
        "MSE follows from i.i.d. Gaussian noise $y^{(i)} \\sim \\mathcal{N}(f_\\theta(x^{(i)}), \\sigma^2)$ with fixed $\\sigma^2$, and BCE follows from a Bernoulli likelihood $p_i^{y^{(i)}}(1-p_i)^{1-y^{(i)}}$.",
        "MSE follows from a Laplace noise model $y^{(i)} \\sim \\text{Laplace}(f_\\theta(x^{(i)}), b)$ with fixed $b$, and BCE follows from a Gaussian likelihood whose variance is clamped to `[0, 1]`.",
        "MSE follows from a Bernoulli likelihood over continuous targets $y^{(i)} \\in \\mathbb{R}$, and BCE follows from a Gaussian likelihood after applying `LogSoftmax` to the predicted variance."
      ],
      answerIndex: 0,
      explanation: "With $y^{(i)} \\mid x^{(i)} \\sim \\mathcal{N}(f_\\theta(x^{(i)}), \\sigma^2)$, the negative log-likelihood is $\\frac{N}{2}\\log(2\\pi\\sigma^2) + \\frac{1}{2\\sigma^2}\\sum_{i=1}^N (y^{(i)} - f_\\theta(x^{(i)}))^2$; dropping constants w.r.t. $\\theta$ leaves MSE. With a Bernoulli PMF $p_i^{y^{(i)}}(1-p_i)^{1-y^{(i)}}$, the NLL is $-\\sum_{i=1}^N [y^{(i)}\\log p_i + (1 - y^{(i)})\\log(1 - p_i)]$, which is exact BCE. Option B is false (Laplace noise leads to $L_1$/MAE, not MSE, and BCE is Bernoulli, not Gaussian); Option C swaps and misstates both likelihoods.",
      sourceSection: "## 3. Maximum Likelihood Estimation"
    },
    {
      id: "06-q07",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "KL Divergence Asymmetry & Forward vs Reverse Behaviour",
      difficulty: "hard",
      question: "Why is the Kullback–Leibler divergence $D_{KL}(p \\Vert{} q)$ **not** a true mathematical distance metric, and how do forward KL $D_{KL}(p_d \\Vert{} p_\\theta)$ and reverse KL $D_{KL}(p_\\theta \\Vert{} p_d)$ behave differently when fitting a unimodal $p_\\theta$ to a bimodal $p_d$?",
      options: [
        "It violates non-negativity ($D_{KL}$ can be negative when $p_\\theta$ has higher entropy than $p_d$); forward KL collapses onto one mode while reverse KL averages across both modes.",
        "It satisfies symmetry ($D_{KL}(p \\Vert{} q) = D_{KL}(q \\Vert{} p)$) but violates $D_{KL}(p \\Vert{} p) = 0$ for continuous densities; both directions place $p_\\theta$ strictly on the taller mode.",
        "It is non-negative and zero iff $p = q$, but **asymmetric** ($D_{KL}(p \\Vert{} q) \\neq D_{KL}(q \\Vert{} p)$); forward KL is mass-covering (stretches over both modes) whereas reverse KL is mode-seeking (locks onto one mode)."
      ],
      answerIndex: 2,
      explanation: "By Gibbs' inequality, $D_{KL}(p \\Vert{} q) \\ge 0$ with equality iff $p = q$, yet $D_{KL}(p \\Vert{} q) \\neq D_{KL}(q \\Vert{} p)$ in general, violating metric symmetry. Forward KL $\\mathbb{E}_{p_d}[\\log(p_d / p_\\theta)]$ incurs infinite penalty if $p_\\theta(x) \\to 0$ where $p_d(x) > 0$, forcing $p_\\theta$ to cover all modes (mean-seeking). Reverse KL $\\mathbb{E}_{p_\\theta}[\\log(p_\\theta / p_d)]$ penalises placing mass where $p_d(x) \\approx 0$, forcing $p_\\theta$ to concentrate on a single mode (mode-seeking). Options A and B violate Gibbs' inequality and swap the two behaviours.",
      sourceSection: "## 4. Comparison of probability density functions"
    },
    {
      id: "06-q08",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Equivalence of Forward KL Minimisation and MLE",
      difficulty: "hard",
      question: "Why is minimising the forward KL divergence $D_{KL}(p_d \\Vert{} p_\\theta)$ between the true data distribution $p_d$ and a model $p_\\theta$ with respect to $\\theta$ mathematically equivalent to **Maximum Likelihood Estimation (MLE)**?",
      options: [
        "Expanding $D_{KL}(p_d \\Vert{} p_\\theta) = \\mathbb{E}_{p_d}[\\log p_d(x)] - \\mathbb{E}_{p_d}[\\log p_\\theta(x)]$, the first term (negative data entropy) is constant w.r.t. $\\theta$, leaving $\\min_\\theta (-\\mathbb{E}_{p_d}[\\log p_\\theta(x)])$.",
        "Expanding $D_{KL}(p_d \\Vert{} p_\\theta)$ causes the model entropy term $\\mathbb{E}_{p_\\theta}[\\log p_\\theta(x)]$ to cancel out identically, leaving the empirical sample variance of $p_d(x)$.",
        "Because minimising $D_{KL}(p_d \\Vert{} p_\\theta)$ forces the gradient $\\nabla_\\theta p_d(x) = 0$, which automatically sets the data entropy $\\mathbb{E}_{p_d}[\\log p_d(x)]$ equal to zero."
      ],
      answerIndex: 0,
      explanation: "By definition, $D_{KL}(p_d \\Vert{} p_\\theta) = \\int p_d(x)\\log p_d(x)\\,dx - \\int p_d(x)\\log p_\\theta(x)\\,dx$. The first integral depends solely on the fixed data distribution $p_d$ and has zero gradient w.r.t. $\\theta$. Minimising the remaining cross-entropy term $-\\mathbb{E}_{p_d}[\\log p_\\theta(x)]$ (approximated via Monte Carlo over training samples) is identical to maximising the log-likelihood (MLE). Option B confuses forward KL with reverse KL; Option C wrongly assumes $p_d$ depends on $\\theta$.",
      sourceSection: "## 4. Comparison of probability density functions"
    },
    {
      id: "06-q09",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Single-Batch Overfit Sanity Check",
      difficulty: "medium",
      question: "As a debugging sanity check, you attempt to train a newly implemented neural network on **one single mini-batch** of 16 examples for 200 gradient steps, but the training loss stays flat near random-chance level. What is the correct immediate diagnosis?",
      options: [
        "The model is suffering from high variance due to the tiny 16-sample dataset; you should add `Dropout(0.5)` and weight decay before running on the full training set.",
        "There is almost certainly a silent bug in the model, loss wiring, labels, or optimisation loop; debug and pass this sanity check before scaling up.",
        "This is expected when using `Adam`, because adaptive second-moment estimates require at least several thousand distinct mini-batches before weights begin moving."
      ],
      answerIndex: 1,
      explanation: "Any healthy neural network with reasonable capacity should effortlessly memorise (overfit) a single mini-batch to near-zero loss. Failure to overfit one batch signals a pipeline bug (e.g., wrong loss/activation pairing, detached tensor, mismatched target shapes, missing `zero_grad()`, or broken LR). Option A adds regularisation to a broken/underfitting loop; Option C is false (`Adam` updates on step 1 with bias correction).",
      sourceSection: "## 2. A design and training guide"
    },
    {
      id: "06-q10",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Diagnosing Underfitting & Scaling Capacity",
      difficulty: "medium",
      question: "A neural network exhibits both high training loss and high validation loss (clear underfitting) even after tuning the learning rate and training for more epochs. Which intervention is generally the **most effective** next step?",
      options: [
        "Increase the mini-batch size from `64` to `4096` so each gradient update has lower variance and can descend cleanly into deeper loss minima.",
        "Enable `Dropout(0.3)` and stronger data augmentation so the network is forced to extract more generalisable features from the training set.",
        "Increase capacity by **adding more layers** (depth), which generally outperforms widening existing layers with extra neurons or channels."
      ],
      answerIndex: 2,
      explanation: "Once epochs and learning rate are ruled out, resolving underfitting requires greater model capacity—and in deep learning practice, **adding layers beats adding neurons/channels** because deeper networks compose hierarchical representations more efficiently. Option A does not add capacity (and huge batch sizes can destabilise training); Option B adds regularisation, which worsens underfitting.",
      sourceSection: "## 2. A design and training guide"
    },
    {
      id: "06-q11",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "LR Finder, Batch Size & Oscillating Curves",
      difficulty: "hard",
      question: "When bootstrapping a new neural network with Adam, what is standard best practice for selecting an initial learning rate and diagnosing an **erratic, oscillating** training loss curve?",
      options: [
        "Sweep LR from `1e-6` (×10) until divergence and pick the last stable value; if erratic, lower LR, tune batch size, or regularise—one change at a time.",
        "Fix Adam's learning rate at `1e-1` and increase batch size up to `8192` on the validation set until oscillations vanish, while simultaneously toggling Dropout and BatchNorm.",
        "Start at `lr=1.0` and halve it whenever validation accuracy drops, keeping `batch_size=1` throughout so every sample provides an unbiased single-step gradient."
      ],
      answerIndex: 0,
      explanation: "Standard practice is bootstrapping with Adam and a coarse `1e-6` ×10 LR sweep until divergence, selecting the last stable value. Batch sizes in `32–512` mainly govern training speed (whereas huge batches can destabilise optimisation), and when curves oscillate you should lower LR, adjust batch size, or add regularisation—strictly testing **one change at a time** to isolate causality. Options B and C violate these principles.",
      sourceSection: "## 2. A design and training guide"
    },
    {
      id: "06-q12",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Overfitting Workflow & Per-Layer Gradient Norms",
      difficulty: "hard",
      question: "In systematic deep learning debugging, why is it recommended to **overfit first, then regularise**, and what does plotting per-layer gradient norms (`p.grad.norm()`) reveal if earlier layers decay exponentially toward `0`?",
      options: [
        "Overfitting first proves regularisation is unnecessary on the full dataset, and decaying early-layer norms indicate exploding gradients fixed by raising the learning rate.",
        "Overfitting first verifies a bug-free pipeline and sufficient capacity before adding regularisers, and decaying early-layer norms diagnose vanishing gradients (fixed via ReLU, norm layers, or skips).",
        "Overfitting first minimises validation variance before training begins, and decaying early-layer norms indicate healthy convergence where early filters have reached their global optimum."
      ],
      answerIndex: 1,
      explanation: "Overfitting first proves both that the training loop is bug-free and that the model has enough capacity for the task; only then should you apply regularisers (Dropout, BatchNorm/LayerNorm, data augmentation, weight decay, early stopping). Plotting per-layer `p.grad.norm()` exposes **vanishing gradients** when norms shrink exponentially toward `0` in earlier layers (addressed with ReLU-family activations, normalisation layers, or residual skips) versus **exploding gradients** when norms blow up or turn `NaN` (addressed with gradient clipping). Options A and C misinterpret both the workflow and the gradient diagnostic.",
      sourceSection: "## 2. A design and training guide"
    },
    {
      id: "06-q13",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Continuous PDF Values > 1 & Negative NLL",
      difficulty: "medium",
      question: "While evaluating a continuous Gaussian model $\\mathcal{N}(0, \\sigma^2)$ with $\\sigma = 0.1$, a student sees $p(0) \\approx 3.99$ and a **negative** NLL ($-\\log p(0) \\approx -1.38$), and assumes the loss code is broken because \"probabilities cannot exceed 1\". What is the correct explanation?",
      options: [
        "The code is indeed broken: PyTorch's `Normal.log_prob` drops the $\\frac{1}{\\sqrt{2\\pi\\sigma^2}}$ normaliser, causing the density to exceed 1 whenever $\\sigma < 1$.",
        "There is no bug: for a continuous variable, $p(x)$ is a **probability density** (PDF) that can exceed 1 (making $-\\log p(x) < 0$) as long as $p(x) \\ge 0$ and $\\int_{-\\infty}^{\\infty} p(x)\\,dx = 1$.",
        "There is no bug only under a Bayesian prior; under Frequentist MLE, continuous PDFs are strictly bounded inside $[0, 1]$ so NLL must always remain non-negative."
      ],
      answerIndex: 1,
      explanation: "Discrete PMFs output exact event probabilities in $[0, 1]$, so discrete NLL is always $\\ge 0$. Continuous PDFs output probability *density* per unit length: when $\\sigma = 0.1$, the peak height is $\\frac{1}{\\sqrt{2\\pi}(0.1)} \\approx 3.99 > 1$ while the total integral remains $1$, so $\\log p(0) > 0$ and $-\\log p(0) < 0$ is completely valid. Options A and C confuse continuous PDFs with discrete PMFs.",
      sourceSection: "## 2. Probability basics"
    },
    {
      id: "06-q14",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Sequential CNN (Video) Tensor Shape Trace",
      difficulty: "medium",
      question: "A batch of video clips `v` has the standard Sequential CNN shape `(B, L, C, H, W) = (32, 10, 3, 64, 64)`. To apply a 2D convolution to every frame independently, a developer writes:\n```python\nB, L, C, H, W = v.shape\nx = v.view(B * L, C, H, W)\nh = nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1)(x)\nout = h.view(B, L, 16, h.shape[2], h.shape[3])\n```\nWhat are the exact shapes of `x` and `out`?",
      options: [
        "`x`: `(320, 3, 64, 64)`, `out`: `(32, 10, 16, 64, 64)`",
        "`x`: `(32, 30, 64, 64)`, `out`: `(32, 10, 16, 32, 32)`",
        "`x`: `(320, 3, 64, 64)`, `out`: `(32, 10, 16, 32, 32)`"
      ],
      answerIndex: 2,
      explanation: "Flattening batch and time gives `x` of shape `(32 * 10, 3, 64, 64) = (320, 3, 64, 64)`. Applying `Conv2d(3, 16, k=3, s=2, p=1)` yields:\n$$H_{\\text{out}} = \\left\\lfloor \\frac{64 + 2(1) - 3}{2} \\right\\rfloor + 1 = \\left\\lfloor \\frac{63}{2} \\right\\rfloor + 1 = 31 + 1 = 32$$\nSo `h` has shape `(320, 16, 32, 32)`, and reshaping restores `out` of shape `(32, 10, 16, 32, 32)`. Option A forgets `stride=2` downsampling; Option B merges `L` into `C` instead of `B`.",
      sourceSection: "## 2. A design and training guide"
    },
    {
      id: "06-q15",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Heteroscedastic Gaussian NLL Reduction Shapes",
      difficulty: "medium",
      question: "A probabilistic regression model outputs `mu` and `logvar` matching targets `y`, all of shape `(64, 10)`:\n```python\nelem_nll = 0.5 * (logvar + (y - mu) ** 2 / logvar.exp())\nsample_nll = elem_nll.sum(dim=1)\nbatch_loss = sample_nll.mean()\n```\nWhat are the exact shapes of `elem_nll`, `sample_nll`, and `batch_loss`?",
      options: [
        "`elem_nll`: `(64, 10)`, `sample_nll`: `(64,)`, `batch_loss`: `()`",
        "`elem_nll`: `(64, 10)`, `sample_nll`: `(10,)`, `batch_loss`: `(1,)`",
        "`elem_nll`: `(64, 10)`, `sample_nll`: `(64, 1)`, `batch_loss`: `()`"
      ],
      answerIndex: 0,
      explanation: "All element-wise operations preserve `(64, 10)`. Calling `.sum(dim=1)` (with default `keepdim=False`) sums the 10 independent Gaussian dimensions per sample, giving `(64,)`. Calling `.mean()` with no `dim` reduces the 64 sample losses into a 0-D scalar tensor `()`. Option B sums over the batch axis (`dim=0`); Option C assumes `keepdim=True`.",
      sourceSection: "## 3. Maximum Likelihood Estimation"
    },
    {
      id: "06-q16",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Empirical Covariance Matrix Shape Trace",
      difficulty: "hard",
      question: "A dataset `X` holds `B = 128` i.i.d. samples from a `D = 6`-dimensional Multivariate Normal distribution:\n```python\nX = torch.randn(128, 6)\nmu = X.mean(dim=0, keepdim=True)\nX_centered = X - mu\ncov = (X_centered.T @ X_centered) / (128 - 1)\n```\nWhat are the exact shapes of `mu`, `X_centered.T`, and `cov`?",
      options: [
        "`mu`: `(128, 1)`, `X_centered.T`: `(6, 128)`, `cov`: `(128, 128)`",
        "`mu`: `(1, 6)`, `X_centered.T`: `(6, 128)`, `cov`: `(6, 6)`",
        "`mu`: `(6,)`, `X_centered.T`: `(128, 6)`, `cov`: `(6, 6)`"
      ],
      answerIndex: 1,
      explanation: "`X.mean(dim=0, keepdim=True)` averages across the 128 samples while retaining axis 0, yielding `(1, 6)`. Transposing `X_centered` `(128, 6)` gives `(6, 128)`. Matrix multiplying `(6, 128) @ (128, 6)` produces the $D \\times D$ empirical covariance matrix `cov` of shape `(6, 6)`. Option A averages along `dim=1` and reverses the matmul to produce a Gram matrix `(128, 128)`; Option C drops `keepdim=True` and forgets `.T`.",
      sourceSection: "## 2. Probability basics"
    },
    {
      id: "06-q17",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Sequence (B, L, D) Projection & Pooling Trace",
      difficulty: "medium",
      question: "Trace the exact tensor shapes of `h`, `pooled`, and `logits` in the sequence-classification snippet below:\n```python\nx = torch.randn(16, 25, 64)  # (B, L, D)\nh = nn.LayerNorm(128)(nn.Linear(64, 128)(x))\npooled = h.mean(dim=1)\nlogits = nn.Linear(128, 5)(pooled)\n```",
      options: [
        "`h`: `(16, 25, 128)`, `pooled`: `(25, 128)`, `logits`: `(25, 5)`",
        "`h`: `(16, 25, 128)`, `pooled`: `(16, 1, 128)`, `logits`: `(16, 1, 5)`",
        "`h`: `(16, 25, 128)`, `pooled`: `(16, 128)`, `logits`: `(16, 5)`"
      ],
      answerIndex: 2,
      explanation: "Both `nn.Linear(64, 128)` and `nn.LayerNorm(128)` operate exclusively over the last dimension (`D`), applying the same projection and per-token normalisation independently across all `(B, L)` positions to yield `h` of shape `(16, 25, 128)`. Calling `h.mean(dim=1)` (default `keepdim=False`) averages over the sequence axis `L = 25`, giving `pooled` of shape `(16, 128)`, and `nn.Linear(128, 5)` produces `logits` of shape `(16, 5)`. Option A reduces over the batch axis (`dim=0`); Option B assumes `keepdim=True`.",
      sourceSection: "## 2. A design and training guide"
    },
    {
      id: "06-q18",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Batch Discrete KL Divergence Reduction Shapes",
      difficulty: "hard",
      question: "Given two batches of 10-class discrete probability distributions `p` and `q`:\n```python\np = torch.softmax(torch.randn(32, 10), dim=1)\nq = torch.softmax(torch.randn(32, 10), dim=1)\nterm = p * (p.log() - q.log())\nkl_per_sample = term.sum(dim=1)\nkl_batch_mean = kl_per_sample.mean()\n```\nWhat are the exact shapes of `term`, `kl_per_sample`, and `kl_batch_mean`?",
      options: [
        "`term`: `(32, 10)`, `kl_per_sample`: `(10,)`, `kl_batch_mean`: `()`",
        "`term`: `(32, 10)`, `kl_per_sample`: `(32, 1)`, `kl_batch_mean`: `(1,)`",
        "`term`: `(32, 10)`, `kl_per_sample`: `(32,)`, `kl_batch_mean`: `()`"
      ],
      answerIndex: 2,
      explanation: "`term = p * (p.log() - q.log())` is element-wise, preserving `(32, 10)`. Summing along the class axis `dim=1` computes $D_{KL}(p^{(i)} \\Vert{} q^{(i)})$ for each of the 32 samples, yielding `(32,)` (`keepdim=False`). Calling `.mean()` averages across the batch into a 0-D scalar `()`. Option A sums over `dim=0`; Option B assumes `keepdim=True`.",
      sourceSection: "## 4. Comparison of probability density functions"
    },
    {
      id: "06-q19",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "Deeper FFN Capacity Scaling Parameter Count",
      difficulty: "medium",
      question: "To resolve underfitting, a feedforward neural network (FFN) is deepened to two hidden layers (all `nn.Linear` layers use default `bias=True`):\n```python\nnet = nn.Sequential(\n    nn.Linear(64, 128),\n    nn.ReLU(),\n    nn.Linear(128, 128),\n    nn.ReLU(),\n    nn.Linear(128, 10)\n)\n```\nHow many total trainable parameters does `net` contain?",
      options: [
        "`26,122`",
        "`25,856`",
        "`26,378`"
      ],
      answerIndex: 0,
      explanation: "Calculate trainable parameters per `Linear` layer (`ReLU` has 0):\n- `Linear(64, 128)`: $128 \\times (64 + 1) = 8,320$.\n- `Linear(128, 128)`: $128 \\times (128 + 1) = 16,512$.\n- `Linear(128, 10)`: $10 \\times (128 + 1) = 1,290$.\nTotal $= 8,320 + 16,512 + 1,290 = 26,122$. Option B (`25,856`) omits all $128 + 128 + 10 = 266$ bias terms; Option C (`26,378`) double-counts 256 hidden biases.",
      sourceSection: "## 2. A design and training guide"
    },
    {
      id: "06-q20",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "Regularised FFN with BatchNorm1d & Dropout",
      difficulty: "medium",
      question: "To regularise an overfitting tabular classifier, you add `BatchNorm1d` and `Dropout`:\n```python\nnet = nn.Sequential(\n    nn.Linear(100, 64, bias=False),\n    nn.BatchNorm1d(64),\n    nn.ReLU(),\n    nn.Dropout(0.5),\n    nn.Linear(64, 32, bias=True),\n    nn.ReLU(),\n    nn.Linear(32, 1, bias=True)\n)\n```\nHow many total trainable parameters are in `net`?",
      options: [
        "`8,705`",
        "`8,641`",
        "`8,513`"
      ],
      answerIndex: 1,
      explanation: "Sum trainable parameters across every layer (`ReLU` and `Dropout` have 0):\n- `Linear(100, 64, bias=False)`: $64 \\times 100 = 6,400$.\n- `BatchNorm1d(64)`: $2 \\times 64 = 128$ ($\\gamma$ and $\\beta$).\n- `Linear(64, 32, bias=True)`: $32 \\times (64 + 1) = 2,080$.\n- `Linear(32, 1, bias=True)`: $1 \\times (32 + 1) = 33$.\nTotal $= 6,400 + 128 + 2,080 + 33 = 8,641$. Option A (`8,705`) forgets `bias=False` on the first linear layer ($+64$); Option C (`8,513`) omits `BatchNorm1d(64)` ($-128$).",
      sourceSection: "## 2. A design and training guide"
    },
    {
      id: "06-q21",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "Heteroscedastic Gaussian MLP with LayerNorm",
      difficulty: "hard",
      question: "A probabilistic regression model predicts both the mean $\\mu(x) \\in \\mathbb{R}^4$ and log-variance $\\log \\sigma^2(x) \\in \\mathbb{R}^4$ of a 4D diagonal Gaussian likelihood:\n```python\nclass GaussianMLP(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.fc1 = nn.Linear(16, 32, bias=False)\n        self.ln1 = nn.LayerNorm(32)\n        self.mu_head = nn.Linear(32, 4, bias=True)\n        self.logvar_head = nn.Linear(32, 4, bias=True)\n```\nHow many total trainable parameters does `GaussianMLP` contain?",
      options: [
        "`872`",
        "`776`",
        "`840`"
      ],
      answerIndex: 2,
      explanation: "Sum trainable parameters across all four modules:\n- `self.fc1` (`bias=False`): $32 \\times 16 = 512$.\n- `self.ln1` (`LayerNorm(32)`): $2 \\times 32 = 64$ (learnable scale $\\gamma$ and shift $\\beta$).\n- `self.mu_head` (`bias=True`): $4 \\times (32 + 1) = 132$.\n- `self.logvar_head` (`bias=True`): $4 \\times (32 + 1) = 132$.\nTotal $= 512 + 64 + 132 + 132 = 840$. Option A (`872`) forgets `bias=False` on `fc1` ($+32$); Option B (`776`) omits `LayerNorm(32)` ($-64$).",
      sourceSection: "## 3. Maximum Likelihood Estimation"
    },
    {
      id: "06-q22",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "Multivariate Normal Parameters: Full vs Diagonal Covariance",
      difficulty: "hard",
      question: "A generative model parameterises a $D = 10$-dimensional Multivariate Normal $\\mathcal{N}(\\mu, \\Sigma)$. How many independent scalar parameters are needed for a **full** symmetric covariance matrix $\\Sigma$ versus a **diagonal** covariance matrix, and how do both scale with $D$?",
      options: [
        "Full: `65` ($O(D^2)$); Diagonal: `20` ($O(D)$)",
        "Full: `110` ($O(D^2)$); Diagonal: `20` ($O(D)$)",
        "Full: `55` ($O(D^2)$); Diagonal: `10` ($O(D)$)"
      ],
      answerIndex: 0,
      explanation: "For a full symmetric $D \\times D$ covariance matrix, $\\mu$ contributes $D = 10$ parameters and $\\Sigma$ contributes $\\frac{D(D + 1)}{2} = \\frac{10 \\times 11}{2} = 55$ unique entries, totalling $65$ ($O(D^2)$). For a diagonal covariance, $\\mu$ and the diagonal variances each contribute $D = 10$, totalling $20$ ($O(D)$)—which is why high-dimensional image models typically assume diagonal covariances. Option B counts all $D^2 = 100$ entries of $\\Sigma$ without exploiting symmetry ($10 + 100 = 110$); Option C omits the $D = 10$ mean parameters $\\mu$ from both counts.",
      sourceSection: "## 2. Probability basics"
    },
    {
      id: "06-q23",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Forward vs Reverse KL Asymmetry Bug",
      difficulty: "hard",
      question: "A student wants to train a discrete generative model `p_model` via **Maximum Likelihood Estimation** by minimising forward KL divergence $D_{KL}(p_{\\text{data}} \\Vert{} p_{\\text{model}})$, and writes:\n```python\n# p_data and p_model are strictly positive probability vectors summing to 1\nloss = (p_model * (p_model.log() - p_data.log())).sum()\n```\nWhat is the bug in this implementation?",
      options: [
        "It computes the **reverse KL** $D_{KL}(p_{\\text{model}} \\Vert{} p_{\\text{data}})$ instead of forward KL $D_{KL}(p_{\\text{data}} \\Vert{} p_{\\text{model}})$; due to KL asymmetry, this mode-seeking loss is not equivalent to MLE.",
        "It produces a strictly negative loss whenever `p_model` is close to `p_data`, because subtracting `p_data.log()` from `p_model.log()` flips the sign of Gibbs' inequality.",
        "It drops all gradients with respect to `p_model` because `p_model.log()` cancels out against the outer `p_model` factor during automatic differentiation."
      ],
      answerIndex: 0,
      explanation: "Forward KL is $D_{KL}(p_{\\text{data}} \\Vert{} p_{\\text{model}}) = \\sum p_{\\text{data}}(\\log p_{\\text{data}} - \\log p_{\\text{model}})$, whose minimisation is equivalent to MLE. Swapping the two arguments computes reverse KL $D_{KL}(p_{\\text{model}} \\Vert{} p_{\\text{data}})$, which is asymmetric and exhibits mode-seeking behaviour rather than MLE. Option B is false (KL is $\\ge 0$ in both directions); Option C is false (gradients do not cancel).",
      sourceSection: "## 4. Comparison of probability density functions"
    },
    {
      id: "06-q24",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Double Sigmoid Bug with BCEWithLogitsLoss",
      difficulty: "medium",
      question: "A student trains a binary classifier (Bernoulli MLE) with the following lines:\n```python\ncriterion = nn.BCEWithLogitsLoss()\nprobs = torch.sigmoid(model(X))\nloss = criterion(probs, y)\n```\nWhat goes wrong when this code trains?",
      options: [
        "PyTorch raises a `ValueError` on the first forward pass because `BCEWithLogitsLoss` enforces that its first argument contains unbounded raw logits rather than values in `(0, 1)`.",
        "`BCEWithLogitsLoss` applies a *second* `sigmoid` internally, compressing `probs` $\\in (0, 1)$ into $(0.5, 0.731)$ so the model can never predict confident class-0 probabilities.",
        "Applying `torch.sigmoid` before `BCEWithLogitsLoss` converts the Bernoulli log-likelihood into a Gaussian MSE loss, causing predictions to cluster around the label mean `0.5`."
      ],
      answerIndex: 1,
      explanation: "`nn.BCEWithLogitsLoss()` expects raw unbounded logits and fuses `sigmoid` + BCE internally via log-sum-exp for stability. Passing already-squashed `probs` $\\in (0, 1)$ applies `sigmoid` twice, trapping effective predicted probabilities in $(\\sigma(0), \\sigma(1)) \\approx (0.5, 0.731)$ and preventing class-0 loss from ever dropping below $-\\log(0.5) \\approx 0.693$. Option A is false (it fails silently); Option C is false.",
      sourceSection: "## 3. Maximum Likelihood Estimation"
    },
    {
      id: "06-q25",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Missing zero_grad() in Single-Batch Overfit Check",
      difficulty: "medium",
      question: "A student runs a single-batch overfit sanity check on a newly implemented model:\n```python\nX_batch, y_batch = next(iter(train_loader))\nfor step in range(300):\n    preds = model(X_batch)\n    loss = criterion(preds, y_batch)\n    loss.backward()\n    optimizer.step()\n```\nWhy does the training loss oscillate wildly or diverge instead of smoothly approaching zero?",
      options: [
        "Fetching `X_batch, y_batch` once outside the loop frees the autograd graph after step 0, causing `loss.backward()` to reuse stale activations from the first iteration.",
        "Calling `loss.backward()` before `optimizer.step()` updates parameters using the previous step's momentum buffer rather than the current batch's gradients.",
        "`optimizer.zero_grad()` is omitted inside the loop, so `.grad` buffers accumulate across all 300 iterations instead of reflecting only the current step's gradient."
      ],
      answerIndex: 2,
      explanation: "PyTorch accumulates gradients in `.grad` by default across `.backward()` calls (useful for gradient accumulation over micro-batches). Without `optimizer.zero_grad()` each iteration, gradients sum indefinitely over all 300 steps, causing huge overshooting updates or divergence even on one fixed batch. Option A is false (reusing one batch is standard for the overfit test and each `model(X_batch)` builds a fresh graph); Option B describes the correct order.",
      sourceSection: "## 2. A design and training guide"
    },
    {
      id: "06-q26",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Floating-Point Underflow in i.i.d. Likelihood",
      difficulty: "hard",
      question: "A student computes negative log-likelihood for `N = 10,000` i.i.d. predictions `probs` (shape `(10000,)`, each around `0.2`, dtype `float32`):\n```python\nlikelihood = torch.prod(probs)\nnll = -torch.log(likelihood)\n```\nWhen run, `nll` evaluates to `tensor(inf)` and `nll.backward()` produces `NaN` gradients. What causes this, and what is the mathematically equivalent stable fix?",
      options: [
        "`torch.prod(probs)` overflows `float32` past `3.4e38`, so `-torch.log(inf)` flips sign; fix with `nll = -torch.log(probs.mean())`.",
        "`torch.prod(probs)` underflows `float32` to exact `0.0`, so `-torch.log(0.0) = inf`; fix with `nll = -torch.log(probs).sum()`.",
        "`torch.prod(probs)` is non-differentiable in PyTorch autograd and returns `0.0` in backward; fix with `nll = -torch.prod(torch.log(probs))`."
      ],
      answerIndex: 1,
      explanation: "Multiplying 10,000 probabilities around `0.2` yields $0.2^{10000} \\approx 10^{-6990}$, far below the smallest positive `float32` value ($\\approx 1.4 \\times 10^{-45}$). Consequently, `torch.prod(probs)` underflows to exact `0.0`, making `-torch.log(0.0) = inf` and its derivative $-1/0$ produce `NaN` gradients. Using $\\log \\prod_i p_i = \\sum_i \\log p_i$ gives the exact stable form `nll = -torch.log(probs).sum()`. Option A confuses underflow with overflow and replaces a sum with a mean; Option C falsely claims `torch.prod` is non-differentiable and computes the mathematically wrong product of logs.",
      sourceSection: "## 3. Maximum Likelihood Estimation"
    },
    {
      id: "06-q27",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "LayerNorm vs BatchNorm Normalisation Axes",
      difficulty: "medium",
      question: "How does `nn.LayerNorm` differ fundamentally from `nn.BatchNorm1d` in computing normalisation statistics, and why is `LayerNorm` preferred in sequence models and variable-batch regimes?",
      options: [
        "`LayerNorm` normalises across the batch dimension using frozen global constants without learnable parameters, whereas `BatchNorm1d` learns per-sample mean and variance buffers.",
        "`LayerNorm` normalises across both batch and sequence axes jointly during training and switches to running EMA buffers at test time, whereas `BatchNorm1d` never uses running stats.",
        "`LayerNorm` normalises across each sample's own feature dimension independently of other samples in the batch, avoiding batch-size dependence and train–eval statistics mismatch."
      ],
      answerIndex: 2,
      explanation: "`BatchNorm1d` computes mean and variance across the batch dimension per feature (requiring running EMA statistics at inference and degrading at tiny batch sizes). By contrast, `LayerNorm` computes mean and variance across the feature dimension(s) of each individual example/token independently—so it behaves identically in `train()` and `eval()`, works cleanly with `batch_size=1`, and suits variable-length sequences. Options A and B swap the normalisation axes and running-statistics behaviour.",
      sourceSection: "## 1. Overview of contents covered"
    },
    {
      id: "06-q28",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Frequentist vs Bayesian Probability & Estimation",
      difficulty: "medium",
      question: "How do the **Frequentist** and **Bayesian** interpretations of probability differ philosophically, and how does this distinction map onto parameter estimation?",
      options: [
        "Frequentists view probability as long-run event frequency and treat $\\theta$ as a fixed unknown estimated via MLE, whereas Bayesians view it as degree of belief and place a prior $P(\\theta)$ over $\\theta$.",
        "Frequentists treat $\\theta$ as a random variable with a Gaussian prior estimated via MAP, whereas Bayesians reject probability densities in favour of deterministic gradient descent.",
        "Frequentists apply probability exclusively to discrete PMFs like Bernoulli outcomes, whereas Bayesians apply probability exclusively to continuous PDFs like Multivariate Normals."
      ],
      answerIndex: 0,
      explanation: "Under the Frequentist view, probability represents the long-run proportion of outcomes in repeated trials, and model parameters $\\theta$ are fixed unknown constants estimated by maximising $P(X \\mid \\theta)$ (MLE). Under the Bayesian view, probability quantifies degree of belief, so parameters $\\theta$ carry a prior distribution $P(\\theta)$ updated by observed data into a posterior $P(\\theta \\mid X)$ (used in MAP or full Bayesian inference). Option B swaps the two paradigms; Option C invents a false discrete-vs-continuous split.",
      sourceSection: "## 2. Probability basics"
    },
    {
      id: "06-q29",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Multivariate Normal Covariance & Correlation",
      difficulty: "hard",
      question: "For a 2D Multivariate Normal distribution with covariance matrix $\\Sigma = \\begin{pmatrix} \\sigma_1^2 & \\rho \\sigma_1 \\sigma_2 \\\\ \\rho \\sigma_1 \\sigma_2 & \\sigma_2^2 \\end{pmatrix}$, how do the off-diagonal terms and correlation $\\rho$ govern the geometry of the density?",
      options: [
        "Setting $\\rho = 0$ forces $\\sigma_1 = \\sigma_2$ (strictly circular contours), whereas $\\rho = \\pm 1$ rotates the contours by 45° while keeping the density uniformly spread in 2D.",
        "When $\\rho = 0$ the variables are uncorrelated (and independent, with axis-aligned elliptical contours), whereas $|\\rho| \\to 1$ tilts and collapses the contours toward a 1D line.",
        "The correlation $\\rho$ shifts the mean vector $(\\mu_1, \\mu_2)$ along the diagonal, whereas only the diagonal entries $\\sigma_1^2, \\sigma_2^2$ determine whether the contours are tilted."
      ],
      answerIndex: 1,
      explanation: "In a 2D Gaussian, $\\rho = \\frac{\\text{Cov}(X_1, X_2)}{\\sigma_1 \\sigma_2} \\in [-1, 1]$. When $\\rho = 0$, $\\Sigma$ is diagonal so $X_1$ and $X_2$ are uncorrelated (and for a joint Gaussian, independent) with axis-aligned ellipses (circular only if $\\sigma_1 = \\sigma_2$). As $|\\rho| \\to 1$, the density tilts and concentrates along a 1D linear relationship ($\\det(\\Sigma) \\to 0$ at $|\\rho| = 1$). Option A confuses axis-aligned with circular and misstates $|\\rho|=1$; Option C confuses covariance with mean.",
      sourceSection: "## 2. Probability basics"
    },
    {
      id: "06-q30",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Analytical KL Asymmetry Between Two Gaussians",
      difficulty: "hard",
      question: "For two zero-mean 1D Gaussians $p = \\mathcal{N}(0, \\sigma_1^2)$ and $q = \\mathcal{N}(0, \\sigma_2^2)$, the KL divergence is $D_{KL}(p \\Vert{} q) = -\\frac{1}{2} + \\frac{\\sigma_1^2}{2\\sigma_2^2} + \\log\\frac{\\sigma_2}{\\sigma_1}$. Compare $D_{KL}(p \\Vert{} q)$ when $q$ is **10× narrower** than $p$ ($\\sigma_1 = 10, \\sigma_2 = 1$) versus when $q$ is **10× wider** than $p$ ($\\sigma_1 = 1, \\sigma_2 = 10$).",
      options: [
        "Both cases give the exact same divergence because swapping $\\sigma_1$ and $\\sigma_2$ only flips the sign of $\\log(\\sigma_2 / \\sigma_1)$, which cancels against the variance ratio.",
        "Making $q$ 10× wider incurs a much larger quadratic penalty (~50), whereas making $q$ 10× narrower incurs only a mild logarithmic penalty (~1.8).",
        "Making $q$ 10× narrower incurs a massive quadratic penalty (~47.2) because $q$ assigns near-zero density to $p$'s tails, whereas making $q$ 10× wider incurs only a mild logarithmic penalty (~1.8)."
      ],
      answerIndex: 2,
      explanation: "Plug both cases directly into the formula:\n- Narrow $q$ ($\\sigma_1 = 10, \\sigma_2 = 1$): $-0.5 + \\frac{100}{2} + \\ln(0.1) \\approx -0.5 + 50 - 2.30 = 47.20$ (severe quadratic blow-up because $q$ misses $p$'s support).\n- Wide $q$ ($\\sigma_1 = 1, \\sigma_2 = 10$): $-0.5 + \\frac{1}{200} + \\ln(10) \\approx -0.5 + 0.005 + 2.30 = 1.81$ (mild penalty).\nThis analytically illustrates why forward KL strongly prefers over-covering support over under-covering it. Option A falsely assumes symmetry; Option B swaps the two regimes.",
      sourceSection: "## 4. Comparison of probability density functions"
    },
    {
      id: "06-q31",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Task-Driven Network Output Tensor Shapes",
      difficulty: "medium",
      question: "A practitioner designs three models with batch size `B`: (1) a `K`-class image classifier, (2) a continuous RGB image denoiser (`C=3, H, W`), and (3) a next-token language model over sequences of length `L` and vocabulary size `V`. What are the expected output tensor shapes for models (1), (2), and (3)?",
      options: [
        "(1) `(B, K)`, (2) `(B, 3, H, W)`, (3) `(B, L, V)`",
        "(1) `(B, 1)`, (2) `(B, H * W)`, (3) `(B, L, 1)`",
        "(1) `(B, K)`, (2) `(B, L, 3, H, W)`, (3) `(B, V)`"
      ],
      answerIndex: 0,
      explanation: "Output shapes are dictated by the task:\n- (1) `K`-class classification outputs a score/probability vector over `K` classes per sample: `(B, K)`.\n- (2) Continuous RGB image regression/generation outputs an image tensor matching the target data: `(B, 3, H, W)`.\n- (3) Sequential discrete text generation outputs a distribution over `V` vocabulary tokens at every sequence step `L`: `(B, L, V)`.\nOption B outputs single scalars instead of class/vocabulary distributions and flattens images; Option C adds a spurious sequence axis to static images and drops `L` from sequence generation.",
      sourceSection: "## 2. A design and training guide"
    },
    {
      id: "06-q32",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Fail-Fast Prototyping & Experiment Discipline",
      difficulty: "medium",
      question: "When starting a new deep learning project, why is it recommended to build a simple baseline trained for a modest number of epochs (5–100) and run narrow, single-variable experiments *before* launching automated hyperparameter sweeps or learning-rate schedules?",
      options: [
        "Because Adam cannot converge past 100 epochs without a cosine learning-rate schedule, and automated grid search is mathematically invalid unless the baseline has fewer than 3 layers.",
        "Because fast, controlled iterations build intuition about which hyperparameters matter and isolate causal effects, preventing wasted compute tuning a flawed pipeline.",
        "Because running automated hyperparameter search before training a baseline leaks test-set labels into the validation split and permanently biases early stopping."
      ],
      answerIndex: 1,
      explanation: "Deep learning hyperparameter spaces are far too large to brute-force blindly. Starting with a simple baseline and short epoch counts lets you 'fail fast', verify the pipeline, and run hypothesis-driven single-variable experiments to learn which hyperparameters actually move performance—saving automated tuning, LR schedules, and long training runs for the final stage. Option A invents false restrictions on Adam and grid search; Option C confuses experiment discipline with test-set leakage.",
      sourceSection: "## 2. A design and training guide"
    },
    {
      id: "06-q33",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Violating the i.i.d. Assumption in Train–Test Splits",
      difficulty: "hard",
      question: "A team builds a medical image classifier from 10,000 MRI slices collected across 100 patients (100 consecutive slices per patient). They randomly shuffle all 10,000 slices into an 80/20 train/test split and report 99.2% test accuracy, yet accuracy drops to 74% on new hospital patients. What statistical assumption was violated?",
      options: [
        "The Gaussian noise assumption of MSE was violated because MRI pixel intensities are strictly positive, causing `CrossEntropyLoss` to overfit the background.",
        "The equal-variance (homoscedasticity) assumption was violated because 20% of the patients had fewer slices than the remaining 80%.",
        "The i.i.d. independence assumption between train and test splits was violated: adjacent slices from the same patient leaked across both sets, inflating test accuracy via patient memorisation."
      ],
      answerIndex: 2,
      explanation: "Adjacent MRI slices from the same patient are nearly identical and strongly correlated, not independent. Randomly splitting at the *slice* level places neighbouring slices from the same patients in both train and test sets, letting the model memorise patient anatomy and achieve an artificially inflated 99.2% test score that collapses on unseen patients (74%). Splits must be grouped at the *patient* level to honour train–test independence. Options A and B misdiagnose the root cause.",
      sourceSection: "## 2. Probability basics"
    },
    {
      id: "06-q34",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Exploding Gradients & Overfitting Intervention Order",
      difficulty: "hard",
      question: "A practitioner observes two separate failures across two runs: in Run A, per-layer gradient norms spike from `1.2` to `1e6` and then `NaN` within 10 steps; in Run B, training loss approaches `0.01` while validation loss climbs steadily. Which pair of targeted interventions follows sound deep learning practice?",
      options: [
        "Run A: apply gradient clipping, lower the learning rate, or add normalisation; Run B: add regularisation (Dropout, norm layers, augmentation, weight decay) before reducing model capacity.",
        "Run A: increase batch size to `4096` and remove all skip connections to dampen gradients; Run B: increase learning rate by 10× and add more hidden layers to escape the local minimum.",
        "Run A: switch from `ReLU` to `Sigmoid` so saturated derivatives cap all gradients at `0.25`; Run B: disable `optimizer.zero_grad()` so accumulated gradients smooth out validation variance."
      ],
      answerIndex: 0,
      explanation: "Run A exhibits **exploding gradients**—addressed by gradient clipping, lowering the learning rate, or adding normalisation layers. Run B exhibits **overfitting**—addressed first by adding regularisers (Dropout, BatchNorm/LayerNorm, data augmentation, weight decay) and only reducing network capacity if regularisation proves insufficient. Option B worsens Run B's overfitting and removes helpful skip connections; Option C trades exploding gradients for severe vanishing gradients and introduces a training bug.",
      sourceSection: "## 2. A design and training guide"
    },
    {
      id: "06-q35",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Sequence Cross-Entropy Reshaping & Per-Token Loss",
      difficulty: "medium",
      question: "A discrete language model outputs `logits` of shape `(16, 40, 5000)` (`(B, L, V)`) for integer token targets `y` of shape `(16, 40)`:\n```python\nlogits_flat = logits.reshape(-1, logits.size(-1))\ny_flat = y.reshape(-1)\nloss = nn.CrossEntropyLoss(reduction='none')(logits_flat, y_flat)\n```\nWhat are the exact shapes of `logits_flat`, `y_flat`, and `loss`?",
      options: [
        "`logits_flat`: `(16, 200000)`, `y_flat`: `(640,)`, `loss`: `()`",
        "`logits_flat`: `(640, 5000)`, `y_flat`: `(640,)`, `loss`: `(640,)`",
        "`logits_flat`: `(640, 5000)`, `y_flat`: `(640,)`, `loss`: `(16, 40)`"
      ],
      answerIndex: 1,
      explanation: "`logits.size(-1)` is `5000`, so `logits.reshape(-1, 5000)` merges batch and sequence length ($16 \\times 40 = 640$) into `(640, 5000)`, and `y.reshape(-1)` gives `(640,)`. Because `reduction='none'` is specified, `CrossEntropyLoss` returns one unreduced scalar loss per token position matching `y_flat`'s shape: `(640,)`. Option A merges `L` into `V` and assumes `reduction='mean'`; Option C assumes `CrossEntropyLoss` un-flattens the output back to `(16, 40)`.",
      sourceSection: "## 2. A design and training guide"
    },
    {
      id: "06-q36",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Batched Multivariate Normal Quadratic Form Trace",
      difficulty: "hard",
      question: "To evaluate the Mahalanobis term $(x - \\mu)^T \\Sigma^{-1} (x - \\mu)$ for a batch of `50` vectors in `4` dimensions, a developer writes:\n```python\nX = torch.randn(50, 4)\nmu = torch.randn(4)\ninv_cov = torch.eye(4)\ndiff = X - mu\ntmp = diff @ inv_cov\nmaha_sq = (tmp * diff).sum(dim=1)\n```\nWhat are the exact shapes of `diff`, `tmp`, and `maha_sq`?",
      options: [
        "`diff`: `(50, 4)`, `tmp`: `(4, 4)`, `maha_sq`: `(4,)`",
        "`diff`: `(50, 4)`, `tmp`: `(50, 4)`, `maha_sq`: `(50, 50)`",
        "`diff`: `(50, 4)`, `tmp`: `(50, 4)`, `maha_sq`: `(50,)`"
      ],
      answerIndex: 2,
      explanation: "Step-by-step:\n1. `diff = X - mu`: broadcasts `(4,)` across `50` rows $\\implies$ `(50, 4)`.\n2. `tmp = diff @ inv_cov`: `(50, 4) @ (4, 4)` $\\implies$ `(50, 4)`.\n3. `(tmp * diff).sum(dim=1)`: element-wise product preserves `(50, 4)`, and `.sum(dim=1)` (default `keepdim=False`) computes the per-sample dot product across the 4 features $\\implies$ `(50,)` (avoiding the wasted $50 \\times 50$ matrix of `tmp @ diff.T`).\nOption A miscomputes matmul shape and reduction axis; Option B confuses element-wise `*` + `sum(dim=1)` with matrix multiplication `tmp @ diff.T`.",
      sourceSection: "## 2. Probability basics"
    },
    {
      id: "06-q37",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "MLP with LayerNorm, Dropout & Mixed Bias Params",
      difficulty: "medium",
      question: "How many total **trainable** parameters does the regularised MLP below contain?\n```python\nnet = nn.Sequential(\n    nn.Linear(32, 64, bias=True),\n    nn.LayerNorm(64),\n    nn.ReLU(),\n    nn.Dropout(0.2),\n    nn.Linear(64, 64, bias=False),\n    nn.LayerNorm(64),\n    nn.ReLU(),\n    nn.Linear(64, 8, bias=True)\n)\n```",
      options: [
        "`6,984`",
        "`7,048`",
        "`6,728`"
      ],
      answerIndex: 0,
      explanation: "Sum trainable parameters across every layer (`ReLU` and `Dropout` have 0; `LayerNorm(D)` has $2D$ learnable affine params $\\gamma, \\beta$):\n- `Linear(32, 64, bias=True)`: $64 \\times (32 + 1) = 2,112$.\n- First `LayerNorm(64)`: $2 \\times 64 = 128$.\n- `Linear(64, 64, bias=False)`: $64 \\times 64 = 4,096$.\n- Second `LayerNorm(64)`: $2 \\times 64 = 128$.\n- `Linear(64, 8, bias=True)`: $8 \\times (64 + 1) = 520$.\nTotal $= 2,112 + 128 + 4,096 + 128 + 520 = 6,984$. Option B (`7,048`) forgets `bias=False` on the middle `Linear` layer ($+64$); Option C (`6,728`) omits both `LayerNorm(64)` layers ($-256$).",
      sourceSection: "## 1. Overview of contents covered"
    },
    {
      id: "06-q38",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Missing model.train() Reset After Validation Loop",
      difficulty: "medium",
      question: "Inspect the multi-epoch training and validation loop below for a network containing `BatchNorm1d` and `Dropout(0.5)`:\n```python\nmodel.train()\nfor epoch in range(20):\n    for X, y in train_loader:\n        optimizer.zero_grad()\n        loss = criterion(model(X), y)\n        loss.backward()\n        optimizer.step()\n    model.eval()\n    with torch.no_grad():\n        val_loss = sum(criterion(model(Xv), yv).item() for Xv, yv in val_loader)\n```\nWhat silent bug occurs starting from **epoch 1** onward?",
      options: [
        "Calling `with torch.no_grad():` in epoch 0 permanently disables autograd globally, so `loss.backward()` crashes with a `RuntimeError` on the first batch of epoch 1.",
        "`model.train()` is outside the epoch loop, so from epoch 1 onward training runs in `eval()` mode—disabling `Dropout` and freezing `BatchNorm` running statistics.",
        "Calling `model.eval()` at the end of epoch 0 clears `optimizer` momentum buffers, forcing Adam to restart from step 0 at the beginning of every subsequent epoch."
      ],
      answerIndex: 1,
      explanation: "Because `model.train()` was called only once *before* the `for epoch` loop, switching to `model.eval()` during validation at the end of epoch 0 leaves the model permanently in evaluation mode for epochs 1–19. Training still updates weights, but `Dropout` is silently disabled and `BatchNorm` uses frozen epoch-0 running averages instead of mini-batch statistics. Fix: call `model.train()` at the start of every epoch. Option A is false (`with torch.no_grad():` automatically restores autograd on exit); Option C is false (`model.eval()` never touches the optimiser).",
      sourceSection: "## 2. A design and training guide"
    },
    {
      id: "06-q39",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Raw Probabilities Passed to nn.KLDivLoss",
      difficulty: "hard",
      question: "A student wants to minimise the forward KL divergence $D_{KL}(p_{\\text{target}} \\Vert{} p_{\\text{model}})$ between target probabilities `p_target` and model predictions using PyTorch's `nn.KLDivLoss`:\n```python\ncriterion = nn.KLDivLoss(reduction='batchmean')\np_model = torch.softmax(logits, dim=1)\nloss = criterion(p_model, p_target)\n```\nWhat is wrong with this code?",
      options: [
        "`nn.KLDivLoss` requires `p_target` to be integer class indices rather than probabilities, so line 3 raises a `RuntimeError` expecting `LongTensor` targets.",
        "Passing `reduction='batchmean'` averages over both batch and class dimensions, shrinking the gradient by `1 / num_classes` relative to true KL divergence.",
        "`nn.KLDivLoss` expects its first argument to be **log-probabilities** (`F.log_softmax`); passing raw `softmax` probabilities yields a wrong (even negative) loss."
      ],
      answerIndex: 2,
      explanation: "For numerical stability, PyTorch's `nn.KLDivLoss` computes $\\sum p_{\\text{target}} (\\log p_{\\text{target}} - \\text{input})$, assuming `input` is already in log-space (`F.log_softmax(logits, dim=1)`). Passing raw probabilities `p_model` $\\in (0, 1)$ computes $\\sum p_{\\text{target}}(\\log p_{\\text{target}} - p_{\\text{model}})$, which violates Gibbs' inequality (often going negative!) and fails to minimise true KL divergence. Option A is false (`KLDivLoss` takes probability distributions, unlike `CrossEntropyLoss`); Option B is false (`reduction='batchmean'` is the mathematically correct KL reduction—it sums over classes and divides only by batch size).",
      sourceSection: "## 4. Comparison of probability density functions"
    },
    {
      id: "06-q40",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Continuous Uniform Distribution",
      difficulty: "medium",
      question: "A continuous random variable $X$ follows a Uniform distribution on $[-3, 3]$, with mean $\\mu = \\frac{a+b}{2}$ and variance $\\text{Var}(X) = \\frac{(b-a)^2}{12}$. How do its density, mean, and variance compare to a standard normal distribution $\\mathcal{N}(0, 1)$?",
      options: [
        "$X$ has mean $0$, variance $1$, and constant PDF $f(x) = \\frac{1}{3}$ on $[-3, 3]$, matching the spread of $\\mathcal{N}(0, 1)$ without unbounded tails.",
        "$X$ has mean $0$, variance $3$, and constant PDF $f(x) = \\frac{1}{6}$ on $[-3, 3]$, making its variance $3\\times$ larger than $\\mathcal{N}(0, 1)$ despite compact support.",
        "$X$ has mean $0$, variance $9$, and constant PDF $f(x) = \\frac{1}{6}$ on $[-3, 3]$, because uniform spread equals the square of its half-width."
      ],
      answerIndex: 1,
      explanation: "For $X \\sim \\mathcal{U}(-3, 3)$, the interval width is $b - a = 6$, so the constant PDF integrating to $1$ is $f(x) = \\frac{1}{6}$ on $[-3, 3]$ (and $0$ outside), the mean is $\\frac{-3 + 3}{2} = 0$, and the variance is $\\frac{6^2}{12} = \\frac{36}{12} = 3$ (standard deviation $\\sqrt{3} \\approx 1.73$, which is $3\\times$ the variance of $\\mathcal{N}(0, 1)$). Option A confuses half-width with full width for the PDF and miscomputes variance; Option C computes $(b-a)^2/4 = 9$ instead of $(b-a)^2/12 = 3$.",
      sourceSection: "## 2. A more formal recap of probability"
    }
  ]
});

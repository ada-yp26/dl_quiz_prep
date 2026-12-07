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
    }
  ]
});

window.QUIZ_BANK = window.QUIZ_BANK || [];
window.QUIZ_BANK.push({
  moduleId: "08",
  moduleTitle: "08 - GANs & Conditional GANs",
  sourceFiles: [
    "notes_md/Day07-GANs_morning_solutions.md",
    "notes_md/Day07-GANs_afternoon_solutions.md"
  ],
  questions: [
    {
      id: "08-q01",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Why GANs Produce Sharper Samples",
      difficulty: "medium",
      question: "Why do Generative Adversarial Networks (GANs) typically generate sharper images than VAEs trained with pixel-wise MSE loss?",
      options: [
        "GANs replace pixel-wise MSE (which favours blurred averages) with an adversarial Discriminator that penalises unrealistic textures.",
        "GANs optimise an explicit multimodal Gaussian mixture log-likelihood over pixel space, avoiding the isotropic single-mode variance assumption that blurs VAE reconstructions.",
        "GANs apply `LeakyReLU` and `tanh` activations throughout the Generator, which prevents the spatial low-pass smoothing introduced by `Sigmoid` decoders in convolutional VAEs."
      ],
      answerIndex: 0,
      explanation: "Pixel-wise MSE averages across uncertain plausible pixel configurations, producing blurry images. A GAN's Discriminator acts as an adaptive, learned loss that immediately rejects blurred outputs, driving the Generator toward sharp samples without explicit density assumptions. Option B is false (GANs are implicit models with no explicit likelihood), and Option C is false (the sharpness difference comes from the adversarial objective, not `LeakyReLU`/`tanh`).",
      sourceSection: "## 1. Why GANs?"
    },
    {
      id: "08-q02",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Optimal Discriminator & Equilibrium Losses",
      difficulty: "hard",
      question: "For the vanilla GAN min-max game, the optimal Discriminator is $D^*(x) = \\frac{p_{\\text{data}}(x)}{p_{\\text{data}}(x) + p_G(x)}$. At ideal equilibrium ($p_G = p_{\\text{data}}$), what are $D^*(x)$ and the corresponding `BCELoss` values `D_Loss` ($D_{\\text{real}} + D_{\\text{fake}}$) and `G_Loss`?",
      options: [
        "$D^*(x) = 0.5$, `D_Loss` $= \\ln 2 \\approx 0.693$, and `G_Loss` $= 2\\ln 2 \\approx 1.386$.",
        "$D^*(x) = 0.5$, `D_Loss` $= 2\\ln 2 \\approx 1.386$, and `G_Loss` $= \\ln 2 \\approx 0.693$.",
        "$D^*(x) = 1.0$, `D_Loss` $= 0.0$, and `G_Loss` $= \\ln 2 \\approx 0.693$."
      ],
      answerIndex: 1,
      explanation: "Setting $p_G(x) = p_{\\text{data}}(x)$ gives $D^*(x) = \\frac{1}{2} = 0.5$. In `D_train`, `D_Loss` sums real BCE ($-\\ln(0.5) = \\ln 2$) and fake BCE ($-\\ln(1 - 0.5) = \\ln 2$), yielding $2\\ln 2 \\approx 1.386$. In `G_train`, `G_Loss` is a single BCE term $-\\ln(0.5) = \\ln 2 \\approx 0.693$. Option A swaps `D_Loss` and `G_Loss`, and Option C wrongly sets $D^*(x) = 1.0$.",
      sourceSection: "## 3. Formulation and training strategy"
    },
    {
      id: "08-q03",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Generator & Discriminator Output Activations",
      difficulty: "medium",
      question: "In a vanilla MNIST GAN trained with `nn.BCELoss()`, real images are converted to `[0, 1]` via `ToTensor()` and then preprocessed with `transforms.Normalize(mean=(0.5,), std=(0.5,))`, while the Generator ends with `torch.tanh` and the Discriminator ends with `torch.sigmoid`. Why are these normalisation and output activations paired this way?",
      options: [
        "`Normalize(0.5, 0.5)` maps pixels to `[0, 1]` for `BCELoss`, while `tanh` prevents vanishing gradients in `Generator` and `sigmoid` rescales discriminator logits into `[-1, 1]`.",
        "`tanh` and `sigmoid` are mathematically interchangeable on MNIST; `tanh` is chosen solely to centre hidden gradients while `Normalize(0.5, 0.5)` keeps pixel variance equal to `1.0`.",
        "`Normalize(0.5, 0.5)` scales `[0, 1]` pixels into `[-1, 1]` matching `tanh`'s output range, while `Discriminator` outputs a probability in `(0, 1)` via `sigmoid` for `nn.BCELoss()`."
      ],
      answerIndex: 2,
      explanation: "With `(x - 0.5) / 0.5`, MNIST pixels move from `[0, 1]` to `[-1, 1]`, matching `torch.tanh`'s range `(-1, 1)`. The Discriminator is a binary classifier whose output must be a valid probability $P(\\text{real} \\mid x) \\in (0, 1)$ for `nn.BCELoss()`, requiring `torch.sigmoid`. Options A and B misstate the normalisation range and activation outputs.",
      sourceSection: "## 4. Implementation of a simple GAN on MNIST"
    },
    {
      id: "08-q04",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "LeakyReLU & Dropout in GANs",
      difficulty: "medium",
      question: "Why do standard GAN architectures often use `nn.LeakyReLU(0.2)` rather than `nn.ReLU()` in their hidden layers, and why is `nn.Dropout(0.3)` commonly placed in the Discriminator?",
      options: [
        "`LeakyReLU(0.2)` preserves non-zero negative-side gradients from $D$ to $G$, while `Dropout(0.3)` regularises $D$ so it does not overpower $G$.",
        "`LeakyReLU(0.2)` bounds hidden activations symmetrically inside `(-0.2, 1.0)` to match `tanh`, while `Dropout(0.3)` accelerates $D$'s convergence toward `D_Loss = 0`.",
        "`LeakyReLU(0.2)` reduces effective parameter count by 20% to curb mode collapse, while `Dropout(0.3)` injects stochasticity into `G(z)` during the discriminator forward pass."
      ],
      answerIndex: 0,
      explanation: "Standard `ReLU` has zero gradient for negative inputs, which can starve `G` of gradient signal backpropagated through `D`; `LeakyReLU(0.2)` keeps a `0.2` negative slope. `Dropout(0.3)` weakens/regularises `D` to prevent memorisation of real images and maintain adversarial balance. Options B and C misstate `LeakyReLU`'s range/parameter effect and `Dropout`'s goal.",
      sourceSection: "## 4. Implementation of a simple GAN on MNIST"
    },
    {
      id: "08-q05",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Non-Saturating Generator Objective",
      difficulty: "hard",
      question: "In the theoretical min-max game, $G$ minimises $\\mathbb{E}_z[\\log(1 - D(G(z)))]$, yet in practice the Generator update step minimises $-\\mathbb{E}_z[\\log D(G(z))]$ via `BCELoss(D(x_fake), ones)`. Why is this reformulation preferred?",
      options: [
        "Because $\\log(1 - D(G(z)))$ is non-differentiable at the Nash equilibrium $D(G(z)) = 0.5$, whereas $-\\log D(G(z))$ remains smooth across the entire interval $(0, 1)$.",
        "Because early in training when $D(G(z)) \\approx 0$, $\\log(1 - D(G(z)))$ is nearly flat (vanishing gradients), whereas $-\\log D(G(z))$ provides much steeper gradients to train $G$.",
        "Because minimising $-\\log D(G(z))$ shifts the Nash equilibrium from $D^*(x) = 0.5$ to $D^*(x) = 1.0$, guaranteeing that $G$ eliminates mode collapse on multi-class datasets."
      ],
      answerIndex: 1,
      explanation: "When $G$ is initially poor, $D$ easily rejects fakes ($D(G(z)) \\approx 0$). Near `0`, the slope of $\\log(1 - p)$ is small (`-1`), giving weak gradients, whereas $-\\log(p)$ has slope $-1/p \\to -\\infty$, supplying strong early gradients while preserving the same fixed point. Option A is false (both are smooth on $(0, 1)$), and Option C is false (equilibrium remains $D^* = 0.5$ and mode collapse is not eliminated).",
      sourceSection: "## 3. Formulation and training strategy & ## 4. Implementation of a simple GAN on MNIST"
    },
    {
      id: "08-q06",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "GAN Flavours",
      difficulty: "medium",
      question: "Which option accurately pairs two well-known GAN variants with their defining architectural or training mechanisms?",
      options: [
        "**CycleGAN** progressively grows spatial resolution from $4 \\times 4$ to $1024 \\times 1024$; **ProGAN** performs unpaired image translation using cycle-consistency loss.",
        "**DCGAN** injects multi-scale style vectors via adaptive instance normalisation; **StyleGAN** replaces MLP layers with strided convolutions and `BatchNorm`.",
        "**CycleGAN** learns unpaired domain translation via cycle-consistency loss; **DCGAN** replaces MLPs with convolutional / transposed-convolutional layers and `BatchNorm`."
      ],
      answerIndex: 2,
      explanation: "CycleGAN enables unpaired image-to-image translation (e.g., horse $\\leftrightarrow$ zebra) via cycle-consistency loss; DCGAN introduces convolutional/transposed-convolutional generators and discriminators with BatchNorm; ProGAN progressively grows resolution; StyleGAN injects multi-scale style codes. Options A and B swap these definitions.",
      sourceSection: "## 6. Other GAN flavours"
    },
    {
      id: "08-q07",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Conditional GAN Design",
      difficulty: "hard",
      question: "In a Conditional GAN (cGAN), why must the conditioning label $c$ be fed into **both** $G(z, c)$ and $D(x, c)$ rather than only into $G(z, c)$?",
      options: [
        "If $D$ never sees $c$, $D(x)$ only judges whether $x$ looks like *any* real image, giving $G$ zero gradient penalty for ignoring $c$ and generating the easiest class.",
        "If $D$ never sees $c$, the Discriminator step cannot compute a 10-class cross-entropy classification loss alongside binary `BCELoss` to update the Discriminator's weights.",
        "Supplying $c$ to $D$ is only required to match the input tensor dimensionality of $G$ so both networks can share the same `Adam` optimiser state."
      ],
      answerIndex: 0,
      explanation: "Conditioning $D$ on $c$ forces $D(x, c)$ to verify both visual realism *and* consistency with label $c$. Without $c$ in $D$, $G$ can minimise `G_Loss` by ignoring $c$ completely and outputting any realistic digit. Option B confuses cGAN with auxiliary-classifier GANs (a standard cGAN still uses binary `BCELoss`), and Option C is false (`G` and `D` have different input widths and separate optimisers).",
      sourceSection: "## Conditional Generative Adversarial Networks (cGANs)"
    },
    {
      id: "08-q08",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Alternating Training & JSD",
      difficulty: "hard",
      question: "In a vanilla GAN, when the Discriminator reaches its theoretical optimum $D^*(x)$, what statistical divergence does the min-max objective reduce to, and why does this cause gradient issues early in training?",
      options: [
        "Forward KL divergence $D_{KL}(p_{\\text{data}} \\Vert{} p_G)$, which blows up to $+\\infty$ whenever $p_{\\text{data}}(x) > 0$ and destabilises Generator updates with exploding gradients.",
        "Jensen-Shannon Divergence $\\text{JSD}(p_{\\text{data}} \\Vert{} p_G)$, which saturates at $\\ln 2$ with zero gradient when $p_{\\text{data}}$ and $p_G$ have disjoint supports.",
        "Reverse KL divergence $D_{KL}(p_G \\Vert{} p_{\\text{data}})$, which stays smooth on disjoint supports but forces $G$ to average across every digit class into blurry outputs."
      ],
      answerIndex: 1,
      explanation: "At $D^*$, the vanilla GAN min-max objective equals $2\\,\\text{JSD}(p_{\\text{data}} \\Vert{} p_G) - \\ln 4$. Early in training, high-dimensional real and generated manifolds rarely overlap (disjoint supports), causing JSD to saturate at a constant $\\ln 2$ with zero gradient for $G$ if $D$ becomes overconfident. Option A misidentifies both the divergence and gradient behaviour (vanishing, not exploding), and Option C misidentifies the divergence and its effect.",
      sourceSection: "## 3. Formulation and training strategy"
    },
    {
      id: "08-q09",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Interpreting GAN Loss Curves",
      difficulty: "medium",
      question: "During vanilla MNIST GAN training (where `D_Loss = D_real_loss + D_fake_loss` sums two `BCELoss` terms and `G_Loss = BCELoss(D(G(z)), 1)`), `D_Loss` rises from `0.45` over the first 40 epochs and oscillates around `~1.35`, while `G_Loss` falls from `2.4` and oscillates around `~0.75`. What is the correct interpretation?",
      options: [
        "The Discriminator is diverging because its learning rate is too high; `D_Loss` rising indicates that `D`'s weights are exploding and training should be halted.",
        "Expected healthy adversarial progress: as $G$ improves, $D$'s task gets harder and both losses oscillate near equilibrium ($2\\ln 2 \\approx 1.39$, $\\ln 2 \\approx 0.69$).",
        "The Generator has plateaued in mode collapse because `G_Loss` failed to decrease monotonically toward `0.0` alongside `D_Loss`."
      ],
      answerIndex: 1,
      explanation: "In a zero-sum adversarial game, better samples from $G$ make $D$'s job harder, pushing `D_Loss` up toward $2\\ln 2 \\approx 1.386$ while `G_Loss` settles near $\\ln 2 \\approx 0.693$. Monotonic convergence of both losses to `0` is impossible in a balanced GAN. Options A and C misread healthy Nash-equilibrium oscillations as divergence or collapse.",
      sourceSection: "## 3. Formulation and training strategy"
    },
    {
      id: "08-q10",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Diagnosing Mode Collapse",
      difficulty: "medium",
      question: "After 100 epochs of unconditional MNIST GAN training, 64 random latent vectors $z \\sim \\mathcal{N}(0, I)$ decode into crisp, realistic digits—yet nearly all 64 are the digit `1`, even though `D_Loss` and `G_Loss` oscillate normally. What explains this?",
      options: [
        "Posterior collapse: the latent space collapsed onto the $\\mathcal{N}(0, I)$ prior because the Generator's implicit regularisation penalty overwhelmed pixel reconstruction.",
        "Discriminator dropout bias: `nn.Dropout(0.3)` randomly masked out features of 9 digit classes, forcing `D` to accept only the digit `1` as real.",
        "Mode collapse: $G$ discovered a narrow high-scoring mode that reliably fools $D$ and mapped broad regions of $z$ onto it, sacrificing distribution diversity."
      ],
      answerIndex: 2,
      explanation: "Mode collapse occurs when $G$ exploits a few realistic modes (like the simple digit `1`) that fool $D$, collapsing diverse $z$ vectors onto those modes because the vanilla GAN loss rewards fooling $D$ rather than covering every mode of $p_{\\text{data}}$. Option A describes VAE posterior collapse, and Option B mischaracterises `Dropout`.",
      sourceSection: "## 5. Pros and cons"
    },
    {
      id: "08-q11",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Overpowering Discriminator",
      difficulty: "hard",
      question: "Within 3 epochs of GAN training, `D_Loss` collapses to `0.001`, `G_Loss` climbs above `12.0`, and generated images remain pure static noise. What is the underlying failure mechanism?",
      options: [
        "The Discriminator overpowered $G$ too early, driving $D(G(z)) \\to 0$ with near-100% confidence, saturating its sigmoid and starving $G$ of informative gradients.",
        "The Generator's `tanh` output saturated at $\\pm 1$ on epoch 1, preventing `D` from computing valid gradients for `D_real_loss` and freezing both networks.",
        "The batch size is too large for `nn.BCELoss()` to balance real and fake terms, causing `D_optimiser` to skip updates on fake batches."
      ],
      answerIndex: 0,
      explanation: "When $D$ separates real and fake samples with near-perfect certainty ($D(x) \\approx 1, D(G(z)) \\approx 0$), `D_Loss` approaches `0` while $D$'s sigmoid saturates, producing flat, vanishing gradients for $G$ so $G$ never escapes random noise. Regularising $D$ (e.g., `Dropout`) or lowering $D$'s learning rate helps restore balance. Options B and C misidentify the cause.",
      sourceSection: "## 3. Formulation and training strategy & ## 5. Pros and cons"
    },
    {
      id: "08-q12",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Evaluating cGAN Convergence",
      difficulty: "medium",
      question: "Why is monitoring `D_Loss` and `G_Loss` curves alone insufficient to confirm that a Conditional GAN has converged successfully?",
      options: [
        "Because `D_Loss` sums real and fake losses together; simply plotting `D_real_loss` and `D_fake_loss` separately is sufficient to guarantee visual quality and class accuracy.",
        "Because healthy loss values can coexist with mode collapse, blurry digits, or ignored labels—visual inspection across all classes is required.",
        "Because in a well-trained cGAN, class conditioning removes adversarial uncertainty so `G_Loss` must drop to `0.0` before samples become recognisable."
      ],
      answerIndex: 1,
      explanation: "Adversarial losses only reflect the relative contest between $G$ and $D$, not absolute image sharpness, intra-class diversity, or whether generated images match the requested class $c$. Inspecting generated grids across all classes is essential. Option A is false (separate losses still cannot detect mode collapse or label-ignoring), and Option C is false (`G_Loss` does not drop to `0.0` at equilibrium).",
      sourceSection: "## 1. Train a conditional GAN"
    },
    {
      id: "08-q13",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Data Range vs Activation Mismatch",
      difficulty: "hard",
      question: "What happens during MNIST GAN training if real images remain normalised to `[-1, 1]` via `Normalize(0.5, 0.5)` while the `Generator`'s final activation is accidentally changed from `torch.tanh` to `torch.sigmoid`?",
      options: [
        "Training converges normally after a few epochs because `Discriminator`'s `LeakyReLU(0.2)` and `Dropout(0.3)` layers rescale `[-1, 1]` and `(0, 1)` onto a shared scale.",
        "`Generator` still matches the `-1` background by driving pre-activations to $-\\infty$, but `BCELoss` in `G_train` outputs `NaN` due to saturated `sigmoid` gradients.",
        "`Generator` cannot output negative pixels (like MNIST's `-1` background), so `Discriminator` trivially separates real from fake by pixel sign and collapses training."
      ],
      answerIndex: 2,
      explanation: "`torch.sigmoid` is strictly bounded in `(0, 1)`, whereas `Normalize(0.5, 0.5)` maps MNIST's black background to `-1`. Because `G` is mathematically incapable of generating negative pixels, `D` trivially distinguishes real from fake by pixel sign alone, driving `D_Loss -> 0` and starving `G` of useful gradients. Option A is false (`LeakyReLU`/`Dropout` cannot repair a support mismatch), and Option B is false (`sigmoid` approaches `0`, never `-1`).",
      sourceSection: "## 4. Implementation of a simple GAN on MNIST & ## 1. Train a conditional GAN"
    },
    {
      id: "08-q14",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Vanilla GAN Shape Trace",
      difficulty: "medium",
      question: "Trace one vanilla MNIST GAN step with `x` of shape `(64, 1, 28, 28)` and `z` of shape `(64, 128)`:\n```python\n# Generator: 128 -> 256 -> 512 -> 1024 -> 784\n# Discriminator: 784 -> 1024 -> 512 -> 256 -> 1\nx_fake = G(z)\nd_fake = D(x_fake.detach())\ny_fake = torch.zeros(x.shape[0], 1)\n```\nWhat are the shapes of `x_fake`, `d_fake`, and `y_fake` (and why must `y_fake` be 2D rather than `(64,)`)?",
      options: [
        "`x_fake`: `(64, 1, 28, 28)`, `d_fake`: `(64, 1)`, `y_fake`: `(64, 1)`",
        "`x_fake`: `(64, 784)`, `d_fake`: `(64,)`, `y_fake`: `(64, 1)`",
        "`x_fake`: `(64, 784)`, `d_fake`: `(64, 1)`, `y_fake`: `(64, 1)`"
      ],
      answerIndex: 2,
      explanation: "`G` ends in `Linear(1024, 784)`, returning flattened `(64, 784)`. `D` ends in `Linear(256, 1)` + `sigmoid`, preserving the trailing size-1 axis as `(64, 1)`. `y_fake` must match `(64, 1)` so `nn.BCELoss()` compares element-wise without shape-mismatch errors or unintended broadcasting. Option A wrongly assumes 4D image output from the MLP Generator; Option B drops the trailing dimension of `d_fake`.",
      sourceSection: "## 4. Implementation of a simple GAN on MNIST"
    },
    {
      id: "08-q15",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "cGAN Generator Shape Trace",
      difficulty: "medium",
      question: "Trace the `cGAN Generator` below for `z` of shape `(64, 128)` and one-hot `label` of shape `(64, 10)`:\n```python\nclass Generator(nn.Module):\n    def __init__(self, g_input_dim=128, g_output_dim=784, num_classes=10):\n        super().__init__()\n        self.fc1 = nn.Linear(g_input_dim + num_classes, 256)\n        self.fc2 = nn.Linear(256, 512)\n        self.fc3 = nn.Linear(512, 1024)\n        self.fc4 = nn.Linear(1024, g_output_dim)\n    def forward(self, z, label):\n        z_cat = torch.cat([z, label], 1)\n        x = F.leaky_relu(self.fc1(z_cat), 0.2)\n        x = F.leaky_relu(self.fc2(x), 0.2)\n        x = F.leaky_relu(self.fc3(x), 0.2)\n        return torch.tanh(self.fc4(x))\n```\nWhat are the shapes of `z_cat` and the returned tensor?",
      options: [
        "`z_cat`: `(64, 138)`, output: `(64, 784)`",
        "`z_cat`: `(74, 128)`, output: `(64, 784)`",
        "`z_cat`: `(64, 138)`, output: `(64, 794)`"
      ],
      answerIndex: 0,
      explanation: "`torch.cat([z, label], 1)` concatenates along the feature axis (`dim=1`), yielding `(64, 128 + 10) = (64, 138)`. The linear layers map `138 -> 256 -> 512 -> 1024 -> 784`, returning `(64, 784)`. Option B adds along `dim=0` (which would actually crash), and Option C mistakenly adds `num_classes` to `g_output_dim`.",
      sourceSection: "## 1. Train a conditional GAN"
    },
    {
      id: "08-q16",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "cGAN Discriminator Shape Trace",
      difficulty: "medium",
      question: "Trace the `cGAN Discriminator` below for flattened images `x` of shape `(32, 784)` and one-hot `label` of shape `(32, 10)`:\n```python\nclass Discriminator(nn.Module):\n    def __init__(self, d_input_dim=784, num_classes=10):\n        super().__init__()\n        self.fc1 = nn.Linear(d_input_dim + num_classes, 1024)\n        self.fc2 = nn.Linear(1024, 512)\n        self.fc3 = nn.Linear(512, 256)\n        self.fc4 = nn.Linear(256, 1)\n    def forward(self, x, label):\n        x_cat = torch.cat([x, label], 1)\n        ...\n        return torch.sigmoid(self.fc4(x))\n```\nWhat are the shapes of `x_cat`, the output of `self.fc2`, and the final returned tensor?",
      options: [
        "`(32, 784)`, `(32, 512)`, `(32, 10)`",
        "`(32, 794)`, `(32, 512)`, `(32, 1)`",
        "`(32, 794)`, `(32, 256)`, `(32, 1)`"
      ],
      answerIndex: 1,
      explanation: "`torch.cat([x, label], 1)` gives `(32, 784 + 10) = (32, 794)`. `fc1` outputs `(32, 1024)`, `fc2` outputs `(32, 512)`, `fc3` outputs `(32, 256)`, and `fc4` outputs `(32, 1)`. Option A omits concatenation and assumes 10-class output; Option C reports `fc3`'s output instead of `fc2`'s.",
      sourceSection: "## 1. Train a conditional GAN"
    },
    {
      id: "08-q17",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "cGAN D_train Tensor Shapes",
      difficulty: "medium",
      question: "In the cGAN discriminator training step below, the DataLoader yields `x` of shape `(64, 1, 28, 28)` and integer class labels `cond` of shape `(64,)` (`0..9`), and `D` is a binary Discriminator ending in `nn.Linear(256, 1)` followed by `torch.sigmoid`:\n```python\nbs = x.shape[0]\nidx = cond.view(bs, 1)\nc = torch.zeros(bs, 10)\nc.scatter_(1, idx, 1)\nx_real, y_real = x.view(-1, 28*28), torch.ones(bs, 1)\nD_output = D(x_real, c)\n```\nWhat are the shapes of `idx`, `c`, `x_real`, and `D_output`?",
      options: [
        "`idx`: `(64, 10)`, `c`: `(64, 10)`, `x_real`: `(64, 784)`, `D_output`: `(64, 1)`",
        "`idx`: `(64, 1)`, `c`: `(64, 10)`, `x_real`: `(64, 1, 784)`, `D_output`: `(64, 10)`",
        "`idx`: `(64, 1)`, `c`: `(64, 10)`, `x_real`: `(64, 784)`, `D_output`: `(64, 1)`"
      ],
      answerIndex: 2,
      explanation: "`cond.view(bs, 1)` reshapes `(64,)` into `(64, 1)` as required by `scatter_` along `dim=1`. `c` has shape `(64, 10)`. `x.view(-1, 28*28)` flattens `(64, 1, 28, 28)` to `(64, 784)`. `D(x_real, c)` outputs a binary probability per sample of shape `(64, 1)`. Option A gives `idx` the wrong width; Option B keeps an extra dim on `x_real` and uses 10 outputs for `D`.",
      sourceSection: "## 1. Train a conditional GAN"
    },
    {
      id: "08-q18",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Concatenation Axis & One-Hot Mismatches",
      difficulty: "hard",
      question: "In a 10-class cGAN `Generator` (`self.fc1 = nn.Linear(138, 256)`), `z` has shape `(64, 128)` and raw integer DataLoader labels `cond` have shape `(64,)`. What happens if you skip one-hot encoding and run `z_cat = torch.cat([z, cond.unsqueeze(1)], dim=1)` followed by `self.fc1(z_cat)`?",
      options: [
        "`torch.cat` succeeds with shape `(64, 129)`, then `self.fc1(z_cat)` raises a `RuntimeError` (`129 != 138`)—and scalar `0..9` wrongly imposes ordinality.",
        "`torch.cat` immediately raises a `RuntimeError` because `cond.unsqueeze(1)` has `int64` dtype and cannot be concatenated with `float32` tensor `z`.",
        "`torch.cat` broadcasts `cond.unsqueeze(1)` across all `10` class slots to produce `(64, 138)`, so `self.fc1` runs without error but collapses all classes."
      ],
      answerIndex: 0,
      explanation: "`cond.unsqueeze(1)` has shape `(64, 1)`, so concatenating with `(64, 128)` along `dim=1` succeeds and yields `(64, 129)` (PyTorch promotes `int64` + `float32` to `float32`). Passing `(64, 129)` into `Linear(138, 256)` immediately throws a `RuntimeError` (`129 != 138`); conceptually, feeding scalar `0..9` also imposes an artificial ordinal ordering on categorical classes. Option B is false (`torch.cat` promotes dtypes automatically), and Option C is false (`torch.cat` never broadcasts).",
      sourceSection: "## 1. Train a conditional GAN"
    },
    {
      id: "08-q19",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "Vanilla Generator Parameter Count",
      difficulty: "medium",
      question: "How many total trainable parameters are in the vanilla MNIST `Generator` below (PyTorch default `bias=True` for `nn.Linear`)?\n```python\nclass Generator(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.fc1 = nn.Linear(128, 256)\n        self.fc2 = nn.Linear(256, 512)\n        self.fc3 = nn.Linear(512, 1024)\n        self.fc4 = nn.Linear(1024, 784)\n        self.act = nn.LeakyReLU(0.2)\n```",
      options: [
        "`1,493,520`",
        "`1,490,944`",
        "`1,460,225`"
      ],
      answerIndex: 0,
      explanation: "`LeakyReLU` and `tanh` have `0` params:\n- `fc1`: $128 \\times 256 + 256 = 32,768 + 256 = 33,024$\n- `fc2`: $256 \\times 512 + 512 = 131,072 + 512 = 131,584$\n- `fc3`: $512 \\times 1024 + 1024 = 524,288 + 1,024 = 525,312$\n- `fc4`: $1024 \\times 784 + 784 = 802,816 + 784 = 803,600$\nTotal $= 33,024 + 131,584 + 525,312 + 803,600 = 1,493,520$. Option B omits all `2,576` bias parameters (`1,490,944`), and Option C (`1,460,225`) is the Discriminator's parameter count.",
      sourceSection: "## 4. Implementation of a simple GAN on MNIST"
    },
    {
      id: "08-q20",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "Vanilla Discriminator Parameter Count",
      difficulty: "medium",
      question: "How many total trainable parameters are in the vanilla MNIST `Discriminator` below (PyTorch default `bias=True` for `nn.Linear`)?\n```python\nclass Discriminator(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.fc1 = nn.Linear(784, 1024)\n        self.fc2 = nn.Linear(1024, 512)\n        self.fc3 = nn.Linear(512, 256)\n        self.fc4 = nn.Linear(256, 1)\n        self.act = nn.LeakyReLU(0.2)\n        self.dropout = nn.Dropout(0.3)\n```",
      options: [
        "`1,458,432`",
        "`1,460,225`",
        "`1,493,520`"
      ],
      answerIndex: 1,
      explanation: "`LeakyReLU`, `Dropout`, and `Sigmoid` each have `0` trainable params:\n- `fc1`: $784 \\times 1024 + 1024 = 802,816 + 1,024 = 803,840$\n- `fc2`: $1024 \\times 512 + 512 = 524,288 + 512 = 524,800$\n- `fc3`: $512 \\times 256 + 256 = 131,072 + 256 = 131,328$\n- `fc4`: $256 \\times 1 + 1 = 257$\nTotal $= 803,840 + 524,800 + 131,328 + 257 = 1,460,225$. Option A omits all `1,793` bias parameters (`1,458,432`), and Option C (`1,493,520`) is the Generator's parameter count.",
      sourceSection: "## 4. Implementation of a simple GAN on MNIST"
    },
    {
      id: "08-q21",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "cGAN Conditioning Parameter Overhead",
      difficulty: "hard",
      question: "Converting an unconditional MLP GAN into a 10-class cGAN concatenates a 10-dim one-hot vector to the inputs of both networks (default `bias=True`):\n```python\n# Generator fc1: Linear(128, 256) -> Linear(138, 256)\n# Discriminator fc1: Linear(784, 1024) -> Linear(794, 1024)\n```\nHow many **additional** trainable parameters are added across `G` and `D` combined?",
      options: [
        "`14,080`",
        "`10,240`",
        "`12,800`"
      ],
      answerIndex: 2,
      explanation: "Increasing `in_features` while keeping `out_features` fixed adds **zero** new bias parameters:\n- Extra weights in `G.fc1`: $10 \\times 256 = 2,560$\n- Extra weights in `D.fc1`: $10 \\times 1024 = 10,240$\nTotal added $= 2,560 + 10,240 = 12,800$. Option A erroneously adds `256 + 1024 = 1,280` extra biases (`14,080`), and Option B counts only `D.fc1`.",
      sourceSection: "## 1. Train a conditional GAN"
    },
    {
      id: "08-q22",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "Compact cGAN Combined Parameter Count",
      difficulty: "hard",
      question: "How many total trainable parameters are across **both** the compact conditional Generator and Discriminator below (`z_dim=32, img_dim=64, num_classes=4`, default `bias=True` unless explicitly set to `False`)?\n```python\nG = nn.Sequential(\n    nn.Linear(32 + 4, 64), nn.LeakyReLU(0.2),\n    nn.Linear(64, 64), nn.Tanh()\n)\nD = nn.Sequential(\n    nn.Linear(64 + 4, 128, bias=False), nn.LeakyReLU(0.2), nn.Dropout(0.3),\n    nn.Linear(128, 32), nn.LeakyReLU(0.2), nn.Dropout(0.3),\n    nn.Linear(32, 1), nn.Sigmoid()\n)\n```",
      options: [
        "`19,521`",
        "`19,393`",
        "`19,232`"
      ],
      answerIndex: 1,
      explanation: "- **Generator (`G`):** `Linear(36, 64)` $= 36 \\times 64 + 64 = 2,368$; `Linear(64, 64)` $= 64 \\times 64 + 64 = 4,160$ (`G` subtotal $= 6,528$).\n- **Discriminator (`D`):** `Linear(68, 128, bias=False)` $= 68 \\times 128 = 8,704$; `Linear(128, 32)` $= 128 \\times 32 + 32 = 4,128$; `Linear(32, 1)` $= 32 \\times 1 + 1 = 33$ (`D` subtotal $= 12,865$).\n- `LeakyReLU`, `Dropout`, `Tanh`, `Sigmoid`: `0` params each.\nCombined total $= 6,528 + 12,865 = 19,393$. Option A misses `bias=False` on `D`'s first layer (`+128`), and Option C omits all `161` bias parameters (`19,232`).",
      sourceSection: "## 1. Train a conditional GAN"
    },
    {
      id: "08-q23",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Missing .detach() in D_train",
      difficulty: "hard",
      question: "In the cGAN discriminator training step below (`criterion = nn.BCELoss()`), `.detach()` was omitted on `x_fake`:\n```python\nz = torch.randn(bs, z_dim).to(device)\nx_fake = G(z, c)\nD_output = D(x_fake, c)  # <-- missing .detach()\nD_fake_loss = criterion(D_output, y_fake)\nD_loss = D_real_loss + D_fake_loss\nD_loss.backward()\nD_optimiser.step()\n```\nAssuming `D_optimiser` was initialised with `D.parameters()` only, what is the exact consequence?",
      options: [
        "`D_loss.backward()` backpropagates through `G`, wasting compute/memory and populating `G`'s `.grad` buffers with discriminator-objective gradients (risking corruption if `G`'s grads aren't zeroed).",
        "`D_optimiser.step()` updates both `D`'s weights and `G`'s weights simultaneously in the direction of minimising `D_loss`, immediately collapsing `G`.",
        "The subsequent call to `G_train` raises a `RuntimeError` about freeing the computation graph twice, even though `G_train` samples a fresh `z` and runs `G(z)`."
      ],
      answerIndex: 0,
      explanation: "Without `.detach()`, `x_fake` stays attached to `G`'s autograd graph, so `D_loss.backward()` traverses `G` and accumulates gradients in `G`'s `.grad` tensors (wasting compute/memory and risking corruption if `G_optimiser.zero_grad()` is misplaced). Option B is false because `D_optimiser` only holds `D.parameters()`, so `D_optimiser.step()` never mutates `G`'s weights. Option C is false because `G_train` builds a brand-new computation graph on a fresh `G(z)` forward pass.",
      sourceSection: "## 4. Implementation of a simple GAN on MNIST & ## 1. Train a conditional GAN"
    },
    {
      id: "08-q24",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Accidental .detach() in G_train",
      difficulty: "medium",
      question: "A developer implements a cGAN generator step `G_train` (`criterion = nn.BCELoss()`, with `requires_grad=True` on `D`'s parameters) and accidentally leaves `.detach()` on `x_fake`:\n```python\ndef G_train(x):\n    G.train()\n    G_optimiser.zero_grad()\n    z = torch.randn(bs, z_dim).to(device)\n    x_fake = G(z, c)\n    y = torch.ones(bs, 1).to(device)\n    D_output = D(x_fake.detach(), c)  # <-- bug\n    G_loss = criterion(D_output, y)\n    G_loss.backward()\n    G_optimiser.step()\n```\nWhat happens during training?",
      options: [
        "`G_loss.backward()` raises a `RuntimeError` because `D_output` no longer requires gradients when `x_fake` is detached.",
        "`.detach()` cuts the autograd graph to `G`, so `G` receives no gradients and never updates while `D`'s `.grad` buffers still populate.",
        "`G` trains faster with lower memory usage because `G_loss.backward()` skips the Discriminator layers and updates `G` directly from `y`."
      ],
      answerIndex: 1,
      explanation: "Because `D`'s own parameters still have `requires_grad=True`, `D_output` still requires gradients and `G_loss.backward()` runs without crashing—populating `D`'s `.grad` buffers (unused by `G_optimiser`) while stopping at `x_fake.detach()`. Thus `G.parameters()` stay at `grad = None` and `G` never learns. Option A is false (`D_output.requires_grad` is still `True`), and Option C is false.",
      sourceSection: "## 4. Implementation of a simple GAN on MNIST & ## 1. Train a conditional GAN"
    },
    {
      id: "08-q25",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Wrong Target Label in G_train",
      difficulty: "hard",
      question: "Spot the bug in the GAN generator training step below (where `criterion = nn.BCELoss()` and `D` outputs $P(\\text{real} \\mid x) \\in (0, 1)$):\n```python\ndef G_train(x):\n    G.train()\n    G_optimiser.zero_grad()\n    bs = x.shape[0]\n    z = torch.randn(bs, z_dim).to(device)\n    x_fake = G(z)\n    y = torch.zeros(bs, 1).to(device)  # <-- bug\n    G_loss = criterion(D(x_fake), y)\n    G_loss.backward()\n    G_optimiser.step()\n```\nHow does setting `y = torch.zeros(bs, 1)` alter the optimisation dynamics?",
      options: [
        "It switches `G_train` to the original saturating objective $\\log(1 - D(G(z)))$, so `G` still learns to generate digits but converges more slowly early on.",
        "It forces `D`'s weights to classify real images as `0` because `G_loss.backward()` backpropagates the zero target through `D`'s parameters.",
        "It trains `G` to minimise $-\\log(1 - D(G(z)))$, actively pushing $D(G(z)) \\to 0$ so `G` cooperates with `D` to generate obvious non-digits instead of fooling `D`."
      ],
      answerIndex: 2,
      explanation: "`BCELoss(D(x_fake), 0)` computes $-\\log(1 - D(G(z)))$, which is *minimised* when $D(G(z)) \\to 0$ (classified as fake!). Thus `G` learns to make its outputs as obviously fake as possible rather than fooling `D` (`y = torch.ones`). Option A misses the minus sign (`BCELoss` minimises $-\\log(1-p)$, the opposite of minimising $+\\log(1-p)$), and Option B is false (`G_optimiser` does not step `D`).",
      sourceSection: "## 4. Implementation of a simple GAN on MNIST"
    },
    {
      id: "08-q26",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Mismatched Conditioning Labels in cGAN",
      difficulty: "medium",
      question: "Spot the bug in the fake-batch section of a 10-class cGAN discriminator step below (`criterion = nn.BCELoss()`):\n```python\nc_gen = one_hot(torch.randint(0, 10, (bs, 1))).to(device)\nz = torch.randn(bs, z_dim).to(device)\nx_fake = G(z, c_gen)\n\nc_disc = one_hot(torch.randint(0, 10, (bs, 1))).to(device)\nD_output = D(x_fake.detach(), c_disc)\nD_fake_loss = criterion(D_output, y_fake)\n```\nHow does sampling a separate `c_disc` break conditional training, and what is the fix?",
      options: [
        "`c_disc` blocks `D_fake_loss.backward()` from updating `D`'s label weights because `c_disc` is disconnected from `G`'s graph; fix by removing `.detach()` on `x_fake`.",
        "`c_disc` doubles the effective batch size evaluated by `D`, making `D_fake_loss` outweigh `D_real_loss` by `2x`; fix by scaling `D_fake_loss` by `0.5`.",
        "`D` sees ~90% label-mismatched fake pairs and can reject fakes by mismatch alone instead of visual realism; fix by passing `c_gen` into `D(x_fake.detach(), c_gen)`."
      ],
      answerIndex: 2,
      explanation: "`G` generated `x_fake` conditioned on `c_gen`, yet `D` evaluates `x_fake` with an unrelated label `c_disc` (~90% mismatched), letting `D` reject fakes via label mismatch rather than refining its visual realism boundary for matched pairs (and if repeated in `G_train`, `G` receives corrupted class gradients). Passing the same `c_gen` to both `G` and `D` fixes this. Option A is false (`D` still updates its label weights, and removing `.detach()` introduces a graph bug), and Option B is false (batch size is unchanged).",
      sourceSection: "## 1. Train a conditional GAN"
    }
  ]
});

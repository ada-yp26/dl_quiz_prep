window.QUIZ_BANK = window.QUIZ_BANK || [];
window.QUIZ_BANK.push({
  moduleId: "09",
  moduleTitle: "09 - Diffusion Models",
  sourceFiles: [
    "notes_md/Day08-Diffusion_Models_morning_solutions.md",
    "notes_md/Day08-Diffusion_Models_afternoon_solutions.md"
  ],
  questions: [
    {
      id: "09-q01",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Iterative Denoising Trade-offs",
      difficulty: "medium",
      question: "Why do DDPMs decompose image generation into $T$ small iterative denoising transitions rather than learning a single-step map from $x_T \\sim \\mathcal{N}(0, I)$ to $x_0$, and what trade-off does this create?",
      options: [
        "Small reverse steps stay approximately Gaussian, enabling stable MSE training and sharp, diverse samples at the cost of slow $T$-step sampling.",
        "Iterative denoising eliminates the need for convolutional architectures or time embeddings, allowing a lightweight MLP to generate sharp samples faster than single-pass GANs.",
        "Breaking generation into $T$ steps lets the model jointly train an adversarial Discriminator at each timestep, reducing memory usage while preserving one-shot inference speed."
      ],
      answerIndex: 0,
      explanation: "When forward noise increments $\\beta_t$ are small, each reverse conditional $p_\\theta(x_{t-1} \\mid x_t)$ is well approximated by a Gaussian, allowing stable MSE noise-prediction training with high sample fidelity and less mode collapse than GANs. The main trade-off is slow inference, requiring $T$ sequential U-Net evaluations (e.g., 1,000). Options B and C misstate the architecture, training objective, and sampling speed.",
      sourceSection: "## 1. *Why* use diffusion models?"
    },
    {
      id: "09-q02",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Closed-Form Forward Diffusion",
      difficulty: "medium",
      question: "In DDPMs, the forward process can be written in closed form as $x_t = \\sqrt{\\bar\\alpha_t} x_0 + \\sqrt{1 - \\bar\\alpha_t} \\epsilon$ ($\\epsilon \\sim \\mathcal{N}(0, I)$, $\\alpha_t = 1 - \\beta_t$, $\\bar\\alpha_t = \\prod_{i=1}^t \\alpha_i$). Why is this closed-form expression essential during training?",
      options: [
        "It enables backpropagation through the forward noise schedule so $\\beta_1, \\dots, \\beta_T$ can be learned jointly with the U-Net weights during every training batch.",
        "It jumps directly from $x_0$ to any random per-sample timestep $t$ in $O(1)$ without $t$ sequential noising steps, using zero trainable parameters.",
        "It guarantees that $x_t$ stays bounded inside $[-1, 1]$ across all timesteps $t \\in [0, T-1]$, eliminating the need for `torch.clamp` during reverse sampling."
      ],
      answerIndex: 1,
      explanation: "Because sums of independent Gaussians remain Gaussian, $x_t$ can be sampled directly from $x_0$ and $\\epsilon$ for any random $t$ in a single vectorised step—critical for mini-batch training where each image gets an independent random $t$. Option A is false (the forward variance schedule is fixed, not trained), and Option C is false (Gaussian noise is unbounded, so `torch.clamp` is still used at sampling).",
      sourceSection: "## 2. *What* are diffusion models?"
    },
    {
      id: "09-q03",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Noise Prediction & Time Conditioning",
      difficulty: "hard",
      question: "During DDPM training, what target does the denoising U-Net $\\epsilon_\\theta(x_t, t)$ minimise MSE against, and why must a timestep embedding `t_embed` (computed via sinusoidal positional embeddings of $t$) be injected into every convolutional block?",
      options: [
        "It minimises MSE against the clean image $x_0$ directly, and `t_embed` rescales the U-Net's learning rate dynamically for each sample's noise level inside `Adam`.",
        "It minimises MSE against the forward variance $\\beta_t$, and `t_embed` encodes the spatial pixel coordinates $(h, w)$ needed for `ConvTranspose2d` upsampling.",
        "It predicts the added Gaussian noise $\\epsilon$ ($\\Vert \\epsilon - \\epsilon_\\theta(x_t, t) \\Vert^2$), and `t_embed` tells the shared U-Net which noise level $t$ it is denoising."
      ],
      answerIndex: 2,
      explanation: "One shared U-Net denoises all $T$ corruption levels; injecting `t_embed` into every `ConvBlock` lets the network adapt its features to whether $x_t$ has light noise ($t \\approx 10$) or near-pure noise ($t \\approx 950$), while minimising $\\Vert \\epsilon - \\epsilon_\\theta(x_t, t) \\Vert^2$. Options A and B misstate both the regression target and the role of `t_embed`.",
      sourceSection: "## 2. *What* are diffusion models?"
    },
    {
      id: "09-q04",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Reverse Process & Langevin Dynamics",
      difficulty: "hard",
      question: "In the DDPM reverse update $x_{t-1} = \\frac{1}{\\sqrt{\\alpha_t}}\\left(x_t - \\frac{1 - \\alpha_t}{\\sqrt{1 - \\bar\\alpha_t}} \\epsilon_\\theta(x_t, t)\\right) + \\sigma_t z$, why do we add fresh noise $\\sigma_t z$ ($z \\sim \\mathcal{N}(0, I)$) for $t > 0$ yet set $z = 0$ at $t = 0$?",
      options: [
        "Adding $\\sigma_t z$ for $t > 0$ mirrors Langevin dynamics to preserve sample variance and avoid collapsing to blurry means, while $z = 0$ at $t = 0$ keeps the final image clean.",
        "Adding $\\sigma_t z$ for $t > 0$ compensates for the bias introduced by `torch.clamp(x, -1, 1)`, while setting $z = 0$ at $t = 0$ is optional because $\\sigma_0$ is already zero.",
        "Adding $\\sigma_t z$ for $t > 0$ is required so `GroupNorm` receives non-zero spatial variance at every layer, while $z = 0$ at $t = 0$ disables `SiLU` saturation on the last step."
      ],
      answerIndex: 0,
      explanation: "Stochasticity ($+\\sigma_t z$ for $t > 0$) follows Langevin-like dynamics so reverse trajectories maintain proper variance and sample diversity instead of collapsing toward averaged modes; at $t = 0$ (where $\\sigma_0 = \\sqrt{\\beta_0} > 0$), adding noise would directly corrupt the finished output, so $z = 0$. Options B and C misstate the role of $\\sigma_t z$ and falsely claim $\\sigma_0 = 0$.",
      sourceSection: "## 2. *What* are diffusion models?"
    },
    {
      id: "09-q05",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Manifold Hypothesis & Score-Based Models",
      difficulty: "hard",
      question: "How does the **Manifold Hypothesis** explain why score-based and diffusion models must perturb training data across multiple Gaussian noise scales rather than estimating $\\nabla_x \\log p(x)$ on clean data alone?",
      options: [
        "Clean images have zero pixel variance along their borders, so estimating $\\nabla_x \\log p(x)$ directly causes `Conv2d` kernels to collapse unless multi-scale noise augments border pixels.",
        "Data lies on a thin manifold where $p(x) \\approx 0$ and $\\nabla_x \\log p(x)$ is undefined off-manifold; multi-scale noise fills ambient space so scores are well-defined.",
        "Natural images are uniformly spread across high-dimensional pixel space, so multi-scale noise is required only to shrink the effective dimensionality before computing `SinusoidalPositionEmbeddings`."
      ],
      answerIndex: 1,
      explanation: "If real data concentrates on a low-dimensional manifold inside high-dimensional pixel space, almost any random initialisation $x_T$ lies off-manifold where $p(x) = 0$ and $\\nabla_x \\log p(x)$ is undefined or unreliable. Perturbing data across increasing Gaussian noise scales smooths density throughout ambient space so score/denoising gradients consistently point back toward the manifold. Options A and C misstate the Manifold Hypothesis.",
      sourceSection: "## 3. Score-based models"
    },
    {
      id: "09-q06",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "DDIM, Cold Diffusion & Score-Based Models",
      difficulty: "medium",
      question: "Which option accurately distinguishes **DDIM**, **Cold Diffusion**, and **Score-Based Models**?",
      options: [
        "**DDIM** replaces Gaussian noise with deterministic blurring; **Cold Diffusion** accelerates sampling via deterministic trajectories; **Score-Based Models** train an adversarial critic.",
        "**DDIM** requires $10\\times$ more reverse steps than DDPM for stability; **Cold Diffusion** operates only in VAE latent space; **Score-Based Models** predict discrete pixel classes.",
        "**DDIM** enables faster deterministic sampling in fewer steps; **Cold Diffusion** uses deterministic non-Gaussian corruptions (e.g., blur/masking); **Score-Based Models** estimate $\\nabla_x \\log p(x)$."
      ],
      answerIndex: 2,
      explanation: "DDIM (Denoising Diffusion Implicit Models) reformulates reverse sampling deterministically so far fewer steps are needed; Cold Diffusion replaces Gaussian noise with arbitrary deterministic degradations (blur, masking, pixelation); Score-Based Models directly train a network to estimate $\\nabla_x \\log p(x)$. Options A and B swap or misstate these definitions.",
      sourceSection: "## 2. *What* are diffusion models? & ## 3. Score-based models"
    },
    {
      id: "09-q07",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "GroupNorm vs BatchNorm2d in DDPM",
      difficulty: "hard",
      question: "In a DDPM denoising U-Net (following Ho et al.), `nn.GroupNorm(8, out_c)` is used inside each convolutional block instead of `nn.BatchNorm2d(out_c)`. Why is `GroupNorm` better suited to diffusion models?",
      options: [
        "Diffusion batches mix random timesteps $t$ (incompatible noise statistics) and use small inference batches; `GroupNorm` normalises per sample independently of batch size.",
        "`GroupNorm(8, out_c)` cuts the number of trainable normalisation parameters by a factor of `8` compared to `BatchNorm2d(out_c)`, reducing overfitting on small datasets like MNIST.",
        "`BatchNorm2d` running statistics cannot be frozen with `model.eval()` across 1,000 iterative reverse steps, whereas `GroupNorm` updates its running mean and variance monotonically with $t$."
      ],
      answerIndex: 0,
      explanation: "A single DDPM mini-batch mixes nearly clean images ($t \\approx 5$) with near-pure noise ($t \\approx 990$), so averaging statistics across the batch (`BatchNorm2d`) conflates incompatible noise distributions—and small inference batches (even `B=1`) break batch statistics. `GroupNorm` normalises per sample across channel groups, making it batch-size independent. Option B is false (both have $2 \\cdot C_{\\text{out}}$ affine params), and Option C is false (`GroupNorm` has no running statistics).",
      sourceSection: "## 2. Fine-tuning our model"
    },
    {
      id: "09-q08",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Residual Connections in DDPM U-Net",
      difficulty: "hard",
      question: "In the DDPM U-Net blocks below, internal residual connections are added to both `EncBlock` and `DecBlock`:\n```python\n# EncBlock.forward(x, t_embed):\nh = self.conv_block2(self.conv_block1(x, t_embed), t_embed)  # in_c -> out_c\nh = h + self.res(x)                                          # self.res = nn.Conv2d(in_c, out_c, 1)\nreturn h, self.pool(h)\n\n# DecBlock.forward(x, s, t_embed):\nx = self.up(x)                                               # ConvTranspose2d(in_c, out_c, 2, 2)\nh = torch.cat([x, s], dim=1)                                 # 2*out_c channels\nh = self.conv_block2(self.conv_block1(h, t_embed), t_embed)  # 2*out_c -> out_c\nreturn h + x\n```\nWhy does `EncBlock` require a `1 x 1` convolution (`self.res`) whereas `DecBlock` needs **no** `1 x 1` convolution?",
      options: [
        "In `EncBlock`, `x` has `in_c` channels while `h` has `out_c` (requiring `1x1` projection), whereas in `DecBlock`, `self.up(x)` already maps `in_c -> out_c` so `h + x` matches.",
        "In `EncBlock`, `MaxPool2d(2)` halves `h`'s spatial dimensions before the residual add, whereas in `DecBlock`, `ConvTranspose2d` keeps `in_c` channels unchanged across the skip.",
        "In `EncBlock`, `GroupNorm(8, out_c)` permutes channel groups between `conv_block1` and `conv_block2`, whereas in `DecBlock`, concatenating skip `s` aligns channels to `in_c`."
      ],
      answerIndex: 0,
      explanation: "In `EncBlock`, input `x` has `in_c` channels while `h` after `conv_block2` has `out_c` channels (at the same `H x W` before `MaxPool2d`), so `Conv2d(in_c, out_c, 1)` aligns channel counts for `h += self.res(x)`. In `DecBlock`, `x = self.up(x)` (`ConvTranspose2d(in_c, out_c, 2, 2)`) already outputs `(B, out_c, 2H, 2W)`, matching `h` directly with zero extra parameters. Option B is false (`h += self.res(x)` occurs before `MaxPool2d` and `ConvTranspose2d` maps `in_c -> out_c`), and Option C is false (`GroupNorm` preserves channel ordering).",
      sourceSection: "## 2. Fine-tuning our model"
    },
    {
      id: "09-q09",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Cosine vs Linear Variance Schedule",
      difficulty: "medium",
      question: "When inspecting forward-diffused MNIST images across $t = 0 \\dots 999$, what structural flaw of the **linear** variance schedule does the **cosine** variance schedule address?",
      options: [
        "The linear schedule adds too little noise across $[0, T]$, leaving recognisable digit outlines at $t = 999$ that mismatch the $\\mathcal{N}(0, I)$ sampling prior.",
        "The linear schedule drives $\\bar\\alpha_t \\to 0$ well before $t = T$ (wasting late steps on pure noise), whereas cosine spreads corruption smoothly across $[0, T]$.",
        "The linear schedule allows $\\beta_t$ to turn negative for $t > 500$, causing reverse diffusion steps to amplify pixel variance instead of denoising."
      ],
      answerIndex: 1,
      explanation: "Under the linear schedule ($\\beta \\in [10^{-4}, 0.02]$), $\\bar\\alpha_t$ decays to near zero long before $t = 1000$, leaving hundreds of redundant pure-noise steps that contribute little to reverse generation. The cosine schedule decays $\\bar\\alpha_t$ smoothly across the full $[0, T]$ interval, retaining structure longer. Options A and C contradict the linear schedule's actual behaviour.",
      sourceSection: "## 1. A different variance schedule"
    },
    {
      id: "09-q10",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Comparing Cosine vs Linear MSE Loss",
      difficulty: "hard",
      question: "After 5 epochs on MNIST with the identical U-Net, the **cosine-schedule** model reports a final training MSE of `~0.032`, whereas the **linear-schedule** model reports `~0.020`—yet the cosine model generates cleaner digits. Why is the higher MSE expected?",
      options: [
        "Because the cosine schedule draws noise $\\epsilon$ with a larger variance than $\\mathcal{N}(0, I)$, inflating the raw MSE scale by roughly $1.6\\times$ across all timesteps.",
        "Because `0.032` indicates the cosine model is currently underfitting and only appears cleaner due to `torch.clamp(-1, 1)` clipping out-of-range noise at sampling time.",
        "Because the linear schedule has many trivial pure-noise late timesteps ($x_t \\approx \\epsilon$) that pull average MSE down, whereas cosine allocates more steps to harder mid-noise levels."
      ],
      answerIndex: 2,
      explanation: "Under the linear schedule, a large fraction of random timesteps $t$ correspond to nearly pure noise ($x_t \\approx \\epsilon$), where predicting $\\epsilon$ is trivially easy (MSE $\\approx 0$), artificially depressing the epoch average. The cosine schedule spends more timesteps in informative intermediate corruption regimes where denoising is harder (higher average MSE) yet yields stronger reverse generation. Options A and B are false.",
      sourceSection: "## 1. A different variance schedule"
    },
    {
      id: "09-q11",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Cosine Schedule Beta Clipping",
      difficulty: "hard",
      question: "In the cosine variance schedule, why is `betas` clipped via `betas = torch.clip(1 - (alphas_bar[1:] / alphas_bar[:-1]), 0.0001, 0.9999)`?",
      options: [
        "Near $t = T$, $\\bar\\alpha_t \\to 0$ drives $\\beta_t \\to 1$ and $\\alpha_t = 1 - \\beta_t \\to 0$, which would cause division-by-zero / `NaN` in `1 / sqrt(alphas)` during reverse diffusion.",
        "Without clipping, `torch.cos(...)` produces values above `1.0` near $t = 0$, making `alphas_bar` exceed `1.0` and causing `torch.sqrt(1 - alphas_bar)` to return `NaN`.",
        "Clipping forces every timestep $t$ to inject a constant variance `0.0001` in early steps and `0.9999` in late steps, turning the cosine curve into a two-stage step function."
      ],
      answerIndex: 0,
      explanation: "As $t \\to T$, $f(t) = \\cos^2(\\dots \\frac{\\pi}{2}) \\to 0$, so $1 - \\bar\\alpha_t / \\bar\\alpha_{t-1}$ approaches `1.0`. Clipping $\\beta_t$ to `[0.0001, 0.9999]` ensures $\\alpha_t = 1 - \\beta_t \\ge 0.0001 > 0$, preventing `1.0 / torch.sqrt(alphas)` from blowing up to `inf`/`NaN` in `reverse_diffusion`. Options B and C are mathematically false.",
      sourceSection: "## 1. A different variance schedule"
    },
    {
      id: "09-q12",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "DDPM Preprocessing Choices",
      difficulty: "medium",
      question: "A DDPM with a 4-stage U-Net (four `MaxPool2d(2)` downsampling blocks and four `2x` upsampling blocks) preprocesses `28 x 28` MNIST images (`[0, 1]` after `ToTensor()`) with `transforms.Resize((32, 32))` and `transforms.Lambda(lambda t: (t * 2) - 1)` before training. Why are both transforms applied?",
      options: [
        "`SinusoidalPositionEmbeddings(128)` requires spatial dimensions divisible by `32`, and `nn.SiLU()` only preserves zero-mean activations when input pixels lie in `[-1, 1]`.",
        "`32` is divisible by $2^4 = 16$ so 4 U-Net pooling/upsampling stages align exact skip shapes (`32->16->8->4->2`), and `[-1, 1]` centres data around `0` for $\\mathcal{N}(0, I)$.",
        "Resizing to `32 x 32` enables `GroupNorm(8, out_c)` to divide spatial pixels evenly into 8 groups, and `[-1, 1]` is required because `F.mse_loss` cannot operate on `[0, 1]` targets."
      ],
      answerIndex: 1,
      explanation: "Four `MaxPool2d(2)` downsampling stages require height and width divisible by $2^4 = 16$; `32 x 32` halves cleanly (`32 -> 16 -> 8 -> 4 -> 2`) and mirrors back identically across `DecBlock` skips. Scaling `[0, 1]` to `[-1, 1]` centres the data around `0`, matching the zero-mean Gaussian noise prior $\\mathcal{N}(0, I)$. Options A and C misstate how `SinusoidalPositionEmbeddings`, `GroupNorm`, and `mse_loss` work.",
      sourceSection: "## 1.1. Dataset preparation"
    },
    {
      id: "09-q13",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Diagnosing Reverse Sampling Failures",
      difficulty: "hard",
      question: "During DDPM reverse sampling (`T = 1000`), **Run A** crashes with `CUDA out of memory` around step ~40, whereas **Run B** completes all 1,000 steps and generates recognisable digits covered in grainy noise. What are the exact root causes of Run A and Run B?",
      options: [
        "Run A used `GroupNorm` instead of `BatchNorm2d` (accumulating per-step running stats); Run B used a linear variance schedule with `beta_0` set too large.",
        "Run A omitted `torch.no_grad()` (chaining a 1,000-step autograd graph in GPU memory); Run B forgot to set `z = 0` at `t == 0` (noising the final image).",
        "Run A omitted `torch.clamp(x, -1, 1)` (causing unbounded activation growth until OOM); Run B called `model.eval()` inside the loop (disabling `SiLU` denoising)."
      ],
      answerIndex: 1,
      explanation: "Without `with torch.no_grad():`, feeding `x` repeatedly into `model(x, t_batch)` builds a massive autograd graph spanning all sequential U-Net evaluations and retains every intermediate activation until GPU OOM (Run A). Forgetting to set `z = 0` at `t == 0` adds `+ sigma_0 * z` directly onto the finished denoised image, leaving grainy noise (Run B). Option A is false (`GroupNorm` has no running stats), and Option C is false (missing `clamp` does not cause OOM and `model.eval()` does not disable `SiLU`).",
      sourceSection: "## 2. *What* are diffusion models? & ### **Reverse diffusion**"
    },
    {
      id: "09-q14",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "fix_batch Broadcasting Shape",
      difficulty: "medium",
      question: "Given `alphas_bar` of shape `(1000,)`, random timesteps `t` of shape `(64,)`, and image batch `x0` of shape `(64, 1, 32, 32)`:\n```python\ndef fix_batch(sched, t, device):\n    return sched.to(device)[t.to(device)[:, None, None, None]]\n\nsqrt_alphas = fix_batch(torch.sqrt(alphas_bar), t, x0.device)\nx_t = sqrt_alphas * x0 + sqrt_alphas_minus_one * e\n```\nWhat are the shapes of `sqrt_alphas` and `x_t`?",
      options: [
        "`sqrt_alphas`: `(64, 1, 1)`, `x_t`: `(64, 1, 32, 32)`",
        "`sqrt_alphas`: `(1, 1, 1, 64)`, `x_t`: `(64, 1, 32, 32)`",
        "`sqrt_alphas`: `(64, 1, 1, 1)`, `x_t`: `(64, 1, 32, 32)`"
      ],
      answerIndex: 2,
      explanation: "`t[:, None, None, None]` inserts three trailing size-1 axes to form `(64, 1, 1, 1)`. Indexing the 1D `sched` tensor with it produces `sqrt_alphas` of shape `(64, 1, 1, 1)`, which broadcasts across `(1, 32, 32)` of `x0` so each image gets its own scalar $\\sqrt{\\bar\\alpha_{t_i}}$, returning `x_t` of shape `(64, 1, 32, 32)`. Options A and B have shapes that fail to broadcast cleanly against `(64, 1, 32, 32)`.",
      sourceSection: "## 1.3. Forward diffusion process"
    },
    {
      id: "09-q15",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "ConvBlock Time-Embedding Broadcast",
      difficulty: "medium",
      question: "Trace `ConvBlock(in_c=64, out_c=128, embed_dim=128)` below for input `x` of shape `(16, 64, 16, 16)` and `t_embed` of shape `(16, 128)` (defaults `stride=1, dilation=1`):\n```python\nclass ConvBlock(nn.Module):\n    def __init__(self, in_c, out_c, embed_dim):\n        super().__init__()\n        self.conv = nn.Conv2d(in_c, out_c, kernel_size=3, padding=1)\n        self.dense = nn.Linear(embed_dim, out_c)\n        self.gn = nn.GroupNorm(8, out_c)\n        self.act = nn.SiLU()\n    def forward(self, x, t_embed):\n        x = self.conv(x)\n        t_proj = self.dense(t_embed)[..., None, None]\n        x = x + t_proj\n        return self.act(self.gn(x))\n```\nWhat are the shapes of `t_proj` and the returned tensor?",
      options: [
        "`t_proj`: `(16, 128, 1, 1)`, output: `(16, 128, 16, 16)`",
        "`t_proj`: `(16, 1, 1, 128)`, output: `(16, 128, 16, 16)`",
        "`t_proj`: `(16, 128, 1, 1)`, output: `(16, 64, 16, 16)`"
      ],
      answerIndex: 0,
      explanation: "`self.conv(x)` (`k=3, p=1, s=1`) preserves `16 x 16` and maps channels `64 -> 128`, giving `(16, 128, 16, 16)`. `self.dense(t_embed)` gives `(16, 128)`, and `[..., None, None]` appends two spatial dims to form `(16, 128, 1, 1)`, which broadcasts across `16 x 16` when added to `x`, returning `(16, 128, 16, 16)`. Option B places the singleton axes in the wrong positions, and Option C keeps `64` channels.",
      sourceSection: "## 1.4. Building the Diffusion model & ## 2.1. Updated diffusion model"
    },
    {
      id: "09-q16",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "DDPM U-Net Encoder & Bottleneck Shapes",
      difficulty: "medium",
      question: "In the 4-stage DDPM `Unet(n_channels=1, embed_dim=128)` below, each `EncBlock` runs two `3x3` `padding=1` convs (`s` = pre-pool skip) followed by `MaxPool2d((2, 2))` (`x` = pooled output), and the bottleneck runs `b1 = ConvBlock(512, 1024)` then `b2 = ConvBlock(1024, 1024)`:\n```python\ns1, x = self.e1(x, t_embed)  # 1 -> 64\ns2, x = self.e2(x, t_embed)  # 64 -> 128\ns3, x = self.e3(x, t_embed)  # 128 -> 256\ns4, x = self.e4(x, t_embed)  # 256 -> 512\nx = self.b2(self.b1(x, t_embed), t_embed)\n```\nFor input `x` of shape `(32, 1, 32, 32)`, what are the shapes of skip `s3` and bottleneck output `x`?",
      options: [
        "`s3`: `(32, 256, 4, 4)`, bottleneck `x`: `(32, 1024, 2, 2)`",
        "`s3`: `(32, 256, 8, 8)`, bottleneck `x`: `(32, 1024, 2, 2)`",
        "`s3`: `(32, 256, 8, 8)`, bottleneck `x`: `(32, 1024, 4, 4)`"
      ],
      answerIndex: 1,
      explanation: "Trace stage by stage:\n- `e1`: `s1 = (32, 64, 32, 32)`, pooled `x = (32, 64, 16, 16)`\n- `e2`: `s2 = (32, 128, 16, 16)`, pooled `x = (32, 128, 8, 8)`\n- `e3`: `s3 = (32, 256, 8, 8)`, pooled `x = (32, 256, 4, 4)`\n- `e4`: `s4 = (32, 512, 4, 4)`, pooled `x = (32, 512, 2, 2)`\n- `b1, b2` preserve `2 x 2` and expand channels to `1024`: `(32, 1024, 2, 2)`.\nOption A uses the post-pool size of `e3` instead of pre-pool `s3`; Option C misses the fourth pooling step in `e4`.",
      sourceSection: "## 1.4. Building the Diffusion model"
    },
    {
      id: "09-q17",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "DDPM DecBlock Shape Trace",
      difficulty: "medium",
      question: "Trace `d2 = DecBlock(in_c=512, out_c=256, embed_dim=128)` below for decoder input `x` of shape `(16, 512, 4, 4)` and encoder skip `s3` of shape `(16, 256, 8, 8)`:\n```python\nclass DecBlock(nn.Module):\n    def __init__(self, in_c, out_c, embed_dim):\n        super().__init__()\n        self.up = nn.ConvTranspose2d(in_c, out_c, kernel_size=2, stride=2, padding=0)\n        self.conv_block1 = ConvBlock(out_c + out_c, out_c, embed_dim)\n        self.conv_block2 = ConvBlock(out_c, out_c, embed_dim)\n    def forward(self, x, s, t_embed):\n        x = self.up(x)\n        h = torch.cat([x, s], axis=1)\n        h = self.conv_block1(h, t_embed)\n        h = self.conv_block2(h, t_embed)\n        return h + x\n```\nWhat are the shapes of `x` after `self.up(x)`, `h` right after `torch.cat`, and the returned tensor `h + x`?",
      options: [
        "`(16, 512, 8, 8)`, `(16, 768, 8, 8)`, `(16, 256, 8, 8)`",
        "`(16, 256, 8, 8)`, `(16, 256, 16, 8)`, `(16, 256, 8, 8)`",
        "`(16, 256, 8, 8)`, `(16, 512, 8, 8)`, `(16, 256, 8, 8)`"
      ],
      answerIndex: 2,
      explanation: "`ConvTranspose2d(512, 256, k=2, s=2, p=0)` doubles spatial size $(4 - 1)\\cdot 2 - 0 + 2 = 8$ and halves channels `512 -> 256`, yielding `(16, 256, 8, 8)`. Concatenating with `s3` `(16, 256, 8, 8)` along `axis=1` yields `(16, 512, 8, 8)`. `conv_block1` maps `512 -> 256`, `conv_block2` keeps `256`, and `h + x` returns `(16, 256, 8, 8)`. Option A forgets `self.up` halves channels; Option B concatenates along height.",
      sourceSection: "## 2.1. Updated diffusion model"
    },
    {
      id: "09-q18",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "28x28 U-Net Skip Mismatch Trace",
      difficulty: "hard",
      question: "Suppose `transforms.Resize((32, 32))` is omitted and raw `28 x 28` MNIST images of shape `(16, 1, 28, 28)` are passed into a 4-stage DDPM `Unet` (`e1..e4` each applying `padding=1` `3x3` convs for skip `s1..s4` before `MaxPool2d(2, 2)`, a `padding=1` bottleneck, then `d1..d4` each starting with `ConvTranspose2d(..., kernel_size=2, stride=2, padding=0)` followed by `torch.cat([x, s], axis=1)`). Where and why does the forward pass crash?",
      options: [
        "In `e4`, where `MaxPool2d(2, 2)` receives a `1 x 1` feature map and raises a `RuntimeError` because the `2 x 2` kernel exceeds the input dimensions.",
        "In `d2`, where `d2.up` upsamples `3 x 3` to `6 x 6` and raises a `RuntimeError` in `torch.cat` against encoder skip `s3` of spatial size `7 x 7`.",
        "In `d1`, where `d1.up` upsamples the `1 x 1` bottleneck to `2 x 2` and raises a `RuntimeError` in `torch.cat` against encoder skip `s4` (`3 x 3`)."
      ],
      answerIndex: 2,
      explanation: "Encoder spatial sizes trace: `s1 = 28x28` (pool `14x14`), `s2 = 14x14` (pool `7x7`), `s3 = 7x7` (pool `floor(7/2) = 3x3`), `s4 = 3x3` (pool `floor(3/2) = 1x1`). The bottleneck preserves `1x1`. In `d1`, `ConvTranspose2d(k=2, s=2, p=0)` maps `1x1` to $(1 - 1)\\cdot 2 + 2 = 2 \\times 2$, immediately crashing `torch.cat([x, s4], axis=1)` because `2 != 3`. Option A miscounts the spatial size entering `e4` (`3x3`, not `1x1`), and Option B skips the earlier crash in `d1`.",
      sourceSection: "## 1.1. Dataset preparation & ## 1.4. Building the Diffusion model"
    },
    {
      id: "09-q19",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "Time Embedding MLP Parameters",
      difficulty: "medium",
      question: "How many total trainable parameters are in the DDPM time-embedding module below (PyTorch default `bias=True` for `nn.Linear`)?\n```python\nembed_dim = 128\nself.embed = nn.Sequential(\n    SinusoidalPositionEmbeddings(embed_dim),\n    nn.Linear(embed_dim, embed_dim),\n    nn.GELU(),\n    nn.Linear(embed_dim, embed_dim)\n)\n```",
      options: [
        "`33,024`",
        "`32,768`",
        "`33,152`"
      ],
      answerIndex: 0,
      explanation: "- `SinusoidalPositionEmbeddings(128)`: `0` trainable params (fixed sin/cos formulas).\n- First `Linear(128, 128, bias=True)`: $128 \\times 128 + 128 = 16,384 + 128 = 16,512$.\n- `GELU()`: `0` params.\n- Second `Linear(128, 128, bias=True)`: $16,512$.\nTotal $= 16,512 + 16,512 = 33,024$. Option B omits all `256` bias params (`32,768`), and Option C erroneously adds `128` params for `SinusoidalPositionEmbeddings`.",
      sourceSection: "## 1.4. Building the Diffusion model"
    },
    {
      id: "09-q20",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "ConvBlock with GroupNorm Parameters",
      difficulty: "medium",
      question: "How many total trainable parameters are in `ConvBlock(in_c=1, out_c=64, embed_dim=128)` below (defaults: `bias=True` for `Conv2d`/`Linear`, `affine=True` for `GroupNorm`)?\n```python\nclass ConvBlock(nn.Module):\n    def __init__(self, in_c=1, out_c=64, embed_dim=128):\n        super().__init__()\n        self.conv = nn.Conv2d(in_c, out_c, kernel_size=3, padding=1)\n        self.dense = nn.Linear(embed_dim, out_c)\n        self.gn = nn.GroupNorm(8, out_c)\n        self.act = nn.SiLU()\n```",
      options: [
        "`8,896`",
        "`9,024`",
        "`8,912`"
      ],
      answerIndex: 1,
      explanation: "- `Conv2d(1, 64, k=3, bias=True)`: $64 \\times (1 \\times 3 \\times 3 + 1) = 640$.\n- `Linear(128, 64, bias=True)`: $128 \\times 64 + 64 = 8,256$.\n- `GroupNorm(8, 64, affine=True)`: $2 \\times 64 = 128$ (one scale + shift per channel, regardless of `num_groups=8`).\n- `SiLU()`: `0`.\nTotal $= 640 + 8,256 + 128 = 9,024$. Option A omits `GroupNorm`'s `128` params (`8,896`), and Option C mistakenly uses $2 \\times 8 = 16$ for `GroupNorm`.",
      sourceSection: "## 2.1. Updated diffusion model"
    },
    {
      id: "09-q21",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "Residual, Upsample & Output Conv Parameters",
      difficulty: "hard",
      question: "In a DDPM U-Net, how many trainable parameters are in these three layers combined (PyTorch default `bias=True` for all three)?\n```python\nres_e2 = nn.Conv2d(64, 128, kernel_size=1)\nup_d4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2, padding=0)\noutput = nn.Conv2d(64, 1, kernel_size=1)\n```",
      options: [
        "`41,024`",
        "`41,281`",
        "`41,217`"
      ],
      answerIndex: 2,
      explanation: "- `Conv2d(64, 128, k=1, bias=True)`: $128 \\times (64 \\times 1 \\times 1 + 1) = 8,192 + 128 = 8,320$.\n- `ConvTranspose2d(128, 64, k=2, s=2, bias=True)`: $128 \\times 64 \\times 2 \\times 2 + 64 = 32,768 + 64 = 32,832$ (bias matches `out_channels=64`).\n- `Conv2d(64, 1, k=1, bias=True)`: $1 \\times (64 \\times 1 \\times 1 + 1) = 65$.\nTotal $= 8,320 + 32,832 + 65 = 41,217$. Option A omits all `193` bias parameters (`41,024`), and Option B wrongly uses `in_channels=128` instead of `out_channels=64` for `up_d4`'s bias (`+64`).",
      sourceSection: "## 2.1. Updated diffusion model"
    },
    {
      id: "09-q22",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "GroupNorm vs BatchNorm & Bias-Free ConvBlock",
      difficulty: "hard",
      question: "In `ConvBlock(in_c=64, out_c=64, embed_dim=128)` below (defaults: `bias=True` unless set to `False`, `affine=True` for norm layers), how many trainable parameters does the block contain, and how does replacing `BatchNorm2d(64)` with `GroupNorm(8, 64)` change that total?\n```python\nself.conv = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)\nself.dense = nn.Linear(128, 64)\nself.gn = nn.GroupNorm(8, 64)\nself.act = nn.SiLU()\n```",
      options: [
        "`45,248` trainable parameters; no change (`128` params for both `GroupNorm(8, 64)` and `BatchNorm2d(64)`).",
        "`45,312` trainable parameters; no change (`128` params for both `GroupNorm(8, 64)` and `BatchNorm2d(64)`).",
        "`45,136` trainable parameters; `GroupNorm(8, 64)` saves `112` params by learning only `2 x 8 = 16` params."
      ],
      answerIndex: 0,
      explanation: "- `Conv2d(64, 64, k=3, bias=False)`: $64 \\times 64 \\times 3 \\times 3 = 36,864$ (no bias).\n- `Linear(128, 64, bias=True)`: $128 \\times 64 + 64 = 8,256$.\n- `GroupNorm(8, 64, affine=True)`: $2 \\times 64 = 128$ (one scale $\\gamma$ and shift $\\beta$ per channel, identical to `BatchNorm2d(64)`).\n- `SiLU()`: `0`.\nTotal $= 36,864 + 8,256 + 128 = 45,248$. Option B misses `bias=False` on `self.conv` (`+64`), and Option C mistakenly uses $2 \\times 8 = 16$ params for `GroupNorm` (`-112`).",
      sourceSection: "## 2.1. Updated diffusion model"
    },
    {
      id: "09-q23",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Reversed Loop Direction Bug",
      difficulty: "medium",
      question: "Spot the bug in the reverse sampling loop below:\n```python\nx = torch.randn(16, 1, 32, 32, device=device)\nwith torch.no_grad():\n    for t in range(0, T):  # <-- bug\n        z = torch.randn_like(x) if t > 0 else 0\n        t_batch = torch.tensor(t, device=device).expand(x.shape[0])\n        x = reverse_diffusion(x, t_batch, model(x, t_batch), z)\n        x = torch.clamp(x, -1, 1)\n```\nWhat happens to `x` during this loop?",
      options: [
        "It steps in the wrong time order—feeding pure noise $x_T$ with $t = 0$ (expecting near-clean images) and ending at $t = T - 1$ (largest $\\sigma_t$), yielding pure noise.",
        "It immediately raises a `ZeroDivisionError` / `NaN` on the first iteration (`t = 0`) because `1 - alphas_bar[0]` equals `0` in `reverse_diffusion`.",
        "It runs the forward diffusion process in reverse order, gradually recovering valid MNIST digits at `t = T // 2` before re-noising them by `t = T - 1`."
      ],
      answerIndex: 0,
      explanation: "Reverse diffusion must start from pure noise at $t = T - 1$ and step backward via `reversed(range(0, T))` down to $t = 0$. Stepping `0 -> T-1` mismatches the noise level with `t_embed` and injects the largest $\\sigma_t z$ noise at the end, yielding pure noise. Option B is false (`alphas_bar[0] = 1 - beta_0 < 1`, so `1 - alphas_bar[0] > 0`), and Option C is false.",
      sourceSection: "### **Reverse diffusion**"
    },
    {
      id: "09-q24",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Passing x0 Instead of x_t in Training",
      difficulty: "hard",
      question: "Spot the bug in the DDPM training step below:\n```python\nt = torch.randint(0, T, (x0.shape[0],), dtype=torch.long, device=x0.device)\ne = torch.randn_like(x0)\nx_t = forward_diffusion(x0, t, e)\nloss = F.mse_loss(model(x0, t), e)  # <-- bug\nloss.backward()\nopt.step()\n```\nWhat happens to the loss and the U-Net's predictions during training?",
      options: [
        "The U-Net memorises the clean training images `x0` and drives training MSE rapidly toward `0.0`, while failing completely at reverse sampling time.",
        "Because `x0` contains zero information about independent random noise `e`, the MSE-optimal prediction collapses to $\\mathbb{E}[\\epsilon] = 0$, loss plateaus near `1.0`, and denoising fails.",
        "PyTorch raises a `RuntimeError` during `loss.backward()` because `x_t` was computed by `forward_diffusion` but left unused in the computation graph."
      ],
      answerIndex: 1,
      explanation: "The noise `e` is sampled independently of `x0` and only enters the input via `x_t = forward_diffusion(x0, t, e)`. Feeding clean `x0` makes `e` unpredictable from `(x0, t)`, so MSE drives `model(x0, t)` toward $\\mathbb{E}[\\epsilon] = 0$ with loss plateauing near $\\text{Var}(\\epsilon) = 1.0$. Option A is impossible because `e` is freshly resampled every batch, and Option C is false (`forward_diffusion` has no trainable params and unused tensors do not crash `backward()`).",
      sourceSection: "## 1.5. Model training"
    },
    {
      id: "09-q25",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "GroupNorm Channel Divisibility Bug",
      difficulty: "medium",
      question: "To save GPU memory, a developer reduces a DDPM U-Net's width by setting `e1 = EncBlock(in_c=1, out_c=20, embed_dim=128)` while its internal `ConvBlock` still constructs `self.gn = nn.GroupNorm(8, out_c)`. What happens?",
      options: [
        "`GroupNorm(8, 20)` silently creates `7` groups of `2` channels and `1` remainder group of `6` channels, allowing training to proceed with slightly unbalanced statistics.",
        "Model instantiation succeeds, and PyTorch only raises a `RuntimeError` inside `forward()` if the spatial area $H \\times W$ is not divisible by `8`.",
        "Instantiating `Unet` immediately raises a `ValueError` because `num_channels` (`20`) is not evenly divisible by `num_groups` (`8`)."
      ],
      answerIndex: 2,
      explanation: "`nn.GroupNorm(num_groups, num_channels)` requires `num_channels % num_groups == 0` so channels partition evenly into groups. Since `20 % 8 != 0`, instantiation immediately raises `ValueError: num_channels must be divisible by num_groups`. Using `out_c = 24` or `num_groups = 4` resolves it. Options A and B are false.",
      sourceSection: "## 2.1. Updated diffusion model"
    },
    {
      id: "09-q26",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Fixing Reverse Sampling Loop Bugs",
      difficulty: "medium",
      question: "Which option accurately identifies **both** bugs in the DDPM reverse sampling snippet below (`T = 1000`)?\n```python\nx = torch.randn(16, 1, 32, 32, device=device)\nfor t in reversed(range(0, T)):\n    z = torch.randn_like(x)\n    t_batch = torch.tensor(t, device=device).expand(x.shape[0])\n    x = reverse_diffusion(x, t_batch, model(x, t_batch), z)\n    x = torch.clamp(x, -1, 1)\n```",
      options: [
        "`reversed(range(0, T))` steps in the wrong direction (`T-1 -> 0`), and `t_batch.expand(...)` fails because `expand` cannot broadcast a 0D scalar tensor.",
        "Missing `model.eval()` / `with torch.no_grad():` (causing a 1,000-step autograd OOM), and `z` adds noise at `t == 0` instead of `z = torch.randn_like(x) if t > 0 else 0`.",
        "`torch.clamp(x, -1, 1)` destroys Gaussian noise statistics before `t == 0`, and `x` should be initialised with `torch.zeros(...)` instead of `torch.randn(...)`."
      ],
      answerIndex: 1,
      explanation: "Tracking autograd over `T = 1000` sequential U-Net passes builds a 1,000-step computation graph and triggers GPU OOM (and `model.eval()` is needed for `BatchNorm2d`/`Dropout`); meanwhile, `z = torch.randn_like(x)` injects fresh Gaussian noise at the final step `t == 0` instead of setting `z = 0`. Option A is false (`T-1 -> 0` is the right reverse order and `.expand(B)` works on a 0D tensor), and Option C is false (reverse diffusion starts from `torch.randn` and clamping is standard).",
      sourceSection: "### **Reverse diffusion**"
    },
    {
      id: "09-q27",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Per-Sample Random Timestep Sampling",
      difficulty: "medium",
      question: "During DDPM mini-batch training (`batch_size = 64`), why do we draw an independent random timestep `t_i ~ Uniform{0, ..., T-1}` for *each* image in the batch rather than assigning one shared timestep `t` to the whole batch?",
      options: [
        "PyTorch's `SinusoidalPositionEmbeddings` requires all 64 integer timesteps in `t` to be strictly unique, raising an index collision error if two samples share the same `t`.",
        "Using a shared timestep `t` makes the closed-form forward equation $x_t = \\sqrt{\\bar\\alpha_t}x_0 + \\sqrt{1-\\bar\\alpha_t}\\epsilon$ mathematically invalid across a batch.",
        "Independent per-image timesteps mix noise levels across `[0, T]` in every step, lowering gradient variance and avoiding single-step overfitting."
      ],
      answerIndex: 2,
      explanation: "Giving each image in the batch its own random $t_i \\in [0, T-1]$ ensures every mini-batch gradient averages across light, medium, and heavy noise levels simultaneously, reducing gradient variance and preventing the U-Net from oscillating between timesteps. Option A is false (duplicate timesteps are completely valid and actually used during reverse sampling), and Option B is false (broadcasting works with a shared `t`).",
      sourceSection: "## 1.3. Forward diffusion process & ## 1.5. Model training"
    },
    {
      id: "09-q28",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Why Pixel-Space DDPMs Use a U-Net",
      difficulty: "medium",
      question: "Why is a U-Net with encoder-to-decoder skip connections the standard architecture for predicting $\\epsilon_\\theta(x_t, t)$ in pixel-space DDPMs?",
      options: [
        "Predicted noise $\\epsilon_\\theta$ must match $x_t$'s resolution: bottleneck layers capture global structure while skips preserve fine spatial detail.",
        "A U-Net is required because its encoder outputs a low-dimensional Gaussian mean $\\mu$ and log-variance $\\log \\sigma^2$ that are regularised by a KL divergence term at the bottleneck.",
        "U-Net skip connections bypass `SinusoidalPositionEmbeddings` in the decoder so that fine-resolution layers denoise pixels without depending on the timestep $t$."
      ],
      answerIndex: 0,
      explanation: "Denoising requires outputting a noise tensor $\\epsilon_\\theta$ of the exact same `(B, C, H, W)` shape as $x_t$. A U-Net combines a multi-scale receptive field (capturing global semantics at the bottleneck) with skip connections that pass fine spatial details directly to matching decoder resolutions. Option B confuses a DDPM U-Net with a VAE, and Option C is false (decoder blocks are also conditioned on `t_embed`).",
      sourceSection: "## 2. *What* are diffusion models?"
    },
    {
      id: "09-q29",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Why Single-Step x0 Recovery Fails",
      difficulty: "hard",
      question: "Rearranging the forward equation $x_t = \\sqrt{\\bar\\alpha_t} x_0 + \\sqrt{1 - \\bar\\alpha_t} \\epsilon$ algebraically gives $\\hat{x}_0 = \\frac{x_t - \\sqrt{1 - \\bar\\alpha_t}\\epsilon_\\theta(x_t, t)}{\\sqrt{\\bar\\alpha_t}}$. Why do DDPMs perform $T$ small reverse steps instead of jumping straight from $x_T$ to $\\hat{x}_0$ in one shot?",
      options: [
        "Because $\\epsilon_\\theta(x_t, t)$ is trained only on timesteps $t < T/2$, making the network output undefined whenever evaluated at $t = T - 1$.",
        "At large $t$, $\\bar\\alpha_t \\approx 0$ amplifies errors by $1/\\sqrt{\\bar\\alpha_t}$ and MSE averages plausible modes into blurry, unstable outputs.",
        "Because rearranging the forward equation requires inverting `GroupNorm` and `SiLU` layers analytically, which is only possible when $\\beta_t$ is held constant across all $t$."
      ],
      answerIndex: 1,
      explanation: "At $t \\approx T$, $x_T$ is nearly pure noise and $\\bar\\alpha_T \\approx 0$. Predicting $x_0$ in one shot forces the MSE-trained network to average over the entire distribution of plausible digits (producing a blurry mean) while dividing by tiny $\\sqrt{\\bar\\alpha_T}$ magnifies errors. Stepping gradually $x_T \\to x_{T-1} \\to \\dots \\to x_0$ breaks generation into tractable local Gaussian refinements. Options A and C are false.",
      sourceSection: "### **Reverse process: Sampling and Langevin dynamics**"
    },
    {
      id: "09-q30",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Clamping & Rescaling in DDPM Sampling",
      difficulty: "medium",
      question: "A DDPM is trained on images scaled to `[-1, 1]`. During reverse sampling, each step ends with `x = torch.clamp(x, -1, 1)`, and before plotting the final samples, the display helper applies `(x + 1) / 2`. Why are both operations performed?",
      options: [
        "`torch.clamp(x, -1, 1)` forces pixel variance to equal `1.0` for `GroupNorm`, while `(x + 1) / 2` converts grayscale tensors into 3-channel RGB images for `imshow`.",
        "`torch.clamp(x, -1, 1)` removes all remaining Gaussian noise at `t == 0` so `z = 0` is unnecessary, while `(x + 1) / 2` restores the `28 x 28` spatial resolution.",
        "`torch.clamp(x, -1, 1)` bounds iterative drift inside the `[-1, 1]` training range, while `(x + 1) / 2` rescales `[-1, 1]` back to `[0, 1]` for display."
      ],
      answerIndex: 2,
      explanation: "Because Gaussian reverse updates can push pixel values outside `[-1, 1]`, clamping keeps trajectories bounded within the training data support and avoids compounding drift over 1,000 steps. After sampling finishes, `(x + 1) / 2` linearly maps `[-1, 1]` back to `[0, 1]` expected by image visualisers. Options A and B misstate the purpose of both operations.",
      sourceSection: "## 1.1. Dataset preparation & ### **Reverse diffusion**"
    },
    {
      id: "09-q31",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Comparing VAEs, GANs, and Diffusion Models",
      difficulty: "hard",
      question: "Which summary accurately compares the core strengths and limitations of **VAEs**, **GANs**, and **Diffusion Models (DDPMs)**?",
      options: [
        "**VAEs**: stable training, fast one-shot sampling, explicit latent space, blurrier outputs; **GANs**: fast one-shot sampling, sharp outputs, unstable training & mode collapse; **DDPMs**: stable training, sharp & diverse outputs, slow multi-step sampling.",
        "**VAEs**: unstable min-max training, sharp outputs, slow iterative sampling; **GANs**: stable MSE training, explicit latent space, blurry outputs; **DDPMs**: fast one-shot sampling, sharp outputs, high mode collapse.",
        "**VAEs**: stable training, sharp outputs, no latent space; **GANs**: stable training, explicit likelihood $p(x)$, slow sampling; **DDPMs**: unstable adversarial training, fast one-shot sampling, blurry outputs."
      ],
      answerIndex: 0,
      explanation: "VAEs offer stable training, fast one-shot decoding, and a structured latent space, but pixel-wise MSE + Gaussian assumptions blur outputs. GANs achieve sharp one-shot samples without explicit likelihood assumptions, but suffer training instability and mode collapse. DDPMs combine stable MSE training with sharp, diverse generation, at the cost of slow iterative multi-step sampling. Options B and C scramble these trade-offs.",
      sourceSection: "## 1. *Why* use diffusion models?"
    },
    {
      id: "09-q32",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Forward Diffusion Pixel Histogram Evolution",
      difficulty: "medium",
      question: "Consider a single MNIST digit normalised to `[-1, 1]`. If you plot histograms of its pixel intensities at forward-diffusion timesteps $t = 0, 200, 600, 999$, how does the histogram shape evolve as $t$ increases?",
      options: [
        "It starts as a uniform flat distribution on `[-1, 1]` at $t = 0$ and splits into two sharp delta spikes at `-1` and `+1` as $t \\to 999$.",
        "It starts bimodal (peaks near `-1` and `+1`) at $t = 0$, then smoothly merges into a unimodal $\\mathcal{N}(0, 1)$ bell curve as $\\bar\\alpha_t \\to 0$.",
        "It remains strictly bounded inside `[-1, 1]` across all $t$, narrowing into a single sharp spike at `0` because $\\sqrt{\\bar\\alpha_t}$ shrinks pixel amplitudes to zero."
      ],
      answerIndex: 1,
      explanation: "Clean normalised MNIST digits have mostly black background pixels (`-1`) and white stroke pixels (`+1`), producing a bimodal histogram at $t = 0$. As $t$ grows, $\\sqrt{\\bar\\alpha_t} \\to 0$ and $\\sqrt{1 - \\bar\\alpha_t} \\to 1$ in $x_t = \\sqrt{\\bar\\alpha_t} x_0 + \\sqrt{1 - \\bar\\alpha_t} \\epsilon$, so the distribution spreads beyond `[-1, 1]` and converges to a unimodal standard Gaussian $\\mathcal{N}(0, 1)$. Options A and C contradict the forward equation.",
      sourceSection: "### **Forward diffusion**"
    },
    {
      id: "09-q33",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Cosine Schedule Offset Parameter s",
      difficulty: "hard",
      question: "In the cosine variance schedule $f(t) = \\cos^2\\!\\left(\\frac{t/T + s}{1 + s} \\cdot \\frac{\\pi}{2}\\right)$ with $\\bar\\alpha_t = f(t)/f(0)$ and $\\beta_t = 1 - \\bar\\alpha_t / \\bar\\alpha_{t-1}$, why is a small positive offset $s = 0.0081$ included instead of setting $s = 0$?",
      options: [
        "Setting $s = 0$ makes $f(0) = 0$, causing an immediate division-by-zero `NaN` when computing $\\bar\\alpha_t = f(t) / f(0)$.",
        "Setting $s = 0$ causes $\\beta_t$ to exceed `1.0` near $t = 0$, destroying the clean image completely within the first 10 timesteps.",
        "Near $t = 0$, $\\cos^2(\\cdot)$ is nearly flat (zero slope), so $s = 0$ makes early $\\beta_t$ vanishingly small; a small $s > 0$ avoids overly tiny initial noise steps."
      ],
      answerIndex: 2,
      explanation: "Because $\\frac{d}{du}\\cos^2(u) = 0$ at $u = 0$, setting $s = 0$ yields an almost flat $\\bar\\alpha_t$ near $t = 0$, making $\\beta_t$ extremely tiny so the network struggles to distinguish noisy images from clean ones at small $t$. Shifting slightly by $s = 0.0081$ keeps initial $\\beta_t$ small yet non-degenerate. Option A is false ($\\cos^2(0) = 1$, not `0`), and Option B reverses the behaviour near $t = 0$.",
      sourceSection: "### **1.2. Cosine scheduling**"
    },
    {
      id: "09-q34",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Role of Internal Residual Connections in DDPM U-Net",
      difficulty: "hard",
      question: "A DDPM U-Net already has long-range skip connections (`torch.cat([x, s], dim=1)`) linking encoder stages to decoder stages. Why does adding *local* internal residual connections inside each encoder and decoder block (`h += self.res(x)` and `return h + x`) still improve denoising quality?",
      options: [
        "Local skips ease gradient flow across stacked convolutions and let blocks learn incremental refinements.",
        "Local residual shortcuts replace `torch.cat` in the decoder so skip features `s` no longer double the channel count entering `conv_block1`.",
        "Local residual shortcuts eliminate the need to inject `t_embed` into `conv_block2`, cutting the number of time-projection linear layers in half."
      ],
      answerIndex: 0,
      explanation: "Long-range U-Net skips preserve spatial detail across matching encoder/decoder scales, whereas local ResNet-style skips inside each block create short identity paths across stacked convolutions, improving gradient propagation in deep U-Nets and allowing blocks to learn residual refinements. Option B is false (`torch.cat([x, s], dim=1)` is still used), and Option C is false (`t_embed` is still injected into both conv blocks).",
      sourceSection: "## 2. Fine-tuning our model"
    },
    {
      id: "09-q35",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Sinusoidal Time Embedding Shape Trace",
      difficulty: "medium",
      question: "Trace the sinusoidal timestep embedding below for a batch of `64` random timesteps `t = torch.randint(0, 1000, (64,))` and `dim = 128`:\n```python\nhalf_dim = dim // 2\nfreqs = torch.exp(torch.arange(half_dim) * -(np.log(10000) / (half_dim - 1)))\nargs = t[:, None] * freqs[None, :]\nemb = torch.cat((args.sin(), args.cos()), dim=-1)\n```\nWhat are the shapes of `freqs`, `args`, and `emb`?",
      options: [
        "`freqs`: `(128,)`, `args`: `(64, 128)`, `emb`: `(64, 256)`",
        "`freqs`: `(64,)`, `args`: `(64, 64)`, `emb`: `(64, 128)`",
        "`freqs`: `(64,)`, `args`: `(64, 64)`, `emb`: `(128, 64)`"
      ],
      answerIndex: 1,
      explanation: "`half_dim = 128 // 2 = 64`, so `freqs` has shape `(64,)`. Multiplying `t[:, None]` `(64, 1)` by `freqs[None, :]` `(1, 64)` broadcasts to `args` of shape `(64, 64)`. Concatenating `args.sin()` `(64, 64)` and `args.cos()` `(64, 64)` along `dim=-1` yields `emb` of shape `(64, 128)`. Option A forgets `dim // 2`, and Option C concatenates along `dim=0` instead of `dim=-1`.",
      sourceSection: "## 1.4. Building the Diffusion model"
    },
    {
      id: "09-q36",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Reverse Sampling Trajectory Slicing Trace",
      difficulty: "hard",
      question: "During DDPM reverse sampling (`T = 1000`, `B = 16`, `C = 1`, `H = W = 32`), each denoised batch `x` is recorded into `diffusion = torch.empty((1000, 16, 1, 32, 32))` at index `diffusion[t] = x` for `t = 999, 998, ..., 0`. After the loop completes, what is the shape of `traj = diffusion[::100, 0].flip(0)`, and what order of timesteps does `traj` contain?",
      options: [
        "`(10, 16, 1, 32, 32)`, ordered from `t = 0` (clean) to `t = 900` (noisy)",
        "`(11, 1, 32, 32)`, ordered from `t = 999` (noisy) down to `t = 0` (clean)",
        "`(10, 1, 32, 32)`, ordered from `t = 900` (noisy) down to `t = 0` (clean)"
      ],
      answerIndex: 2,
      explanation: "Slicing `::100` along axis `0` (length `1000`) selects `10` indices: `0, 100, 200, ..., 900` (`999` is not included). Indexing `0` along axis `1` selects the first sample in the batch, dropping the batch axis to yield `(10, 1, 32, 32)`. Calling `.flip(0)` reverses the time axis from `[0, 100, ..., 900]` to `[900, 800, ..., 0]` (noisy $\\to$ clean). Option A retains the batch dimension and misses `.flip(0)`; Option B miscounts `len(range(0, 1000, 100))` as `11`.",
      sourceSection: "### **Reverse process: Sampling and Langevin dynamics**"
    },
    {
      id: "09-q37",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "Full Residual EncBlock Parameter Count",
      difficulty: "medium",
      question: "How many total trainable parameters are in the time-conditioned residual U-Net `EncBlock` below (`in_c=64, out_c=128, embed_dim=128`, defaults: `bias=True` for `Conv2d`/`Linear`, `affine=True` for `GroupNorm`)?\n```python\n# conv_block1: Conv2d(64, 128, k=3, p=1) + Linear(128, 128) + GroupNorm(8, 128) + SiLU()\n# conv_block2: Conv2d(128, 128, k=3, p=1) + Linear(128, 128) + GroupNorm(8, 128) + SiLU()\n# res:         Conv2d(64, 128, k=1)\n# pool:        MaxPool2d(2, 2)\n```",
      options: [
        "`263,296`",
        "`254,976`",
        "`262,784`"
      ],
      answerIndex: 0,
      explanation: "`SiLU` and `MaxPool2d` have `0` trainable params:\n- `conv_block1`: `Conv2d(64, 128, k=3)` $= 128(64 \\times 9 + 1) = 73,856$; `Linear(128, 128)` $= 128 \\times 128 + 128 = 16,512$; `GroupNorm(8, 128)` $= 2 \\times 128 = 256$ (subtotal `90,624`).\n- `conv_block2`: `Conv2d(128, 128, k=3)` $= 128(128 \\times 9 + 1) = 147,584$; `Linear(128, 128)` $= 16,512$; `GroupNorm(8, 128)` $= 256$ (subtotal `164,352`).\n- `res = Conv2d(64, 128, k=1)`: $128(64 \\times 1 + 1) = 8,320$.\nTotal $= 90,624 + 164,352 + 8,320 = 263,296$. Option B forgets the `res` `1x1` conv (`-8,320`), and Option C forgets both `GroupNorm` layers (`-512`).",
      sourceSection: "## 2.1. Updated diffusion model"
    },
    {
      id: "09-q38",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Using Single-Step alphas Instead of alphas_bar",
      difficulty: "medium",
      question: "Spot the bug in the forward diffusion helper below (where `betas = torch.linspace(1e-4, 0.02, 1000)` and `alphas = 1.0 - betas`):\n```python\ndef forward_diffusion(x0, t, e):\n    sqrt_a = torch.sqrt(alphas[t]).view(-1, 1, 1, 1)            # <-- bug\n    sqrt_one_minus_a = torch.sqrt(1.0 - alphas[t]).view(-1, 1, 1, 1)\n    return sqrt_a * x0 + sqrt_one_minus_a * e\n```\nHow does using `alphas` instead of `alphas_bar = torch.cumprod(alphas, dim=0)` break training and sampling?",
      options: [
        "At `t = 999`, `1.0 - alphas[999]` becomes negative, causing `torch.sqrt` to output `NaN` on the very first training batch.",
        "At `t = 999`, `alphas[999] = 0.98` keeps ~99% of `x0` intact, so the model never learns to denoise pure $\\mathcal{N}(0, I)$ noise.",
        "The U-Net converges faster to lower MSE and generates sharper digits because `alphas` avoids the linear schedule's premature collapse to pure noise."
      ],
      answerIndex: 1,
      explanation: "Closed-form forward diffusion requires the cumulative product $\\bar\\alpha_t = \\prod_{i=1}^t \\alpha_i$ so that $x_T \\approx \\mathcal{N}(0, I)$. Using single-step $\\alpha_t = 1 - \\beta_t \\in [0.98, 0.9999]$ means even at $t = 999$, $x_{999} = \\sqrt{0.98} x_0 + \\sqrt{0.02}\\epsilon$ is still a nearly clean digit—creating a fatal train/test mismatch when reverse sampling starts from pure Gaussian noise. Option A is false (`1 - 0.98 = 0.02 > 0`), and Option C is false.",
      sourceSection: "## 1.3. Forward diffusion process"
    },
    {
      id: "09-q39",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Cosine Schedule Unrecomputed alphas_bar Bug",
      difficulty: "hard",
      question: "Spot the bug in the cosine schedule setup below (`T = 1000`), where `reverse_diffusion` computes `(1 - alphas[t]) / torch.sqrt(1.0 - alphas_bar[t])` for `t` from `999` down to `0`:\n```python\ny = torch.linspace(0, T, T + 1)  # length 1001\nalphas_bar = torch.cos(((y / T) + 0.0081) / 1.0081 * torch.pi * 0.5) ** 2\nalphas_bar = alphas_bar / alphas_bar[0]\nbetas = torch.clip(1 - (alphas_bar[1:] / alphas_bar[:-1]), 0.0001, 0.9999)\nalphas = 1.0 - betas\n# <-- missing: alphas_bar = torch.cumprod(alphas, dim=0)\n```\nWhat exact failure occurs if `alphas_bar` is not recomputed from the clipped `alphas`?",
      options: [
        "`betas` has length `1001` instead of `1000`, causing `fix_batch` to raise an `IndexError` when indexing `betas` at `t = 999`.",
        "Leaving `alphas_bar` un-recomputed has no numerical effect at `t = 0` and only shifts the noise schedule by a harmless constant factor of `0.0081`.",
        "`alphas_bar` keeps length `1001` with `alphas_bar[0] = 1.0`, causing division-by-zero (`1 / sqrt(0)` $\\to$ `NaN`) at `t = 0` and mismatching the clipped `1 - betas` product."
      ],
      answerIndex: 2,
      explanation: "Because `alphas_bar = alphas_bar / alphas_bar[0]` sets `alphas_bar[0] = 1.0` (length `T + 1 = 1001`), failing to overwrite `alphas_bar = torch.cumprod(alphas, dim=0)` leaves `1.0 - alphas_bar[0] = 0.0`, triggering division-by-zero / `NaN` in `reverse_diffusion` at `t = 0`—and breaks consistency with the clipped `betas`. Option A is false (`alphas_bar[1:] / alphas_bar[:-1]` has length `1000`), and Option B misses the `t = 0` singularity.",
      sourceSection: "### **1.2. Cosine scheduling & ### 1.3. Forward diffusion process**"
    }
  ]
});

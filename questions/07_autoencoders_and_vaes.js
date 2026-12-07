window.QUIZ_BANK = window.QUIZ_BANK || [];
window.QUIZ_BANK.push({
  moduleId: "07",
  moduleTitle: "07 - AutoEncoders & VAEs",
  sourceFiles: [
    "notes_md/Day06-VAEs_morning_solutions.md",
    "notes_md/Day06-VAEs_afternoon_solutions.md"
  ],
  questions: [
    {
      id: "07-q01",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "AutoEncoders vs VAEs",
      difficulty: "medium",
      question: "Why does decoding a random vector $z \\sim \\mathcal{N}(0, I)$ from a standard deterministic Autoencoder's 2D latent space often yield unrealistic artifacts, whereas a Variational Autoencoder (VAE) generates coherent samples across the same region?",
      options: [
        "A deterministic Autoencoder only optimises reconstruction, leaving unmapped voids between clusters, whereas a VAE's KL term regularises posteriors smoothly around $\\mathcal{N}(0, I)$.",
        "A deterministic Autoencoder's bottleneck restricts latent vectors to a fixed orthogonal linear subspace like PCA, whereas a VAE's decoder learns to map arbitrary Gaussian draws onto the data manifold.",
        "A deterministic Autoencoder cannot form continuous manifolds because `ReLU` zeroes negative bottleneck coordinates, whereas a VAE samples continuously via `logvar` to enforce smooth decoder Jacobians."
      ],
      answerIndex: 0,
      explanation: "Because a deterministic Autoencoder is trained solely to reconstruct training inputs, its encoder can place class clusters at arbitrary scales with empty voids between them; sampling from a void decodes to garbage. A VAE regularises each posterior $q_\\theta(z \\mid x)$ toward $\\mathcal{N}(0, I)$ via KL divergence, producing a continuous, densely populated latent space. Option B is false (non-linear AEs are not restricted to orthogonal linear subspaces, and a VAE decoder alone cannot fix an unregularised latent space), and Option C is false (the bottleneck head is linear without `ReLU`, and smoothness comes from prior regularisation rather than Jacobian penalties).",
      sourceSection: "## 1. AutoEncoders & ## 2. Variational AutoEncoders"
    },
    {
      id: "07-q02",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Latent Space Interpolation",
      difficulty: "medium",
      question: "When morphing between two MNIST digits, why does linear interpolation in a trained Autoencoder's latent space differ fundamentally from linear interpolation directly in pixel space?",
      options: [
        "Pixel-space interpolation fails primarily because the decoder's final `Sigmoid` saturates around intermediate intensities near `0.5`, whereas latent-space interpolation stays within the linear regime of hidden `ReLU` units.",
        "Latent-space interpolation traverses a learned non-linear manifold of valid digit geometries, whereas pixel-space interpolation simply fades one digit out while overlaying the other as a ghosted image.",
        "Latent-space interpolation yields plausible intermediate strokes only when the bottleneck has dimension `2` with KL regularisation, whereas higher-dimensional deterministic Autoencoders still produce ghosted pixel overlays."
      ],
      answerIndex: 1,
      explanation: "An Autoencoder's decoder learns a non-linear mapping from low-dimensional latent coordinates onto the manifold of valid digits, so moving along the line segment between $z_1$ and $z_2$ produces coherent intermediate shapes. Averaging raw pixels linearly produces double-exposed ghost overlays. Option A is false (pixel interpolation does not even pass through the decoder's `Sigmoid`), and Option C is false (deterministic AEs and higher-dimensional latent spaces also interpolate meaningfully along their learned manifold).",
      sourceSection: "## 1. AutoEncoders"
    },
    {
      id: "07-q03",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Log-Variance Parameterisation",
      difficulty: "hard",
      question: "Why does a VAE encoder typically predict the log-variance $\\log \\sigma^2$ (`logvar`) through an unconstrained linear head rather than predicting $\\sigma$ directly?",
      options: [
        "Predicting $\\sigma$ directly makes the closed-form Gaussian KL divergence non-differentiable at $\\sigma = 1$, whereas predicting $\\log \\sigma^2$ removes the logarithmic singularity around the unit prior.",
        "Predicting $\\log \\sigma^2$ automatically constrains $\\sigma \\in (0, 1)$ via `exp(0.5 * logvar)`, guaranteeing that posterior variance can never exceed the $\\mathcal{N}(0, I)$ prior variance during training.",
        "Because $\\log \\sigma^2 \\in (-\\infty, +\\infty)$ matches an unconstrained linear layer without positivity activations, while $\\sigma = \\exp(0.5 \\cdot \\text{logvar})$ ensures $\\sigma > 0$ with better numerical stability."
      ],
      answerIndex: 2,
      explanation: "Variances must be strictly positive ($\\sigma^2 > 0$), whereas linear layers output unconstrained real values in $(-\\infty, +\\infty)$. Predicting $\\log \\sigma^2$ avoids clamping/positivity activations on the head, guarantees $\\sigma = \\exp(0.5 \\cdot \\text{logvar}) > 0$, and improves numerical stability near zero. Option A is false ($\\log \\sigma$ is smooth at $\\sigma = 1$), and Option B is false ($\\exp(0.5 \\cdot \\text{logvar})$ spans $(0, +\\infty)$, not $(0, 1)$).",
      sourceSection: "## 2. Variational AutoEncoders"
    },
    {
      id: "07-q04",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Reparameterisation Trick",
      difficulty: "hard",
      question: "How does the reparameterisation trick $z = \\mu + \\epsilon \\odot \\sigma$ (with $\\epsilon \\sim \\mathcal{N}(0, I)$) enable end-to-end gradient-based training of a VAE?",
      options: [
        "It moves stochasticity into an external parameter-free noise variable $\\epsilon$, making $z$ a deterministic, differentiable function of $\\mu$ and $\\sigma$ so reconstruction gradients flow into the encoder.",
        "It allows the closed-form KL divergence term to be differentiated with respect to $\\mu$ and `logvar`, because otherwise computing $D_{KL}(q_\\theta(z \\mid x) \\Vert{} \\mathcal{N}(0, I))$ requires Monte Carlo sampling.",
        "It decouples the backward pass by holding $\\sigma$ constant during reconstruction backpropagation so $\\mu$ receives reconstruction gradients while `logvar` is updated exclusively by the KL penalty."
      ],
      answerIndex: 0,
      explanation: "Standard backpropagation cannot differentiate through a stochastic sampling node $z \\sim \\mathcal{N}(\\mu, \\sigma^2 I)$. Writing $z = \\mu + \\epsilon \\odot \\sigma$ isolates randomness in $\\epsilon$ and exposes a smooth deterministic path from $\\mathcal{L}_{\\text{recon}}$ back to both $\\mu$ and `logvar`. Option B is false (the Gaussian KL term is already analytical and does not use $z$ or $\\epsilon$), and Option C is false (both $\\mu$ and `logvar` receive gradients from reconstruction and KL).",
      sourceSection: "## 2. Variational AutoEncoders"
    },
    {
      id: "07-q05",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Beta-VAE Limiting Regimes",
      difficulty: "medium",
      question: "In the $\\beta$-VAE objective $\\mathcal{L} = \\mathcal{L}_{\\text{recon}}(x, \\hat{x}) + \\beta \\cdot D_{KL}(q_\\theta(z \\mid x) \\Vert{} \\mathcal{N}(0, I))$, what happens in the two extreme regimes $\\beta = 0$ and $\\beta \\gg 1$?",
      options: [
        "At $\\beta = 0$, the encoder drives $\\sigma \\to \\infty$ to maximise latent coverage with blurry outputs; at $\\beta \\gg 1$, the encoder shrinks $\\sigma \\to 0$ to match the prior tightly.",
        "At $\\beta = 0$, the model behaves like a deterministic AE ($\\sigma \\to 0$, sharp reconstructions, unmapped voids); at $\\beta \\gg 1$, posteriors collapse to $\\mathcal{N}(0, I)$ with blurry average outputs.",
        "At $\\beta = 0$, the KL term still prevents voids via reparameterisation noise $\\epsilon$; at $\\beta \\gg 1$, reconstructions become sharper because the latent space is forced to be strictly disentangled."
      ],
      answerIndex: 1,
      explanation: "With $\\beta = 0$, nothing penalises shrinking $\\sigma \\to 0$ or placing $\\mu$ anywhere, so the VAE reduces to a deterministic AE with sharp reconstructions but unmapped latent voids. With $\\beta \\gg 1$, the KL term dominates, forcing $q_\\theta(z \\mid x) \\to \\mathcal{N}(0, I)$ (posterior collapse) so $z$ carries no input information and the decoder outputs the dataset mean. Options A and C invert or misstate the variance and reconstruction effects.",
      sourceSection: "## 2. Variational AutoEncoders"
    },
    {
      id: "07-q06",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Other VAE Architectures",
      difficulty: "medium",
      question: "How do Conditional VAEs (cVAEs) and Very Deep VAEs (VDVAEs) each extend a standard single-latent-layer VAE?",
      options: [
        "cVAEs inject class labels $c$ exclusively into the decoder so the encoder remains purely unsupervised, while VDVAEs replace the KL divergence with an adversarial discriminator on deep features.",
        "cVAEs replace fully connected bottlenecks with 2D spatial feature maps for class separation, while VDVAEs deepen the encoder backbone while keeping a single 2D Gaussian latent bottleneck.",
        "cVAEs condition both encoder and decoder on auxiliary variable $c$ for controlled generation, while VDVAEs stack hierarchical multi-scale latent spaces to model global structure and fine detail."
      ],
      answerIndex: 2,
      explanation: "A cVAE supplies conditioning variable $c$ to both $q_\\theta(z \\mid x, c)$ and $p_\\phi(x \\mid z, c)$ so $z$ captures intra-class style while $c$ controls class identity. A VDVAE uses a deep hierarchy of multi-scale latent variables across resolutions to capture both coarse global structure and fine local texture. Options A and B misstate how cVAEs condition the encoder and how VDVAEs structure their latent variables.",
      sourceSection: "## 3. Other VAE architectures"
    },
    {
      id: "07-q07",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "ConvDecoder Output & Upsampling",
      difficulty: "medium",
      question: "In a convolutional VAE decoder trained on grayscale FashionMNIST images scaled to `[0, 1]` via `transforms.ToTensor()`, each upsampling stage pairs `nn.Upsample(scale_factor=2, mode='nearest')` with `nn.Conv2d` instead of `nn.ConvTranspose2d`, and the final layer applies `nn.Sigmoid()`. Why are these two design choices used?",
      options: [
        "Nearest-neighbour upsampling followed by `Conv2d` avoids `ConvTranspose2d` checkerboard artifacts, while `Sigmoid` bounds outputs to $(0, 1)$ matching `ToTensor()` image targets.",
        "Nearest-neighbour upsampling uses stored `MaxPool2d` argmax indices to invert spatial pooling losslessly, while `Sigmoid` scales reconstructed intensities into $[-1, 1]$ for `MSELoss`.",
        "Nearest-neighbour upsampling reduces memory by eliminating learnable decoder weights at higher resolutions, while `Sigmoid` normalises pixel intensities so each generated image sums to `1.0`."
      ],
      answerIndex: 0,
      explanation: "Pairing parameter-free `Upsample(mode='nearest')` with regular `Conv2d` avoids the uneven kernel overlap (checkerboard artifacts) common with `ConvTranspose2d`, and `Sigmoid` constrains predictions to $(0, 1)$ matching `transforms.ToTensor()`. Option B confuses `Upsample` with `MaxUnpool2d` and misstates `Sigmoid`'s range; Option C wrongly claims `Upsample` removes conv weights and confuses `Sigmoid` with `Softmax`.",
      sourceSection: "## 3. Convolutional VAE"
    },
    {
      id: "07-q08",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Class-Conditioned ConvVAE",
      difficulty: "hard",
      question: "A class-conditioned convolutional VAE injects learned class-label embeddings additively into both the encoder input (`x + enc_label_emb(oh)`) and the latent vector (`z + dec_label_emb(oh)`), keeping `latent_size=32`. Trained on FashionMNIST with identical hyperparameters and ELBO loss, it achieves a lower validation loss (`~22.6`) than the unconditional version (`~24.6`). Why does supplying class labels to **both** the encoder and decoder reduce the loss?",
      options: [
        "Class identity is supplied explicitly via embeddings, freeing $z$ to model only intra-class style while lowering both reconstruction difficulty and KL divergence.",
        "Label embeddings expand the effective bottleneck width from `32` to `42` dimensions, letting the decoder memorise training silhouettes with smaller `logvar`.",
        "Conditioning the encoder removes the Gaussian KL penalty on class-discriminative latent axes, so only intra-class coordinates are regularised toward $\\mathcal{N}(0, I)$."
      ],
      answerIndex: 0,
      explanation: "Because class identity $c$ is provided explicitly to both encoder and decoder via learned embeddings, $z$ no longer needs to spend capacity or KL budget encoding *which* class an image belongs to—it only models intra-class style (orientation, thickness, sleeve length). This eases reconstruction and keeps posteriors closer to $\\mathcal{N}(0, I)$, lowering both loss terms. Option B is false (additive conditioning `z + label_emb(oh)` keeps bottleneck width at `32`, not `42`), and Option C is false (KL divergence is still summed uniformly across all `32` latent dimensions).",
      sourceSection: "## 5. Expanding our ConVAE with Class-Conditioning"
    },
    {
      id: "07-q09",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Posterior Collapse Diagnosis",
      difficulty: "hard",
      question: "You train a $\\beta$-VAE on FashionMNIST and observe that after 10 epochs, the KL divergence has dropped to `~0.001`, training loss has plateaued, and every input image reconstructs as the exact same blurry average garment. What is the most accurate diagnosis?",
      options: [
        "$\\beta$ was set too close to `0`, causing the encoder to ignore the Gaussian prior and collapse every latent vector onto the same deterministic training mean.",
        "KL dominates reconstruction (e.g., $\\beta$ is too large), causing posterior collapse where $q_\\theta(z \\mid x) \\approx \\mathcal{N}(0, I)$ for every input $x$.",
        "Vanishing gradients through the decoder's final `Sigmoid` drove `logvar` toward $-\\infty$ ($\\sigma \\to 0$), collapsing the posterior onto a single point regardless of input $x$."
      ],
      answerIndex: 1,
      explanation: "When KL dominates reconstruction, the cheapest way to minimise total loss is setting $\\mu \\approx 0$ and $\\sigma \\approx 1$ for every $x$, driving $D_{KL} \\to 0$ (posterior collapse). Because $z$ becomes independent of $x$, the decoder outputs the dataset mean $\\mathbb{E}[x]$ for every input. Option A is wrong ($\\beta \\approx 0$ yields sharp reconstructions with *high* KL), and Option C is wrong ($\\sigma \\to 0$ drives $D_{KL} \\to +\\infty$, not `0`).",
      sourceSection: "## 2. Variational AutoEncoders"
    },
    {
      id: "07-q10",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "VAE Blurriness Mechanism",
      difficulty: "medium",
      question: "Why do samples generated by a VAE trained with pixel-wise MSE reconstruction loss appear noticeably blurrier than real images or GAN samples?",
      options: [
        "Because `MaxPool2d` followed by nearest-neighbour `Upsample` permanently discards high-frequency spatial gradients, preventing any convolutional decoder from rendering sharp edges.",
        "Because the reparameterisation noise $\\epsilon \\sim \\mathcal{N}(0, I)$ is injected directly into the reconstructed pixel grid during decoding, adding Gaussian blur proportional to $\\sigma$.",
        "Because pixel-wise MSE assumes an isotropic Gaussian likelihood that minimises squared error by averaging across uncertain edge locations, compounded by KL bottleneck compression."
      ],
      answerIndex: 2,
      explanation: "Under pixel-wise MSE, whenever there is uncertainty over exact edge placement or fine texture, predicting the pixel-wise mean across plausible configurations minimises squared error—producing blurry images. The KL bottleneck further compresses high-frequency detail. Option A is false (convolutional decoders can render sharp edges under adversarial losses), and Option B is false ($\\epsilon$ is sampled in latent space, not pixel space).",
      sourceSection: "## 2. Variational AutoEncoders"
    },
    {
      id: "07-q11",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Loss Reduction Mismatch",
      difficulty: "hard",
      question: "A VAE trained on `28 x 28` grayscale images (`B=128`, `latent_size=32`) uses the ELBO loss `F.mse_loss(recon, x, reduction='sum') + KLD`, where `KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())`. What happens if `F.mse_loss` is changed to PyTorch's default `reduction='mean'` while `KLD` remains summed?",
      options: [
        "Mean MSE divides by $128 \\times 784 = 100,352$ while KL stays summed, effectively multiplying $\\beta$ by $\\sim 10^5$ and triggering severe posterior collapse.",
        "Mean MSE averages only over the batch dimension `128`, making the reconstruction term `784` times larger than KL and turning the model into a deterministic AE.",
        "Mean MSE rescales gradients uniformly across both loss terms, leaving the KL-to-reconstruction balance unchanged as long as the learning rate is scaled up proportionally."
      ],
      answerIndex: 0,
      explanation: "`F.mse_loss(..., reduction='mean')` averages over *every* element ($B \\times C \\times H \\times W = 128 \\times 1 \\times 28 \\times 28 = 100,352$), whereas `KLD` sums over $128 \\times 32 = 4,096$ latent entries. Thus `KLD` overwhelms `MSE` by orders of magnitude, acting like a massive $\\beta$ and causing posterior collapse. Option B misstates how `reduction='mean'` normalises, and Option C falsely assumes both terms are rescaled equally.",
      sourceSection: "## 2. Training Helper Functions"
    },
    {
      id: "07-q12",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Spatial Padding Design",
      difficulty: "medium",
      question: "A convolutional VAE for `28 x 28` grayscale images uses an encoder with three convolutional blocks—each ending in `MaxPool2d(2)`—and a symmetric decoder with three `2x` upsampling stages followed by a `2`-pixel border crop (`[:, :, 2:-2, 2:-2]`). Why does the first encoder layer use `nn.Conv2d(1, 20, kernel_size=3, padding=3)` (default `stride=1, dilation=1`) rather than standard `padding=1`?",
      options: [
        "To expand the effective kernel size from `3 x 3` to `7 x 7` so the first layer captures global garment silhouettes before `BatchNorm2d` normalises channels.",
        "To pad `28 x 28` up to `32 x 32` so three `MaxPool2d(2)` stages halve cleanly (`32->16->8->4`) and three `2x` upsamples mirror back to `32 x 32` before cropping.",
        "Because PyTorch's `padding='same'` in the second and third convolutional blocks raises a `RuntimeError` whenever spatial dimensions are odd numbers like `7 x 7`."
      ],
      answerIndex: 1,
      explanation: "With `k=3` and `padding=3`, $28 + 2(3) - 3 + 1 = 32$, which divides evenly by $2^3 = 8$ down to `4 x 4`. The decoder then symmetrically upsamples `4 -> 8 -> 16 -> 32` and centre-crops `z[:, :, 2:-2, 2:-2]` back to `28 x 28`. Option A is false (padding does not change kernel size or receptive field), and Option C is false (`padding='same'` supports odd spatial sizes).",
      sourceSection: "## 3. Convolutional VAE"
    },
    {
      id: "07-q13",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Conditioning & Evaluation Diagnostics",
      difficulty: "hard",
      question: "A student adapts a convolutional VAE (whose encoder and decoder both contain `BatchNorm2d` layers) for class-conditioned generation by adding label embeddings **only** to the decoder (leaving the encoder unconditional), and then samples a single image (`B=1`) via `model.decoder(gen_z, labels)` without calling `model.eval()`. What combined failure occurs?",
      options: [
        "The encoder drops class information entirely so reconstructions ignore the target class, while `BatchNorm2d` freezes its affine weights $\\gamma, \\beta$ when `B=1` in train mode.",
        "The encoder still packs class identity into $z$ (weakening $c$/style disentanglement), while `BatchNorm2d` uses noisy single-sample batch stats instead of running stats.",
        "Omitting encoder labels causes `ELBO` to skip KL updates on `logvar`, while `Upsample(mode='nearest')` raises a `ValueError` during single-sample decoding without `model.eval()`."
      ],
      answerIndex: 1,
      explanation: "Without class conditioning in the encoder, $q_\\theta(z \\mid x)$ still encodes class identity into $z$, creating class-dependent latent clusters that conflict with the decoder's label embedding and weaken disentanglement. Meanwhile, the decoder contains `BatchNorm2d` layers; without `model.eval()`, they compute statistics from the single `B=1` sample instead of stored running statistics, degrading sample quality. Option A is false (an unconditional encoder retains class info in $z$, and `BatchNorm2d` does not freeze $\\gamma, \\beta$), and Option C is false (`ELBO` still updates `logvar` and `Upsample` is mode-independent).",
      sourceSection: "## 4. Train your ConvVAE & ## 5. Expanding our ConVAE with Class-Conditioning"
    },
    {
      id: "07-q14",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Linear VAE Shape Trace",
      difficulty: "medium",
      question: "Trace the `MNISTVAE` below for an input batch `x` of shape `(64, 1, 28, 28)`:\n```python\nclass MNISTVAE(nn.Module):\n    def __init__(self, latent_size=16):\n        super().__init__()\n        self.enc = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())\n        self.mu_layer = nn.Linear(64, latent_size)\n        self.logvar_layer = nn.Linear(64, latent_size)\n        self.dec = nn.Sequential(nn.Linear(latent_size, 64), nn.ReLU(), nn.Linear(64, 784), nn.Sigmoid())\n    def forward(self, x):\n        h = self.enc(x.view(-1, 784))\n        mu, logvar = self.mu_layer(h), self.logvar_layer(h)\n        z = mu + torch.randn_like(logvar) * torch.exp(0.5 * logvar)\n        return self.dec(z).view(-1, 1, 28, 28), mu, logvar, z\n```\nWhat are the shapes of `mu`, `z`, and the reconstructed image `x_hat`?",
      options: [
        "`mu`: `(64, 16)`, `z`: `(64, 32)`, `x_hat`: `(64, 1, 28, 28)`",
        "`mu`: `(64, 1, 16)`, `z`: `(64, 16)`, `x_hat`: `(64, 784)`",
        "`mu`: `(64, 16)`, `z`: `(64, 16)`, `x_hat`: `(64, 1, 28, 28)`"
      ],
      answerIndex: 2,
      explanation: "`x.view(-1, 784)` maps `(64, 1, 28, 28)` to `(64, 784)`. `self.enc` outputs `h` of shape `(64, 64)`. Both `mu_layer` and `logvar_layer` output `(64, 16)`. Element-wise reparameterisation preserves `(64, 16)` for `z` (it does not concatenate `mu` and `logvar`). `self.dec(z)` produces `(64, 784)`, reshaped by `.view(-1, 1, 28, 28)` to `(64, 1, 28, 28)`. Option A wrongly assumes `z` concatenates `mu` and `logvar`; Option B keeps an extra channel dim on `mu` and forgets the final `.view`.",
      sourceSection: "## 2. Variational AutoEncoders"
    },
    {
      id: "07-q15",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "ConvEncoder Shape Trace",
      difficulty: "medium",
      question: "Given an input batch `x` of shape `(32, 1, 28, 28)` and `ConvEncoder` below (defaults: `stride=1, dilation=1` for `Conv2d`; `stride=2` for `MaxPool2d(2)`):\n```python\nself.encoder = nn.Sequential(\n    nn.Conv2d(1, 20, kernel_size=3, padding=3),\n    nn.BatchNorm2d(20), nn.GELU(), nn.MaxPool2d(2),\n    nn.Conv2d(20, 40, kernel_size=3, padding='same'),\n    nn.BatchNorm2d(40), nn.GELU(), nn.MaxPool2d(2),\n    nn.Conv2d(40, 60, kernel_size=3, padding='same'),\n    nn.BatchNorm2d(60), nn.GELU(), nn.MaxPool2d(2),\n)\n```\nWhat is the shape of `self.encoder(x)` immediately before flattening, and what is `self.flatten_dim`?",
      options: [
        "`(32, 60, 4, 4)` and `flatten_dim = 960`",
        "`(32, 60, 3, 3)` and `flatten_dim = 540`",
        "`(32, 40, 4, 4)` and `flatten_dim = 640`"
      ],
      answerIndex: 0,
      explanation: "Block 1: `Conv2d(1, 20, k=3, p=3)` yields $28 + 2(3) - 3 + 1 = 32 \\times 32$; `MaxPool2d(2)` gives `(32, 20, 16, 16)`. Block 2: `padding='same'` preserves `16 x 16` with `40` channels; `MaxPool2d(2)` gives `(32, 40, 8, 8)`. Block 3: `padding='same'` preserves `8 x 8` with `60` channels; `MaxPool2d(2)` gives `(32, 60, 4, 4)`. Flattening per sample gives $60 \\times 4 \\times 4 = 960$. Option B forgets the `padding=3` expansion to `32`, and Option C uses the wrong final channel count.",
      sourceSection: "## 3. Convolutional VAE"
    },
    {
      id: "07-q16",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "ConvDecoder Shape Trace",
      difficulty: "medium",
      question: "Trace `ConvDecoder(input_channels=1, latent_size=32)` on latent batch `z` of shape `(16, 32)` (defaults `stride=1, dilation=1`):\n```python\nz = self.proj(z).view(-1, 60, 4, 4)  # proj: Linear(32, 960)\n# decoder:\n# Conv2d(60, 60, k=1) -> BN -> GELU -> Upsample(scale_factor=2)\n# Conv2d(60, 40, k=3, padding='same') -> BN -> GELU -> Upsample(scale_factor=2)\n# Conv2d(40, 20, k=3, padding='same') -> BN -> GELU -> Upsample(scale_factor=2)\n# Conv2d(20, 1, k=3, padding='same') -> Sigmoid()\nz = self.decoder(z)\nreturn z[:, :, 2:-2, 2:-2]\n```\nWhat are the shapes of `z` immediately **before** and **after** `z[:, :, 2:-2, 2:-2]`?",
      options: [
        "Before: `(16, 20, 32, 32)`, After: `(16, 1, 28, 28)`",
        "Before: `(16, 1, 32, 32)`, After: `(16, 1, 28, 28)`",
        "Before: `(16, 1, 32, 32)`, After: `(16, 1, 30, 30)`"
      ],
      answerIndex: 1,
      explanation: "Starting from `(16, 60, 4, 4)`, three `Upsample(scale_factor=2)` stages map spatial size `4 -> 8 -> 16 -> 32`, and the final `Conv2d(20, 1, k=3, padding='same')` reduces channels `20 -> 1` at `32 x 32`, giving `(16, 1, 32, 32)`. Slicing `2:-2` removes 2 pixels from each side ($32 - 4 = 28$), yielding `(16, 1, 28, 28)`. Option A forgets the final `20 -> 1` conv, and Option C subtracts only `2` instead of `4`.",
      sourceSection: "## 3. Convolutional VAE"
    },
    {
      id: "07-q17",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Conditioned ConvVAE Shape Trace",
      difficulty: "hard",
      question: "In `ConvVAEConditioned`, `x` has shape `(128, 1, 28, 28)`, `labels` has shape `(128,)` (values `0..9`), and `latent_size=32`:\n```python\n# In ConvEncoderConditioned.forward(x, labels):\noh = one_hot_batch(labels, num_classes=10)\nx_cond = x + self.enc_label_emb(oh).view(-1, 1, 28, 28)  # Linear(10, 784)\nmu, logvar = super().forward(x_cond)\n# In ConvDecoderConditioned.forward(z, labels):\nz_cond = z + self.dec_label_emb(oh)                      # Linear(10, 32)\n```\nWhat are the shapes of `x_cond` and `z_cond`?",
      options: [
        "`x_cond`: `(128, 2, 28, 28)`, `z_cond`: `(128, 42)`",
        "`x_cond`: `(128, 1, 28, 28)`, `z_cond`: `(128, 42)`",
        "`x_cond`: `(128, 1, 28, 28)`, `z_cond`: `(128, 32)`"
      ],
      answerIndex: 2,
      explanation: "`one_hot_batch` produces `(128, 10)`. `enc_label_emb(oh)` maps `(128, 10)` to `(128, 784)`, reshaped to `(128, 1, 28, 28)`, and element-wise addition (`+`) preserves `(128, 1, 28, 28)`. Similarly, `dec_label_emb(oh)` maps `(128, 10)` to `(128, 32)`, and adding it to `z` `(128, 32)` preserves `(128, 32)`. Options A and B confuse additive conditioning (`+`) with concatenation (`2` channels or `32 + 10 = 42` latent dims).",
      sourceSection: "## 5. Expanding our ConVAE with Class-Conditioning"
    },
    {
      id: "07-q18",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Shape Mismatch Trace",
      difficulty: "hard",
      question: "In `ConvEncoder`, the first layer is accidentally changed from `padding=3` to `padding=1` (defaults `stride=1, dilation=1` for `Conv2d`; `stride=2` for `MaxPool2d(2)`):\n```python\nself.encoder = nn.Sequential(\n    nn.Conv2d(1, 20, kernel_size=3, padding=1),\n    nn.BatchNorm2d(20), nn.GELU(), nn.MaxPool2d(2),\n    nn.Conv2d(20, 40, kernel_size=3, padding='same'),\n    nn.BatchNorm2d(40), nn.GELU(), nn.MaxPool2d(2),\n    nn.Conv2d(40, 60, kernel_size=3, padding='same'),\n    nn.BatchNorm2d(60), nn.GELU(), nn.MaxPool2d(2),\n)\nx = self.encoder(x).view(-1, 60 * 4 * 4)\n```\nFor input `(B, 1, 28, 28)`, what is the shape before `.view`, and how does `.view(-1, 960)` behave for `B=8` vs `B=16`?",
      options: [
        "Shape is `(B, 60, 3, 3)`; `.view(-1, 960)` raises a `RuntimeError` for **both** `B=8` and `B=16` because $540 \\neq 960$.",
        "Shape is `(B, 60, 4, 4)` because `MaxPool2d(2)` rounds $7/2$ up to `4`; `.view(-1, 960)` therefore succeeds for both `B=8` and `B=16`.",
        "Shape is `(B, 60, 3, 3)`; `B=8` crashes (`4320 % 960 != 0`), whereas `B=16` silently reshapes into corrupted batch `(9, 960)` (`8640 / 960 = 9`)."
      ],
      answerIndex: 2,
      explanation: "With `padding=1`, spatial sizes trace `28 -> 14 -> 7 -> floor(7/2) = 3`, giving `(B, 60, 3, 3)` (`540` elements/sample). For `B=8`, total elements $8 \\times 540 = 4,320$ is not divisible by `960` ($4.5$), raising `RuntimeError`. For `B=16`, $16 \\times 540 = 8,640 = 9 \\times 960$, so `.view(-1, 960)` silently succeeds with a corrupted batch size of `9`, crashing later in `F.mse_loss`. Option A misses that `.view(-1, 960)` checks total element divisibility rather than per-sample size; Option B wrongly assumes `MaxPool2d(2)` uses ceiling (`ceil_mode=False` by default).",
      sourceSection: "## 3. Convolutional VAE"
    },
    {
      id: "07-q19",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "Linear VAE Encoder Parameters",
      difficulty: "medium",
      question: "How many total trainable parameters are in the VAE encoder below (PyTorch default `bias=True` for all `nn.Linear` layers)?\n```python\nself.backbone = nn.Sequential(\n    nn.Linear(784, 128), nn.ReLU(),\n    nn.Linear(128, 64), nn.ReLU()\n)\nself.mu_layer = nn.Linear(64, 16)\nself.logvar_layer = nn.Linear(64, 16)\n```",
      options: [
        "`110,816`",
        "`109,776`",
        "`110,592`"
      ],
      answerIndex: 0,
      explanation: "Count weights + biases for every `nn.Linear` (`ReLU` has `0` params):\n- `Linear(784, 128)`: $784 \\times 128 + 128 = 100,352 + 128 = 100,480$\n- `Linear(128, 64)`: $128 \\times 64 + 64 = 8,192 + 64 = 8,256$\n- `mu_layer = Linear(64, 16)`: $64 \\times 16 + 16 = 1,040$\n- `logvar_layer = Linear(64, 16)`: $64 \\times 16 + 16 = 1,040$\nTotal $= 100,480 + 8,256 + 1,040 + 1,040 = 110,816$. Option B forgets one of the two parallel latent heads (`-1,040`), and Option C omits all `224` bias terms (`110,592`).",
      sourceSection: "## 2. Variational AutoEncoders"
    },
    {
      id: "07-q20",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "ConvEncoder Mixed-Bias Parameters",
      difficulty: "hard",
      question: "How many total trainable parameters are in the two-block `ConvEncoder` slice below (defaults: `bias=True` unless explicitly overridden; `affine=True` for `BatchNorm2d`)?\n```python\nslice_enc = nn.Sequential(\n    nn.Conv2d(1, 20, kernel_size=3, padding=3),\n    nn.BatchNorm2d(20), nn.GELU(), nn.MaxPool2d(2),\n    nn.Conv2d(20, 40, kernel_size=3, padding='same', bias=False),\n    nn.BatchNorm2d(40), nn.GELU(), nn.MaxPool2d(2)\n)\n```",
      options: [
        "`7,560`",
        "`7,520`",
        "`7,400`"
      ],
      answerIndex: 1,
      explanation: "- `Conv2d(1, 20, k=3, bias=True)`: $20 \\times (1 \\times 3 \\times 3 + 1) = 200$ (padding adds `0` params).\n- `BatchNorm2d(20)`: $2 \\times 20 = 40$ ($\\gamma, \\beta$).\n- `Conv2d(20, 40, k=3, bias=False)`: $40 \\times (20 \\times 3 \\times 3) = 7,200$ (no bias).\n- `BatchNorm2d(40)`: $2 \\times 40 = 80$.\n- `GELU` and `MaxPool2d`: `0`.\nTotal $= 200 + 40 + 7,200 + 80 = 7,520$. Option A misses `bias=False` on the second conv (`+40`), and Option C forgets both `BatchNorm2d` affine parameter sets (`-120`).",
      sourceSection: "## 3. Convolutional VAE"
    },
    {
      id: "07-q21",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "Class-Conditioning Parameter Overhead",
      difficulty: "medium",
      question: "Converting an unconditional convolutional VAE (`input_channels=1, latent_size=32`) on `28 x 28` 10-class images into a class-conditioned VAE adds two linear embedding layers (default `bias=True`):\n```python\n# In encoder:\nself.label_emb = nn.Linear(10, 1 * 28 * 28)\n# In decoder:\nself.label_emb = nn.Linear(10, 32)\n```\nHow many **additional** trainable parameters do these two layers introduce in total?",
      options: [
        "`8,160`",
        "`8,624`",
        "`8,976`"
      ],
      answerIndex: 2,
      explanation: "- Encoder `Linear(10, 784)`: $10 \\times 784 + 784 = 7,840 + 784 = 8,624$.\n- Decoder `Linear(10, 32)`: $10 \\times 32 + 32 = 320 + 32 = 352$.\nTotal added $= 8,624 + 352 = 8,976$. Option A omits the `816` bias terms (`7,840 + 320 = 8,160`), and Option B counts only the encoder's `label_emb`.",
      sourceSection: "## 5. Expanding our ConVAE with Class-Conditioning"
    },
    {
      id: "07-q22",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "ConvVAE Bottleneck & First Decoder Stage",
      difficulty: "hard",
      question: "In a convolutional VAE (`input_channels=1, latent_size=32`), how many total trainable parameters are in the bottleneck and first decoder stage below (defaults: `bias=True` for `Linear`/`Conv2d`, `affine=True` for `BatchNorm2d`)?\n```python\nmu_layer = nn.Linear(960, 32)\nlogvar_layer = nn.Linear(960, 32)\nproj = nn.Linear(32, 960)\ndec_stage1 = nn.Sequential(\n    nn.Conv2d(60, 60, kernel_size=1),\n    nn.BatchNorm2d(60),\n    nn.GELU(),\n    nn.Upsample(scale_factor=2, mode='nearest')\n)\n```",
      options: [
        "`96,964`",
        "`96,036`",
        "`96,844`"
      ],
      answerIndex: 0,
      explanation: "- `mu_layer = Linear(960, 32)`: $960 \\times 32 + 32 = 30,752$.\n- `logvar_layer = Linear(960, 32)`: $30,752$.\n- `proj = Linear(32, 960)`: $32 \\times 960 + 960 = 31,680$ (bias is `960`, not `32`).\n- `Conv2d(60, 60, k=1, bias=True)`: $60 \\times (60 \\times 1 \\times 1 + 1) = 3,660$.\n- `BatchNorm2d(60)`: $2 \\times 60 = 120$.\n- `GELU()` and `Upsample(...)`: `0` each.\nTotal $= 30,752 + 30,752 + 31,680 + 3,660 + 120 = 96,964$. Option B mistakenly uses `32` instead of `960` for `proj`'s bias (`-928`), and Option C omits `BatchNorm2d(60)`'s `120` affine parameters.",
      sourceSection: "## 3. Convolutional VAE"
    },
    {
      id: "07-q23",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Reparameterisation Variance Scale Bug",
      difficulty: "hard",
      question: "Spot the bug in the VAE `sample` method below, assuming the KL loss computes `-0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())`:\n```python\ndef sample(self, mu, log_var):\n    std = torch.exp(log_var)\n    eps = torch.randn_like(std)\n    return mu + eps * std\n```\nWhat mathematical inconsistency does this bug create?",
      options: [
        "It scales $\\epsilon$ by $\\sigma^2$ (`exp(log_var)`) instead of $\\sigma$ (`exp(0.5 * log_var)`), so $z$ is sampled from $\\mathcal{N}(\\mu, \\sigma^4 I)$ while the KL term regularises $\\mathcal{N}(\\mu, \\sigma^2 I)$.",
        "Omitting `0.5` causes `torch.exp(log_var)` to block gradient flow whenever `log_var` is negative, preventing the encoder from ever reducing posterior variance below `1.0`.",
        "Omitting `0.5` doubles the effective weight $\\beta$ of the KL divergence term relative to MSE, while keeping the sampled distribution of $z$ statistically identical to $\\mathcal{N}(\\mu, \\sigma^2 I)$."
      ],
      answerIndex: 0,
      explanation: "Since `log_var` represents $\\log(\\sigma^2)$, the standard deviation is $\\sigma = \\exp(0.5 \\cdot \\text{log\\_var})$. Computing `std = torch.exp(log_var)` sets the multiplier to $\\sigma^2$, so `mu + eps * std` actually has variance $(\\sigma^2)^2 = \\sigma^4$, contradicting the KL term's $\\sigma^2$. Option B is false (`exp` is smooth and differentiable everywhere), and Option C is false (the KL weight is unchanged while the sampled variance is squared).",
      sourceSection: "## 2. Variational AutoEncoders & ## 3. Convolutional VAE"
    },
    {
      id: "07-q24",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Latent Head Activation Bug",
      difficulty: "medium",
      question: "A developer adds `F.relu` to both latent heads of `ConvEncoder`:\n```python\ndef forward(self, x):\n    h = self.encoder(x).view(-1, self.flatten_dim)\n    mu = F.relu(self.mu_layer(h))\n    logvar = F.relu(self.logvar_layer(h))\n    return mu, logvar\n```\nWhat failure does this introduce during VAE training?",
      options: [
        "Applying `F.relu` makes `mu` and `logvar` non-differentiable at `0`, causing PyTorch autograd to raise a `RuntimeError` during the first backward pass.",
        "It restricts $\\mu \\ge 0$ and $\\log \\sigma^2 \\ge 0$ ($\\sigma \\ge 1$), blocking negative latent means and narrow variances ($\\sigma < 1$) needed for reconstruction.",
        "It bounds $\\sigma \\in (0, 1)$ by clipping negative log-variances, preventing the posterior from ever expanding to match the unit variance of the $\\mathcal{N}(0, I)$ prior."
      ],
      answerIndex: 1,
      explanation: "Both $\\mu$ and $\\log \\sigma^2$ must span $(-\\infty, +\\infty)$. `F.relu` forces $\\mu \\ge 0$ (blocking half the prior) and $\\log \\sigma^2 \\ge 0 \\implies \\sigma = \\exp(0.5 \\cdot \\text{logvar}) \\ge 1$, so the encoder can never tighten variance below `1` to encode inputs accurately. Option A is false (`F.relu` has a subgradient at `0`), and Option C reverses the bound ($\\sigma \\ge 1$, not $\\sigma \\in (0, 1)$).",
      sourceSection: "## 2. Variational AutoEncoders"
    },
    {
      id: "07-q25",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Inverted KL Divergence Sign Bug",
      difficulty: "hard",
      question: "Spot the bug in the custom `ELBO` loss implementation below (minimised by Adam):\n```python\ndef forward(self, recon, x, mu, logvar):\n    recon_loss = F.mse_loss(recon, x, reduction='sum')\n    kld_loss = 0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())  # <-- bug\n    return recon_loss + self.beta * kld_loss\n```\nWhat happens to `mu`, `logvar`, and the total loss during training?",
      options: [
        "Because `kld_loss` is always positive without the minus sign, the optimiser drives $\\mu \\to 0$ and $\\sigma \\to 1$ twice as fast, causing immediate posterior collapse.",
        "Training converges normally because `recon_loss` is strictly positive and offsets the flipped sign, only shifting the logged loss downward by a constant offset.",
        "`kld_loss` becomes negative (minimised by maximising $D_{KL}$), so gradient descent drives $\\mu^2 \\to \\infty$ and `logvar` $\\to \\pm\\infty$ until the loss explodes to $-\\infty$ / `NaN`."
      ],
      answerIndex: 2,
      explanation: "Since $D_{KL}(q \\Vert{} p) = -\\frac{1}{2}\\sum(1 + \\log\\sigma^2 - \\mu^2 - \\sigma^2) \\ge 0$, dropping the leading minus sign makes `kld_loss` $= -D_{KL} \\le 0$. Minimising `-D_KL` actively *maximises* divergence from $\\mathcal{N}(0, I)$, pushing $|\\mu|$ and `logvar.exp()` to infinity until overflow/`NaN`. Options A and B fail to recognise that the expression inside `torch.sum(...)` is $\\le 0$.",
      sourceSection: "## 2. Variational AutoEncoders & ## 2. Training Helper Functions"
    },
    {
      id: "07-q26",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Device Mismatch in One-Hot Conditioning",
      difficulty: "medium",
      question: "Spot the bug in `one_hot_batch` below when training a class-conditioned VAE on a GPU (where `labels` is a 1D tensor of class indices on `device = 'cuda'`):\n```python\ndef one_hot_batch(labels, num_classes=10):\n    batch_size = labels.size(0)\n    one_hot = torch.zeros(batch_size, num_classes)\n    one_hot.scatter_(1, labels.unsqueeze(1), 1)\n    return one_hot\n```\nWhich line triggers the failure and what is the cleanest fix?",
      options: [
        "`labels.unsqueeze(1)` fails because `scatter_` requires 1D index tensors; pass `labels` directly without `unsqueeze(1)`.",
        "`one_hot.scatter_(...)` raises a CPU/CUDA device mismatch `RuntimeError`; allocate `torch.zeros(batch_size, num_classes, device=labels.device)`.",
        "`torch.zeros(...)` creates an `int64` tensor incompatible with `nn.Linear`; cast `one_hot` with `.float()` before returning."
      ],
      answerIndex: 1,
      explanation: "`labels` lives on `'cuda'`, whereas `torch.zeros(batch_size, num_classes)` allocates `one_hot` on `'cpu'` by default, so `one_hot.scatter_(1, labels.unsqueeze(1), 1)` immediately raises a CPU/CUDA device mismatch `RuntimeError`. Passing `device=labels.device` directly to `torch.zeros` fixes it cleanly without an unnecessary CPU allocation and transfer. Option A is false (`scatter_` along `dim=1` requires a 2D index tensor matching `one_hot`'s rank), and Option C is false (`torch.zeros` defaults to `torch.float32`).",
      sourceSection: "## 5. Expanding our ConVAE with Class-Conditioning"
    }
  ]
});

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
    },
    {
      id: "07-q27",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Diagonal Covariance Assumption",
      difficulty: "medium",
      question: "A standard Variational Autoencoder encoder maps an input $x$ to two $d$-dimensional vectors $\\mu(x)$ and $\\log \\sigma^2(x)$ rather than a full $d \\times d$ covariance matrix $\\Sigma(x)$. What modelling assumption does this encode, and what is its main practical advantage?",
      options: [
        "It assumes latent coordinates share identical variance across all $d$ axes, allowing a single scalar `logvar` head to regularise every posterior dimension uniformly.",
        "It assumes latent variables follow a non-parametric mixture over pixel intensities, removing the need for a Gaussian prior $p(z) = \\mathcal{N}(0, I)$ during KL computation.",
        "It assumes latent dimensions are conditionally independent given $x$ (diagonal covariance), cutting head outputs from $O(d^2)$ to $O(d)$ with a simple per-dimension KL sum."
      ],
      answerIndex: 2,
      explanation: "Parameterising $q_\\theta(z \\mid x) = \\mathcal{N}(\\mu(x), \\text{diag}(\\sigma^2(x)))$ assumes zero off-diagonal covariance (conditional independence across latent dimensions given $x$). This shrinks covariance outputs from $O(d^2)$ to $O(d)$ and lets the KL divergence against $\\mathcal{N}(0, I)$ decompose into an exact sum over individual dimensions $j$. Option A is false (each dimension has its own variance $\\sigma_j^2$), and Option B is false (the posterior and prior are both Gaussian).",
      sourceSection: "## 2. Variational AutoEncoders"
    },
    {
      id: "07-q28",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Autoencoders vs PCA & Interpretability",
      difficulty: "medium",
      question: "How does a multi-layer non-linear Autoencoder differ from Principal Component Analysis (PCA) for dimensionality reduction, and why are its bottleneck coordinates rarely directly human-interpretable attributes?",
      options: [
        "Non-linear activations let it compress curved data manifolds beyond PCA's linear subspace, while unsupervised reconstruction gives no constraint aligning axes to human semantics.",
        "Non-linear activations force bottleneck vectors to remain strictly orthogonal like PCA, while `MSELoss` rotates latent axes randomly after every mini-batch update.",
        "An Autoencoder requires class labels during encoding to outperform PCA's linear projection, so its bottleneck axes only become interpretable when trained with cross-entropy loss."
      ],
      answerIndex: 0,
      explanation: "Because of non-linear activations (`ReLU`, `GELU`), an Autoencoder learns a curved low-dimensional manifold rather than PCA's flat linear orthogonal projection. However, minimising reconstruction error alone can achieve the same loss under arbitrary entangled latent parameterisations, so individual coordinates do not automatically correspond to semantic attributes like smile or stroke width. Option B is false (AE latent axes are not constrained to be orthogonal), and Option C is false (standard AEs are unsupervised).",
      sourceSection: "## 1. AutoEncoders"
    },
    {
      id: "07-q29",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "MSE vs BCE Reconstruction Likelihoods",
      difficulty: "hard",
      question: "A VAE whose decoder ends in `nn.Sigmoid()` is trained on grayscale images scaled to `[0, 1]`. How do `F.mse_loss(recon, x, reduction='sum')` and `F.binary_cross_entropy(recon, x, reduction='sum')` differ in their underlying probabilistic assumptions?",
      options: [
        "MSE models pixel intensities as categorical class logits over `256` discrete grey levels, whereas BCE models a continuous Gaussian noise residual around each pixel.",
        "MSE corresponds to an isotropic Gaussian pixel likelihood with constant variance, whereas BCE treats each pixel as a Bernoulli probability and penalises confident errors near `0` or `1` more steeply.",
        "MSE enforces a zero-mean unit-variance Gaussian prior on pixel outputs directly, whereas BCE replaces the latent KL divergence penalty with an information-theoretic entropy term."
      ],
      answerIndex: 1,
      explanation: "Under maximum likelihood, minimising squared error $\\Vert x - \\hat{x} \\Vert^2$ corresponds to assuming $p_\\phi(x \\mid z) = \\mathcal{N}(\\hat{x}, \\sigma_x^2 I)$ with fixed variance, whereas binary cross-entropy corresponds to factorised Bernoulli pixel likelihoods $\\hat{x}_i \\in (0, 1)$ whose logarithmic penalty grows sharply for confident errors near `0` or `1`. Option A swaps the continuous/discrete interpretations, and Option C falsely claims BCE replaces the KL regulariser.",
      sourceSection: "## 1. AutoEncoders & ## 2. Variational AutoEncoders"
    },
    {
      id: "07-q30",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Additive Projection vs Channel Concatenation",
      difficulty: "medium",
      question: "To build a 10-class conditional convolutional VAE on `1 x 28 x 28` images, a developer projects one-hot labels via `nn.Linear(10, 784)`, reshapes to `(B, 1, 28, 28)`, and adds them to `x` before calling an existing unconditional encoder, rather than concatenating `10` constant label channels to `x`. What is the primary architectural benefit?",
      options: [
        "Additive projection eliminates all trainable conditioning parameters in the encoder, whereas channel concatenation introduces a dense projection matrix at every pooling stage.",
        "Additive projection enforces class conditioning strictly inside the KL divergence term, whereas channel concatenation only modifies the decoder's `Sigmoid` output layer.",
        "Additive projection keeps the encoder's input channel count at `1` so the base convolutional backbone is reused unchanged while learning class-specific spatial templates."
      ],
      answerIndex: 2,
      explanation: "Adding a learned `(B, 1, 28, 28)` label projection preserves `input_channels = 1`, allowing the conditional encoder to inherit and reuse the unconditional convolutional backbone directly while learning the optimal spatial bias per class. Concatenating `10` channels requires changing the first `Conv2d` to accept `11` input channels. Option A is false (`Linear(10, 784)` adds `8,624` trainable parameters), and Option B misstates where conditioning acts.",
      sourceSection: "## 5. Expanding our ConVAE with Class-Conditioning"
    },
    {
      id: "07-q31",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Inference Roles of Encoder, Mean, and Sample",
      difficulty: "hard",
      question: "After training a VAE, why is the encoder discarded during pure unconditional image generation, whereas when visualising a validation set's 2D latent space, what differs between plotting $\\mu(x)$ versus plotting reparameterised samples $z = \\mu(x) + \\epsilon \\odot \\sigma(x)$?",
      options: [
        "KL aligns posteriors with $\\mathcal{N}(0, I)$, so decoding draws $z \\sim \\mathcal{N}(0, I)$ directly; $\\mu(x)$ shows posterior centres while $z$ adds each point's spread $\\sigma(x)$.",
        "The encoder is discarded because `logvar_layer` is disabled under `model.eval()`; plotting $\\mu(x)$ displays raw pixel means while $z$ displays unregularised deterministic Autoencoder codes.",
        "The encoder is discarded only when $\\beta > 1$ forces $\\sigma = 0$; plotting $\\mu(x)$ shows unit-norm vectors on a hypersphere while $z$ projects those vectors back onto the pixel grid."
      ],
      answerIndex: 0,
      explanation: "Because KL regularisation encourages the encoded posteriors to fill $\\mathcal{N}(0, I)$, generating novel images only requires sampling $z \\sim \\mathcal{N}(0, I)$ and running the decoder—no input image or encoder is needed. When inspecting validation embeddings, $\\mu(x)$ gives the exact posterior mode/centre per sample, whereas $z$ reflects the stochastic spread $\\sigma(x)$ around each mean. Option B is false (`logvar_layer` still runs in `eval()`), and Option C is false ($\\beta \\gg 1$ drives $\\sigma \\to 1$, not `0`).",
      sourceSection: "## 2. Variational AutoEncoders"
    },
    {
      id: "07-q32",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Bottleneck Capacity & Underfitting Diagnosis",
      difficulty: "medium",
      question: "A deterministic MLP Autoencoder (`784 -> 128 -> 64 -> latent_size -> 64 -> 128 -> 784`) with `latent_size = 2` is trained for 15 epochs on MNIST. Both training and validation MSE plateau together at `0.0388`, and reconstructed digits appear somewhat blurry and lose fine stroke variations. What is the primary cause?",
      options: [
        "Severe overfitting to the training split: the `128`-unit hidden layers memorised training noise, so adding `Dropout(0.5)` is needed to sharpen validation reconstructions.",
        "Information-bottleneck underfitting: compressing `784` pixels into only `2` scalar coordinates discards fine digit details, so increasing `latent_size` improves fidelity.",
        "Posterior collapse from implicit Gaussian regularisation: the `2`-dimensional bottleneck converged to $\\mathcal{N}(0, I)$, forcing the decoder to output the global dataset average."
      ],
      answerIndex: 1,
      explanation: "Matching training and validation losses (`0.0388` vs `0.0388`) rule out overfitting. Instead, forcing all 10 digit classes and their stylistic variations through a `2`-dimensional bottleneck severely limits representational capacity (underfitting); widening `latent_size` (e.g., to `16` or `32`) preserves finer structure. Option A misdiagnoses underfitting as overfitting, and Option C falsely attributes VAE posterior collapse to a deterministic Autoencoder.",
      sourceSection: "## 1. AutoEncoders"
    },
    {
      id: "07-q33",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Epoch Loss Logging Bug with Sum Reduction",
      difficulty: "hard",
      question: "A VAE training loop computes `loss = F.mse_loss(recon, x, reduction='sum') + kld_sum` (both summed across all `B = 128` samples in the batch), runs `loss.backward(); optimizer.step()`, and logs epoch loss with `train_loss += loss.item() * len(x)` followed by `train_loss / len(train_loader.dataset)`. What is the exact consequence?",
      options: [
        "Gradients are scaled up by `128x` relative to a mean-reduced loss, causing `Adam` updates to diverge unless the learning rate is divided by `len(train_loader.dataset)`.",
        "Because `loss.item()` already averages over the batch, multiplying by `len(x)` produces the exact per-sample ELBO loss regardless of whether `reduction='sum'` or `'mean'` is used.",
        "The learned weights are unaffected, but the logged epoch loss is inflated by roughly `B = 128x` because a batch-summed `loss.item()` was multiplied by `len(x)` a second time."
      ],
      answerIndex: 2,
      explanation: "Multiplying `loss.item()` by `len(x)` is only correct when `loss` is a batch *mean* (`reduction='mean'`). When `loss` is already summed over the batch (`reduction='sum'`), multiplying by `len(x)` again inflates the reported epoch metric by a factor of `B` (e.g., `~4,500` instead of `~35` per image), yet `loss.backward()` uses `loss` directly so weight updates are unchanged. Option A confuses logging with backpropagation, and Option B misstates what `reduction='sum'` returns.",
      sourceSection: "## 2. Variational AutoEncoders & ## 2. Training Helper Functions"
    },
    {
      id: "07-q34",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Latent Space Traversal Across Classes",
      difficulty: "hard",
      question: "When linearly interpolating halfway ($\\alpha = 0.5$) between the latent codes $z_A$ (a digit `3`) and $z_B$ (a digit `8`) in a trained 2D VAE, the decoded midpoint looks like a clean, realistic digit `5` that does not exist in the training set. What does this reveal about the VAE's latent geometry?",
      options: [
        "The model organised digits onto a continuous manifold by visual stroke geometry rather than isolated silos, so a straight path between two classes can traverse a neighbouring class.",
        "The decoder has suffered mode collapse onto class `5`, because any midpoint $0.5 z_A + 0.5 z_B$ in a well-trained VAE must decode strictly into a hybrid of classes `3` and `8`.",
        "The KL divergence weight $\\beta$ is too small, creating an unmapped void between clusters `3` and `8` where the decoder defaults to an unrelated training image."
      ],
      answerIndex: 0,
      explanation: "In a smooth, continuous latent space, classes are arranged according to visual similarity (e.g., curved strokes of `3`, `5`, and `8` lie near one another). Moving along a line segment from `3` to `8` can naturally pass through the region representing `5`, demonstrating meaningful manifold organisation and genuine novel generation. Option B falsely assumes midpoints cannot cross a third class, and Option C confuses coherent manifold traversal with unmapped voids.",
      sourceSection: "## 1. AutoEncoders & ## 2. Variational AutoEncoders"
    },
    {
      id: "07-q35",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Spatial Convolutional Latent Bottleneck",
      difficulty: "medium",
      question: "A convolutional VAE replaces its flattened linear latent heads with convolutional heads directly on the encoder's feature map `h` of shape `(16, 60, 4, 4)` (defaults `stride=1, dilation=1`):\n```python\nmu_layer = nn.Conv2d(60, 8, kernel_size=3, padding=1)\nlogvar_layer = nn.Conv2d(60, 8, kernel_size=3, padding=1)\nmu = mu_layer(h)\nlogvar = logvar_layer(h)\nz = mu + torch.randn_like(logvar) * torch.exp(0.5 * logvar)\n```\nWhat are the shape of `z` and the total number of latent variables per image?",
      options: [
        "`z`: `(16, 8, 2, 2)`, giving `32` latent variables per image",
        "`z`: `(16, 8, 4, 4)`, giving `128` latent variables per image",
        "`z`: `(16, 16, 4, 4)`, giving `256` latent variables per image"
      ],
      answerIndex: 1,
      explanation: "`Conv2d(60, 8, kernel_size=3, padding=1, stride=1)` preserves the `4 x 4` spatial size ($4 + 2(1) - 3 + 1 = 4$) and maps channels `60 -> 8`, so both `mu` and `logvar` have shape `(16, 8, 4, 4)`. Element-wise reparameterisation preserves `(16, 8, 4, 4)` for `z`, yielding $8 \\times 4 \\times 4 = 128$ spatial latent variables per image. Option A forgets `padding=1` (shrinking `4 -> 2`), and Option C wrongly assumes `z` concatenates `mu` and `logvar` along channels.",
      sourceSection: "## 3. Convolutional VAE"
    },
    {
      id: "07-q36",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "ConvTranspose2d VAE Decoder Shape Trace",
      difficulty: "hard",
      question: "An alternative convolutional VAE decoder replaces `Upsample + Conv2d` with transposed convolutions starting from `z` reshaped to `(8, 60, 4, 4)` (defaults `output_padding=0, dilation=1`):\n```python\ndecoder = nn.Sequential(\n    nn.ConvTranspose2d(60, 40, kernel_size=4, stride=2, padding=1),\n    nn.BatchNorm2d(40), nn.GELU(),\n    nn.ConvTranspose2d(40, 20, kernel_size=4, stride=2, padding=1),\n    nn.BatchNorm2d(20), nn.GELU(),\n    nn.ConvTranspose2d(20, 1, kernel_size=4, stride=2, padding=1),\n    nn.Sigmoid()\n)\n```\nWhat is the exact output shape of `decoder(z)` immediately before any border cropping?",
      options: [
        "`(8, 1, 28, 28)`",
        "`(8, 1, 34, 34)`",
        "`(8, 1, 32, 32)`"
      ],
      answerIndex: 2,
      explanation: "For `ConvTranspose2d`, $H_{\\text{out}} = (H_{\\text{in}} - 1) \\cdot s - 2p + k$. With `k=4, s=2, p=1`, $H_{\\text{out}} = 2H_{\\text{in}} - 2 - 2 + 4 = 2H_{\\text{in}}$, doubling spatial dimensions at each stage: `4 -> 8 -> 16 -> 32`. Channels map `60 -> 40 -> 20 -> 1`, giving `(8, 1, 32, 32)` before cropping `2:-2` to `28 x 28`. Option A assumes the output is already `28 x 28` without cropping, and Option B miscomputes `padding=1` as adding pixels instead of subtracting $2p$.",
      sourceSection: "## 3. Convolutional VAE"
    },
    {
      id: "07-q37",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "Deterministic Autoencoder Decoder Parameters",
      difficulty: "medium",
      question: "How many total trainable parameters are in the MLP Autoencoder `Decoder` below (PyTorch default `bias=True` for all `nn.Linear` layers)?\n```python\ndecoder = nn.Sequential(\n    nn.Linear(2, 64), nn.ReLU(),\n    nn.Linear(64, 128), nn.ReLU(),\n    nn.Linear(128, 784), nn.Sigmoid()\n)\n```",
      options: [
        "`109,648`",
        "`108,672`",
        "`108,866`"
      ],
      answerIndex: 0,
      explanation: "`ReLU` and `Sigmoid` have `0` trainable parameters:\n- `Linear(2, 64)`: $2 \\times 64 + 64 = 128 + 64 = 192$\n- `Linear(64, 128)`: $64 \\times 128 + 128 = 8,192 + 128 = 8,320$\n- `Linear(128, 784)`: $128 \\times 784 + 784 = 100,352 + 784 = 101,136$\nTotal $= 192 + 8,320 + 101,136 = 109,648$. Option B omits all `976` bias parameters (`108,672`), and Option C (`108,866`) is the mirrored encoder's count (`784 -> 128 -> 64 -> 2`, which has fewer bias terms because the final layer outputs `2` instead of `784`).",
      sourceSection: "## 1. AutoEncoders"
    },
    {
      id: "07-q38",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Missing Decoder Border Crop Bug",
      difficulty: "medium",
      question: "A convolutional VAE trained on `28 x 28` images pads inputs to `32 x 32` in the encoder (`padding=3`), downsamples `32 -> 4`, and upsamples `4 -> 32` in the decoder. Spot the bug in `decoder.forward` below:\n```python\ndef forward(self, z):\n    h = self.proj(z).view(-1, 60, 4, 4)\n    recon = self.upsample_blocks(h)  # shape: (B, 1, 32, 32)\n    return recon                     # <-- forgot border crop\n```\nWhat happens when `recon` and input `x` `(B, 1, 28, 28)` are passed to `F.mse_loss(recon, x, reduction='sum')`?",
      options: [
        "`F.mse_loss` automatically centre-crops `recon` to `(B, 1, 28, 28)`, so training runs normally but border pixels receive zero gradient.",
        "`F.mse_loss` raises a shape-mismatch `RuntimeError` (`32x32` vs `28x28`); fix via `recon[:, :, 2:-2, 2:-2]`.",
        "`F.mse_loss` broadcasts `x` across `recon` by zero-padding `x` to `32 x 32`, artificially inflating MSE by the black border region."
      ],
      answerIndex: 1,
      explanation: "PyTorch's `F.mse_loss` requires identical (or broadcast-compatible) tensor shapes; `32` and `28` cannot broadcast, so it immediately throws a `RuntimeError`. Slicing `recon[:, :, 2:-2, 2:-2]` removes `2` pixels per edge to restore `(B, 1, 28, 28)`. Options A and C falsely claim `F.mse_loss` auto-crops or zero-pads mismatched images.",
      sourceSection: "## 3. Convolutional VAE"
    },
    {
      id: "07-q39",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Skipping Reparameterisation Sampling in Forward",
      difficulty: "hard",
      question: "Spot the bug in the `VAE.forward` method below (trained with `loss = F.mse_loss(recon, x, reduction='sum') + kld(mu, logvar)`):\n```python\ndef forward(self, x):\n    mu, logvar = self.encoder(x)\n    z = mu  # <-- bypassed self.sample(mu, logvar)\n    recon = self.decoder(z)\n    return recon, mu, logvar\n```\nWhat happens to `logvar` and the learned latent representation during training?",
      options: [
        "PyTorch raises a `RuntimeError` during `loss.backward()` because `logvar` was never passed through `self.decoder` and has no connection to the reconstruction graph.",
        "`logvar` collapses to $-\\infty$ ($\\sigma \\to 0$) because the KL term minimises variance whenever stochastic noise $\\epsilon$ is removed from `z`.",
        "`logvar` gets zero reconstruction gradient and is driven solely by KL to `0` ($\\sigma = 1$), while `mu` trains deterministically without noise injection, weakening local smoothness."
      ],
      answerIndex: 2,
      explanation: "Because `logvar` still participates in `kld(mu, logvar)`, `loss.backward()` runs without error, driving `logvar -> 0` ($\\sigma \\to 1$, the exact minimum of $D_{KL}$ for variance). Meanwhile, `self.decoder` only ever sees deterministic `mu` points rather than noisy neighbourhoods $\\mu + \\epsilon\\sigma$, weakening local smoothness around encoded samples. Option A is false (`logvar` is connected via `kld`), and Option B is false (KL penalises $\\sigma \\to 0$ with $+\\infty$, not `0`).",
      sourceSection: "## 2. Variational AutoEncoders"
    },
    {
      id: "07-q40",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Gaussian KL Divergence Behaviour",
      difficulty: "hard",
      question: "For a single 1D VAE latent coordinate with $q(z \\mid x) = \\mathcal{N}(\\mu, \\sigma^2)$ and unit prior $p(z) = \\mathcal{N}(0, 1)$, the KL term is $D_{KL} = -\\frac{1}{2}(1 + \\log\\sigma^2 - \\mu^2 - \\sigma^2)$. What is $D_{KL}$ when $(\\mu = 2, \\sigma = 1)$, and what happens to $D_{KL}$ if the encoder tries to collapse $\\sigma \\to 0^+$ at $\\mu = 0$?",
      options: [
        "$D_{KL} = 2.0$ at $(\\mu = 2, \\sigma = 1)$, and $D_{KL} \\to +\\infty$ as $\\sigma \\to 0^+$ because $-\\frac{1}{2}\\log(\\sigma^2)$ diverges positively, preventing deterministic collapse.",
        "$D_{KL} = 1.5$ at $(\\mu = 2, \\sigma = 1)$, and $D_{KL} \\to 0$ as $\\sigma \\to 0^+$ because zero variance concentrates all mass at the prior mean $\\mu = 0$.",
        "$D_{KL} = 2.0$ at $(\\mu = 2, \\sigma = 1)$, and $D_{KL} \\to -\\frac{1}{2}$ as $\\sigma \\to 0^+$ because $\\sigma^2$ vanishes faster than $\\log(\\sigma^2)$."
      ],
      answerIndex: 0,
      explanation: "Substituting $(\\mu = 2, \\sigma = 1)$ gives $-\\frac{1}{2}(1 + \\log 1 - 4 - 1) = -\\frac{1}{2}(-4) = 2.0$. When $\\mu = 0$ and $\\sigma \\to 0^+$, $\\log(\\sigma^2) \\to -\\infty$, so $-\\frac{1}{2}\\log(\\sigma^2) \\to +\\infty$: the KL penalty explodes if the encoder attempts to collapse to a zero-variance Dirac delta (deterministic autoencoder). Option B miscomputes both the arithmetic and the limit (KL is never minimised by $\\sigma = 0$ against $\\mathcal{N}(0,1)$); Option C ignores the logarithmic divergence and violates non-negativity ($D_{KL} \\ge 0$).",
      sourceSection: "## 2. Variational AutoEncoders"
    }
  ]
});

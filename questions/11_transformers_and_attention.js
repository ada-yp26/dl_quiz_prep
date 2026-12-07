window.QUIZ_BANK = window.QUIZ_BANK || [];
window.QUIZ_BANK.push({
  moduleId: "11",
  moduleTitle: "11 - Transformers, Self-Attention & Multi-Modal",
  sourceFiles: [
    "notes_md/Day11-Transformers(1)_morning_solutions.md",
    "notes_md/Day11-Transformers(1)_afternoon_solutions.md",
    "notes_md/Day12-Transformers(2)_morning_solutions.md"
  ],
  questions: [
    {
      id: "11-q01",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Scaled Dot-Product Variance & Softmax Saturation",
      difficulty: "hard",
      question: "In Scaled Dot-Product Attention $\\text{softmax}\\!\\left(\\frac{Q K^T}{\\sqrt{d_k}}\\right) V$, assuming entries of $q, k \\in \\mathbb{R}^{d_k}$ are independent with mean $0$ and variance $1$, why is dividing by $\\sqrt{d_k}$ critical for gradient flow?",
      options: [
        "Because $\\text{Var}(q \\cdot k) = d_k$; without dividing by $\\sqrt{d_k}$, large logits push softmax into saturated regions where its Jacobian approaches zero.",
        "Because $\\text{Var}(q \\cdot k) = d_k^2$; dividing by $\\sqrt{d_k}$ bounds every dot product strictly inside $[-1, 1]$ to match cosine similarity before softmax.",
        "Because unscaled dot products violate the triangle inequality on long sequences, causing `F.softmax` to produce negative attention weights along the key axis."
      ],
      answerIndex: 0,
      explanation: "If $q_i, k_i$ are i.i.d. with mean $0$ and variance $1$, then $\\text{Var}(\\sum_{i=1}^{d_k} q_i k_i) = d_k$ (standard deviation $\\sqrt{d_k}$). For large $d_k$, extreme dot-product magnitudes drive softmax toward one-hot outputs whose derivative $\\text{diag}(p) - p p^T$ vanishes. Dividing by $\\sqrt{d_k}$ restores unit variance and healthy gradients. Option B misstates the variance ($d_k$, not $d_k^2$) and confuses scaling with cosine normalisation ($\\Vert q \\Vert \\Vert k \\Vert$), and Option C is false (softmax outputs are always positive).",
      sourceSection: "## 1. What is a transformer?"
    },
    {
      id: "11-q02",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Multi-Head Subspace Projection vs Single Large Head",
      difficulty: "medium",
      question: "Compared to running a single full-dimensional attention head of size $d_{\\text{model}}$, why does Multi-Head Attention split $d_{\\text{model}}$ into $H$ heads of dimension $d_k = d_{\\text{model}} / H$ followed by $W^O$?",
      options: [
        "Splitting into $H$ heads reduces the total number of parameters in $W_Q, W_K, W_V, W^O$ by a factor of $H$, preventing overfitting on short sequences.",
        "Each head learns a separate attention pattern over a $d_k$-dim subspace, avoiding averaging distinct relations together.",
        "A single head can only attend to one token per query position due to softmax, whereas $H$ heads allow each query to attend to up to $H$ tokens simultaneously."
      ],
      answerIndex: 1,
      explanation: "With one head, all $d_{\\text{model}}$ features share a single set of attention weights, blurring syntactic, positional, and semantic dependencies together. Multi-Head Attention lets each head attend to different subspaces in parallel and then recombines them via $W^O$. Option A is false (since $H \\cdot d_k = d_{\\text{model}}$, total projection weights stay $4 d_{\\text{model}}^2$ plus biases), and Option C is false (a single head computes a soft weighted sum over all $L$ tokens).",
      sourceSection: "## 1. What is a transformer?"
    },
    {
      id: "11-q03",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Causal Masking & Encoder-Decoder Cross-Attention",
      difficulty: "medium",
      question: "Inside a standard Encoder-Decoder Transformer block, how do the decoder's Masked Self-Attention and Cross-Attention sub-layers differ in masking and $(Q, K, V)$ sources?",
      options: [
        "Masked Self-Attention takes $(Q, K, V)$ from the encoder with future tokens set to $0$ after softmax, while Cross-Attention applies causal masking to decoder queries.",
        "Masked Self-Attention sets future logits to $0$ before softmax on decoder tokens, while Cross-Attention projects $Q$ from the encoder and $(K, V)$ from the decoder.",
        "Masked Self-Attention adds $-\\infty$ above the diagonal before softmax on right-shifted decoder tokens, while Cross-Attention pairs decoder queries $Q$ with encoder $(K, V)$."
      ],
      answerIndex: 2,
      explanation: "Adding $-\\infty$ to upper-triangular logits *before* softmax forces $e^{-\\infty} = 0$, preventing decoder position $t$ from attending to future positions $> t$ (setting logits to $0$ before softmax would still yield positive weight $e^0 = 1$). Cross-Attention uses decoder states as queries $Q$ to retrieve relevant source context from encoder keys $K$ and values $V$. Options A and B get both the masking value/placement and $(Q, K, V)$ sources wrong.",
      sourceSection: "## 1. What is a transformer?"
    },
    {
      id: "11-q04",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Positional Encodings, Permutation Equivariance & Residuals",
      difficulty: "medium",
      question: "Why does a Transformer inject positional encodings at the bottom of the stack via `register_buffer('pe', pe)`, and how is token order maintained in deeper layers?",
      options: [
        "Self-attention is permutation-equivariant; adding fixed `pe` (0 trainable params) injects order, and residuals preserve it across layers.",
        "Self-attention is strictly causal even in encoders; `register_buffer('pe', pe)` adds trainable position weights that are re-normalised by `BatchNorm` at every layer.",
        "Positional encodings are required to convert variable-length token sequences into fixed-length vectors; without them, `Q @ K^T` cannot be computed for $L > 1$."
      ],
      answerIndex: 0,
      explanation: "Without positional encodings, permuting the input tokens simply permutes the self-attention outputs identically (permutation equivariance). Registering sinusoidal `pe` as a buffer moves it with `.to(device)` and saves it in `state_dict` with `0` trainable parameters, and residual connections around each sub-layer carry positional information cleanly into deeper blocks. Options B and C misstate both self-attention equivariance and `register_buffer`.",
      sourceSection: "## 1. What is a transformer?"
    },
    {
      id: "11-q05",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Pre-LN vs Post-LN & LayerNorm Batch-Independence",
      difficulty: "hard",
      question: "Why do Transformers use `LayerNorm` rather than `BatchNorm`, and why do modern Transformer blocks often favour Pre-LN (`x + Sublayer(LN(x))`) over Post-LN (`LN(x + Sublayer(x))`)?",
      options: [
        "`LayerNorm` normalises across the batch axis to remove padding noise, and Post-LN cannot propagate gradients at all because `LayerNorm` is non-differentiable on residual sums.",
        "`LayerNorm` normalises per token across `d_model` (invariant to batch size and variable padding), and Pre-LN keeps an unobstructed identity residual path that stabilises early gradients.",
        "`LayerNorm` requires zero learnable parameters compared to `BatchNorm`, and Pre-LN eliminates the need for `Dropout` or learning-rate scheduling during Transformer training."
      ],
      answerIndex: 1,
      explanation: "`LayerNorm` computes statistics independently for each token across its `d_model` features, so behaviour is identical across arbitrary batch sizes, variable padded lengths, and single-token autoregressive decoding. Placing `LayerNorm` *inside* the residual branch (Pre-LN) leaves a clean identity skip connection `x + ...` from output back to input, yielding well-conditioned gradients without fragile warmups. Option A reverses `LayerNorm`'s axis, and Option C is false (`LayerNorm` has $2 d_{\\text{model}}$ affine params).",
      sourceSection: "## 3. Build and train a compact transformer"
    },
    {
      id: "11-q06",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Sequence Attention Pooling vs [CLS] Token",
      difficulty: "medium",
      question: "In a Transformer text classifier whose encoder outputs token representations `x` of shape `(B, L, 96)`, Sequence Pooling uses a single projection `attention_pool = nn.Linear(96, 1)` followed by `F.softmax(..., dim=1)` instead of a prepended `[CLS]` token. How does this mechanism aggregate variable-length token sequences into a fixed-size document vector?",
      options: [
        "It slices only the first token `x[:, 0, :]` and projects it to a scalar gate that multiplies the final `CrossEntropyLoss` term for each class.",
        "It computes a full `(B, L, L)` pairwise self-attention matrix and takes its diagonal entries as the fixed-size document vector passed to the MLP head.",
        "It scores each token with `Linear(96, 1)`, normalises scores over the sequence axis via `softmax(dim=1)`, and takes the weighted sum across tokens to yield `(B, 96)`."
      ],
      answerIndex: 2,
      explanation: "Sequence Pooling avoids prepending a dedicated `[CLS]` token by computing learned scalar weights `w = softmax(Linear(96, 1)(x), dim=1)` of shape `(B, L, 1)` and aggregating `(x * w).sum(dim=1)` into a single `(B, 96)` document vector. Option A describes `[CLS]` slicing, and Option B confuses pooling with pairwise self-attention.",
      sourceSection: "## 3. Build and train a compact transformer"
    },
    {
      id: "11-q07",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Vision Transformers (ViT) & Multi-Modal Tokenisation",
      difficulty: "medium",
      question: "Why do Vision Transformers (ViT) and multi-modal models like VATT partition images/video into fixed-size patches before feeding them into a Transformer Encoder, rather than treating individual pixels as tokens?",
      options: [
        "Self-attention is $O(L^2)$ in sequence length $L$, making pixel sequences intractable; patch embeddings shorten $L$ while capturing local context.",
        "Standard Transformer Encoders strictly require input sequences to have length $L \\le 64$, and pixel intensities cannot be represented as floating-point tensors.",
        "Patch splitting replaces multi-head self-attention with 2D max-pooling layers so the model uses a Transformer Decoder without any positional embeddings."
      ],
      answerIndex: 0,
      explanation: "For even a $224 \\times 224$ image, pixel-level self-attention would have $L = 50{,}176$ and an $L \\times L$ attention matrix of over $2.5 \\times 10^9$ entries per head. Splitting into $16 \\times 16$ patches reduces $L$ to $196$, linearly projects each patch to $d_{\\text{model}}$, adds positional embeddings, and feeds an encoder-only stack—the same patch/token paradigm VATT unifies across video, audio, and text. Options B and C are false.",
      sourceSection: "## 6. Extensions:"
    },
    {
      id: "11-q08",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "SAMformer Cross-Channel Attention & RevIN Mechanics",
      difficulty: "hard",
      question: "Consider a channel-wise forecasting Transformer (**SAMformer**) paired with Reversible Instance Normalisation (**RevIN**) on a multivariate time-series batch `x` of shape `(B, D=7, L=96)` (`7` sensor channels, `96` past steps, predicting `pred_len=96` future steps per channel):\n- `RevIN(num_features=7, affine=True)` (with `14` trainable affine scale/shift parameters) normalises each channel over time (`mode='norm'`) using detached per-window mean/std, then inverts the transform at the output (`mode='denorm'`).\n- Attention treats the `D=7` channels as tokens and the `96` time steps as features, using `Wq, Wk: Linear(96, 16)` and `Wv, Wo: Linear(96, 96)`.\n\nWhy do `Wq, Wk` project `96 -> 16` while `Wv` maps `96 -> 96`, and why does RevIN detach instance mean/std during `mode='norm'`?",
      options: [
        "`Wq, Wk` compress `96 -> 16` to restrict attention to the last 16 time steps while `Wv` pads back to `96`, and RevIN detaches statistics so the `14` affine parameters remain frozen during training.",
        "`Wq, Wk` form a low-rank bottleneck for the `(7, 7)` cross-channel similarity map while `Wv` preserves the full `96`-step horizon, and RevIN detaches mean/std so instance stats act as fixed conditioning constants.",
        "`Wq, Wk` project `96 -> 16` to match `num_heads=16` temporal tokens while `Wv` maps `96 -> 96` for residual broadcasting, and RevIN detaches mean/std because `torch.std` is non-differentiable in PyTorch."
      ],
      answerIndex: 1,
      explanation: "SAMformer treats the `7` variate channels as tokens and `96` time steps as features, producing a compact `(7, 7)` cross-channel attention map that avoids $O(96^2)$ temporal overfitting. `Wq, Wk` compress `96 -> 16` as a low-rank similarity bottleneck, while `Wv` keeps `96 -> 96` so the attended output retains the full `pred_len=96` horizon per channel. During `mode='norm'`, RevIN detaches per-instance mean and std so they serve as fixed conditioning constants (inverted later in `mode='denorm'`) rather than noisy gradient paths. Option A is wrong because `Wq, Wk` learn linear projections over all `96` steps (not slicing the last 16) and RevIN's `14` affine parameters remain trainable. Option C is wrong because SAMformer attends over `7` channels (not 16 temporal tokens) and `torch.std` is differentiable.",
      sourceSection: "## 3. Build and train a forecasting transformer"
    },
    {
      id: "11-q09",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Frozen GloVe Special Token Initialisation",
      difficulty: "medium",
      question: "A text classification pipeline embeds padded token sequences with a frozen pre-trained GloVe table `nn.Embedding.from_pretrained(glove_weights, freeze=True)` (`300`-dim vectors) and feeds the resulting `(B, 1, L, 300)` tensor into a `Conv2d` stem followed by a Transformer encoder. What happens if `<unk>` is initialised to a large random vector and `<pad>` is initialised to the vocabulary mean, instead of initialising `<unk>` to the vocabulary mean and `<pad>` to the zero vector?",
      options: [
        "Because `Conv2d` ignores zero vectors but crashes on negative mean values, training immediately raises a `NaN` loss on the very first mini-batch.",
        "Because `nn.Embedding.from_pretrained` unfreezes special tokens automatically, both `<unk>` and `<pad>` will rapidly converge to their optimal embeddings within one epoch.",
        "Because `freeze=True` locks the embedding table, `<unk>` stays off-distribution while `<pad>` injects phantom non-zero semantics into padded positions."
      ],
      answerIndex: 2,
      explanation: "With `freeze=True`, the entire pre-trained GloVe table is frozen and receives zero gradient updates. Initialising `<unk>` to the GloVe mean keeps unseen words in-distribution at a neutral semantic centre, while initialising `<pad>` to the zero vector ensures padded positions contribute neutral zero features. Option A is false (`Conv2d` handles negative values normally), and Option B is false (`freeze=True` freezes every row including special tokens).",
      sourceSection: "## 1. Explore a pre-trained word embedding"
    },
    {
      id: "11-q10",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Label Smoothing CE Regularisation Mechanism",
      difficulty: "medium",
      question: "A multi-class text classifier replaces hard-target cross-entropy with Label Smoothing Cross-Entropy: `(1 - s) * nll_loss + s * (-log_prob.mean(dim=-1))` (with smoothing factor $s \\in (0, 1)$). What optimisation pathology of hard one-hot cross-entropy does this directly counteract?",
      options: [
        "Hard cross-entropy has zero gradient whenever the predicted class is wrong, so adding the uniform term `s` restores non-zero gradients for misclassified samples.",
        "Hard targets push the true logit to $+\\infty$ (overconfidence); mixing a uniform term `s` bounds logit margins and improves generalisation.",
        "Hard cross-entropy ignores `log_softmax` numerical stability, whereas label smoothing converts cross-entropy into an L2 MSE loss bounded between $0$ and $1$."
      ],
      answerIndex: 1,
      explanation: "Under hard one-hot targets, cross-entropy can only approach $0$ as the correct logit grows without bound relative to incorrect logits, encouraging extreme overconfidence and overfitting. Mixing a small uniform target distribution $s$ penalises overly sharp logits, keeping logit gaps finite and improving calibration/generalisation. Option A is false (hard CE has its *largest* gradients on wrong predictions), and Option C is false.",
      sourceSection: "## 3. Build and train a compact transformer"
    },
    {
      id: "11-q11",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Temporal Data Leakage in ETTh1 Forecasting",
      difficulty: "medium",
      question: "On a 20-month hourly multivariate time-series dataset (`7` sensor channels, sliding windows of `seq_len=96` and `pred_len=96`), a student randomly shuffles and splits the sliding windows into train/val/test (instead of using a chronological 12/4/4-month split) and fits `StandardScaler` on the full DataFrame before splitting. Their offline test MSE looks remarkably low, yet live deployment MSE is much worse. Why?",
      options: [
        "Random window splitting forces the forecasting model to attend across the batch dimension instead of the `7` channels, causing test loss to under-report by a factor of `7`.",
        "Fitting `StandardScaler` on the full dataset disables output denormalisation, evaluating test MSE in normalised units while deployment evaluates in raw units.",
        "Overlapping windows leak adjacent future timesteps from train into test, and full-dataset scaling leaks future mean/variance—artificially inflating offline test accuracy."
      ],
      answerIndex: 2,
      explanation: "With sliding windows of length `96`, random shuffling places near-identical overlapping windows (shifted by 1 hour) into both train and test, allowing memorisation rather than genuine forecasting. Fitting `StandardScaler` on the entire timeline also leaks future regime mean/variance into training. Both cause severe temporal data leakage and overly optimistic offline MSE. Options A and B describe non-existent side effects.",
      sourceSection: "## 1. Time-series dataset"
    },
    {
      id: "11-q12",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Diagnosing Detached Statistics in RevIN",
      difficulty: "hard",
      question: "In Reversible Instance Normalisation (`RevIN`, with learnable `affine_weight` and `affine_bias` of size `7` each, `14` parameters total), each input time-series window `x` of shape `(B, L, 7)` is normalised via `(x - mean) / stdev` (followed by affine scaling/shifting) where `mean` and `stdev` are computed per window with `.detach()`, and the transform is later inverted at the output. Why is detaching these per-instance statistics preferable to backpropagating through them?",
      options: [
        "Detaching `mean` and `stdev` keeps each window's shift/scale fixed during `norm` and `denorm`, avoiding noisy gradients through window statistics.",
        "Because PyTorch's `torch.mean` and `torch.std` are non-differentiable operations that raise a `RuntimeError` during `.backward()` unless `.detach()` is called explicitly.",
        "Because without `.detach()`, `RevIN` automatically zeroes out the gradients of `affine_weight` and `affine_bias`, preventing those `14` parameters from ever updating."
      ],
      answerIndex: 0,
      explanation: "Treating each window's empirical `mean` and `stdev` as fixed (detached) instance constants ensures `mode='norm'` and `mode='denorm'` act as a clean, exact invertible shift-scale transform without injecting unstable gradients through batch/window variance estimates, while `affine_weight` and `affine_bias` remain fully differentiable. Option B is false (`mean`/`std` are differentiable), and Option C is false (`affine_weight`/`affine_bias` still receive gradients either way).",
      sourceSection: "## 3. Build and train a forecasting transformer"
    },
    {
      id: "11-q13",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Missing Causal Mask in Transformer Decoder Diagnosis",
      difficulty: "hard",
      question: "A student trains an encoder-decoder Transformer for translation but accidentally passes `tgt_mask=None` to the decoder. Training cross-entropy plunges from `8.4` to `0.02` in one epoch, yet autoregressive test translations collapse into gibberish. What caused this failure?",
      options: [
        "Without `tgt_mask`, cross-attention attends to encoder `<PAD>` tokens during training, overfitting padding positions and causing vanishing gradients on real target tokens at test time.",
        "Without `tgt_mask`, decoder self-attention zeros out all off-diagonal entries, forcing the decoder to memorise positional encodings without conditioning on any previous target tokens.",
        "Without `tgt_mask`, position $t$ attends directly to future position $t+1$ (its own label) and learns a trivial copy shortcut, failing at inference when future tokens are absent."
      ],
      answerIndex: 2,
      explanation: "Under teacher forcing, the decoder receives `[<SOS>, y_1, ..., y_{T-1}]` and predicts `[y_1, ..., y_T]`. Without an upper-triangular `-inf` causal `tgt_mask`, position $t$ can attend directly to position $t+1$—which already holds its exact target label `y_{t+1}`—driving training loss near `0` via a trivial copy shortcut while ignoring the encoder. At autoregressive inference time, future tokens do not exist yet, so the decoder collapses. Option A confuses causal `tgt_mask` with `memory_key_padding_mask`. Option B is inverted: removing the mask allows full bidirectional attention rather than zeroing out off-diagonal entries.",
      sourceSection: "## 1. What is a transformer?"
    },
    {
      id: "11-q14",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Compact Transformer TextEncoder Conv2d Shape",
      difficulty: "medium",
      question: "In a convolutional text encoder stem, an embedded batch `x` of shape `(64, 1, 88, 300)` (`B=64`, `1` channel, `L=88` tokens, `300`-dim embeddings) passes through (with default `dilation=1`):\n```python\nconv = nn.Conv2d(1, 96, kernel_size=(2, 300), stride=(2, 1), padding=0, bias=False)\ny = conv(x).squeeze(-1).transpose(1, 2)\n```\nWhat is the exact shape of `y`?",
      options: [
        "`(64, 88, 96)`",
        "`(64, 44, 96)`",
        "`(64, 96, 44)`"
      ],
      answerIndex: 1,
      explanation: "Height (`L=88`, `k=2, s=2, p=0`): $H_{\\text{out}} = \\lfloor (88 - 2)/2 \\rfloor + 1 = 44$. Width (`300`, `k=300, s=1, p=0`): $W_{\\text{out}} = \\lfloor (300 - 300)/1 \\rfloor + 1 = 1$. Thus `conv(x)` has shape `(64, 96, 44, 1)`. Calling `.squeeze(-1)` gives `(64, 96, 44)`, and `.transpose(1, 2)` swaps channels and sequence length to `(64, 44, 96)`. Option A misses the stride-2 halving; Option C forgets `.transpose(1, 2)`.",
      sourceSection: "## 3. Build and train a compact transformer"
    },
    {
      id: "11-q15",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Multi-Head Attention Weights & Context Shapes",
      difficulty: "medium",
      question: "In a Multi-Head Attention layer (`embed_dim=96, num_heads=8`), input `x` of shape `(64, 44, 96)` is projected and reshaped into `Q, K, V` each of shape `(64, 8, 44, 12)` (`head_dim = 12`). What are the shapes of `attn` and `ctx` in:\n```python\nattn = F.softmax((Q @ K.transpose(-2, -1)) / math.sqrt(12), dim=-1)\nctx  = attn @ V\n```",
      options: [
        "`attn`: `(64, 8, 12, 12)`, `ctx`: `(64, 8, 44, 12)`",
        "`attn`: `(64, 44, 44, 8)`, `ctx`: `(64, 44, 96)`",
        "`attn`: `(64, 8, 44, 44)`, `ctx`: `(64, 8, 44, 12)`"
      ],
      answerIndex: 2,
      explanation: "`Q` `(64, 8, 44, 12)` multiplied by `K.transpose(-2, -1)` `(64, 8, 12, 44)` contracts `12` and produces `attn` of shape `(64, 8, 44, 44)`. Multiplying `attn` `(64, 8, 44, 44)` by `V` `(64, 8, 44, 12)` contracts `44` and yields `ctx` of shape `(64, 8, 44, 12)`. Option A computes `Q^T @ K`; Option B puts `num_heads` on the wrong axis and assumes heads were already concatenated.",
      sourceSection: "## 3. Build and train a compact transformer"
    },
    {
      id: "11-q16",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "SAMformer Cross-Channel Attention & Forecast Output Shapes",
      difficulty: "hard",
      question: "In a channel-wise forecasting Transformer, input `x` has shape `(32, 7, 96)` (`B=32`, `D=7` channels treated as tokens, `seq_len=96` as features). Linear projections `Wq, Wk` map `96 -> 16`, while `Wv, Wo` map `96 -> 96`. Splitting across `num_heads=4` yields `Q, K` of shape `(32, 4, 7, 4)` and `V` of shape `(32, 4, 7, 24)`. Attention computes `attn = softmax(Q @ K^T / sqrt(4))`, `ctx = attn @ V`, merges the `4` heads back to `(32, 7, 96)`, and applies `Wo` to produce `y`. What are the shapes of `attn` and the flattened forecast `out = y.reshape(32, -1)`?",
      options: [
        "`attn`: `(32, 4, 7, 7)`, `out`: `(32, 672)`",
        "`attn`: `(32, 4, 96, 96)`, `out`: `(32, 672)`",
        "`attn`: `(32, 4, 7, 7)`, `out`: `(32, 112)`"
      ],
      answerIndex: 0,
      explanation: "`Q` `(32, 4, 7, 4)` times `K^T` `(32, 4, 4, 7)` gives cross-channel attention map `attn` of shape `(32, 4, 7, 7)`. Multiplying by `V` `(32, 4, 7, 24)` gives `(32, 4, 7, 24)`, which merges across the `4` heads (`4 * 24 = 96`) to `(32, 7, 96)`, matching `Wo: Linear(96, 96)`. Flattening `7 * 96 = 672` gives `(32, 672)`. Option B wrongly attends across time (`96 x 96`); Option C mistakenly uses `16` instead of `96` (`7 * 16 = 112`) for `V`'s output dimension.",
      sourceSection: "## 3. Build and train a forecasting transformer"
    },
    {
      id: "11-q17",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Sequence Pooling & Classification Head Shape Trace",
      difficulty: "medium",
      question: "Given a Transformer encoder output `x` of shape `(64, 44, 96)` (`B=64, L=44, D=96`) passed into a sequence-pooling classification head:\n```python\nattention_pool = nn.Linear(96, 1)\nmlp = nn.Linear(96, 4)\n\nweights = F.softmax(attention_pool(x), dim=1)\npooled  = (x * weights).sum(dim=1)\nlogits  = mlp(pooled)\n```\nWhat are the shapes of `weights`, `pooled`, and `logits`?",
      options: [
        "`weights`: `(64, 1, 96)`, `pooled`: `(64, 96)`, `logits`: `(64, 4)`",
        "`weights`: `(64, 44, 1)`, `pooled`: `(64, 96)`, `logits`: `(64, 4)`",
        "`weights`: `(64, 44, 1)`, `pooled`: `(64, 44, 96)`, `logits`: `(64, 44, 4)`"
      ],
      answerIndex: 1,
      explanation: "`attention_pool(x)` projects the last axis `96 -> 1`, giving `(64, 44, 1)`; `softmax(dim=1)` normalises across the `44` tokens while keeping shape `(64, 44, 1)`. Broadcasting `x * weights` gives `(64, 44, 96)` and `.sum(dim=1)` collapses the token axis to `(64, 96)`. Finally `mlp(pooled)` maps `96 -> 4`, giving `(64, 4)`. Option A puts `1` in the sequence axis; Option C forgets that `.sum(dim=1)` removes `dim=1`.",
      sourceSection: "## 3. Build and train a compact transformer"
    },
    {
      id: "11-q18",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Encoder-Decoder Cross-Attention Asymmetric Shape Trace",
      difficulty: "hard",
      question: "In an Encoder-Decoder Transformer (`B=16`, `d_model=512`, `num_heads=8`, `d_k=64`), encoder `memory` has shape `(16, 50, 512)` and decoder states `dec` have shape `(16, 20, 512)`. During Cross-Attention (`Q` from `dec`; `K, V` from `memory`), what are the exact shapes of `Q`, `scores = Q @ K.transpose(-2, -1)`, `ctx = attn @ V`, and the final projected output `out`?",
      options: [
        "`Q`: `(16, 8, 20, 64)`, `scores`: `(16, 8, 20, 50)`, `ctx`: `(16, 8, 20, 64)`, `out`: `(16, 20, 512)`",
        "`Q`: `(16, 8, 50, 64)`, `scores`: `(16, 8, 50, 20)`, `ctx`: `(16, 8, 50, 64)`, `out`: `(16, 50, 512)`",
        "`Q`: `(16, 8, 20, 64)`, `scores`: `(16, 8, 20, 50)`, `ctx`: `(16, 8, 50, 64)`, `out`: `(16, 50, 512)`"
      ],
      answerIndex: 0,
      explanation: "Because `Q` comes from `dec` (`L_tgt=20`) and `K, V` come from `memory` (`L_src=50`), splitting into `8` heads gives `Q: (16, 8, 20, 64)` and `K, V: (16, 8, 50, 64)`. Then `scores = Q @ K^T` is `(16, 8, 20, 64) @ (16, 8, 64, 50) -> (16, 8, 20, 50)`, `ctx = attn @ V` is `(16, 8, 20, 50) @ (16, 8, 50, 64) -> (16, 8, 20, 64)`, and merging heads + `W_O` yields `(16, 20, 512)`. Option B swaps `Q` and `K/V` (producing source length `50` instead of target length `20`). Option C miscomputes `(20, 50) @ (50, 64)` as `(50, 64)` instead of `(20, 64)`.",
      sourceSection: "## 1. What is a transformer?"
    },
    {
      id: "11-q19",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "TextEncoder Conv2d + PositionalEncoding Buffer + LayerNorm Params",
      difficulty: "medium",
      question: "How many **trainable** parameters are in this Transformer text input stem combined (`dilation=1` default, `LayerNorm` has `elementwise_affine=True`)?\n```python\nconv = nn.Conv2d(1, 96, kernel_size=(2, 300), stride=(2, 1), bias=False)\n# PositionalEncoding registers a fixed buffer: self.register_buffer('pe', torch.zeros(1, 100, 96))\nnorm = nn.LayerNorm(96, elementwise_affine=True)\n```",
      options: [
        "`57,888`",
        "`67,392`",
        "`57,792`"
      ],
      answerIndex: 2,
      explanation: "Per-component trainable counts:\n- `Conv2d(1, 96, (2, 300), bias=False)`: $96 \\times 1 \\times 2 \\times 300 = 57{,}600$ (stride does not change params, and `bias=False`).\n- `register_buffer('pe', ...)`: `0` trainable parameters (buffers are non-trainable).\n- `LayerNorm(96, elementwise_affine=True)`: $2 \\times 96 = 192$ (weight + bias).\nTotal $= 57{,}600 + 0 + 192 = 57{,}792$. Option A wrongly adds `96` conv bias params (`57,888`); Option B mistakenly counts the `100 * 96 = 9,600` buffer entries as trainable (`67,392`).",
      sourceSection: "## 3. Build and train a compact transformer"
    },
    {
      id: "11-q20",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "MultiheadedAttention + Sequence Pooling Classifier Head Params",
      difficulty: "hard",
      question: "Calculate the total trainable parameters across a Multi-Head Attention module (`D=96, H=8`, containing four `nn.Linear(96, 96, bias=True)` projections: `Wq, Wk, Wv, Wo`) plus the sequence-pooling classification head below:\n```python\nnorm = nn.LayerNorm(96, elementwise_affine=True)\nattention_pool = nn.Linear(96, 1, bias=True)\nmlp = nn.Linear(96, 4, bias=True)\n```",
      options: [
        "`37,925`",
        "`28,613`",
        "`37,541`"
      ],
      answerIndex: 0,
      explanation: "Layer-by-layer breakdown:\n- `MHA` (`Wq, Wk, Wv, Wo`, each `96 -> 96` with `bias=True`): $4 \\times (96 \\times 96 + 96) = 4 \\times 9{,}312 = 37{,}248$.\n- `LayerNorm(96)`: $2 \\times 96 = 192$.\n- `attention_pool: Linear(96, 1, bias=True)`: $96 \\times 1 + 1 = 97$.\n- `mlp: Linear(96, 4, bias=True)`: $96 \\times 4 + 4 = 388$.\nTotal $= 37{,}248 + 192 + 97 + 388 = 37{,}925$. Option B forgets `Wo` in MHA (`27,936 + 677 = 28,613`); Option C omits all linear biases inside MHA (`36,864 + 677 = 37,541`).",
      sourceSection: "## 3. Build and train a compact transformer"
    },
    {
      id: "11-q21",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "SAMformer + RevIN Exact Parameter Count",
      difficulty: "hard",
      question: "Compute the exact total trainable parameters of a channel-wise forecasting Transformer (`D=7` channels, `seq_len=96`) built solely from the following modules:\n- `RevIN(num_features=7, affine=True)` (`affine_weight` and `affine_bias` of size `7` each)\n- `Wq = nn.Linear(96, 16, bias=True)`, `Wk = nn.Linear(96, 16, bias=True)`\n- `Wv = nn.Linear(96, 96, bias=True)`, `Wo = nn.Linear(96, 96, bias=True)`",
      options: [
        "`21,728`",
        "`21,742`",
        "`21,504`"
      ],
      answerIndex: 1,
      explanation: "Per-layer breakdown:\n- `RevIN(7, affine=True)`: $2 \\times 7 = 14$.\n- `Wq` and `Wk` (`96 -> 16`, `bias=True`): $2 \\times (96 \\times 16 + 16) = 2 \\times 1{,}552 = 3{,}104$.\n- `Wv` and `Wo` (`96 -> 96`, `bias=True`): $2 \\times (96 \\times 96 + 96) = 2 \\times 9{,}312 = 18{,}624$.\nTotal $= 14 + 3{,}104 + 18{,}624 = 21{,}742$. Option A omits the `14` `RevIN` affine parameters (`21,728`); Option C omits both `RevIN` and all linear biases (`2 * 1,536 + 2 * 9,216 = 21,504`).",
      sourceSection: "## 3. Build and train a forecasting transformer"
    },
    {
      id: "11-q22",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "Full TransformerEncoderLayer Parameter Breakdown",
      difficulty: "hard",
      question: "How many trainable parameters are in one Transformer encoder layer with `D=96`, `H=8` (four `96 -> 96` attention projections `Wq, Wk, Wv, Wo`), `mlp_ratio=2` (`FFN: 96 -> 192 -> 96`, all `Linear` layers with `bias=True`), two `LayerNorm(96, elementwise_affine=True)` layers, `Dropout(0.1)`, and `GELU`, and how does changing `H` from `8` to `4` affect this total?",
      options: [
        "`65,472` parameters; halving `H` from `8` to `4` halves the attention parameter count because fewer head projection matrices are instantiated.",
        "`74,400` parameters; changing `H` from `8` to `4` leaves the total unchanged because `H * d_k = 96` remains constant across both configurations.",
        "`74,784` parameters; changing `H` from `8` to `4` leaves the total unchanged because `H * d_k = 96` remains constant across both configurations."
      ],
      answerIndex: 2,
      explanation: "Two `LayerNorm(96)` layers contribute $2 \\times (2 \\times 96) = 384$ parameters; MHA (`Wq, Wk, Wv, Wo`, each `96 -> 96` with bias) contributes $4 \\times (96 \\times 96 + 96) = 37{,}248$; the FFN contributes $(96 \\times 192 + 192) + (192 \\times 96 + 96) = 18{,}624 + 18{,}528 = 37{,}152$; `Dropout` and `GELU` have `0`. Total $= 384 + 37{,}248 + 37{,}152 = 74{,}784$, and changing `H` from `8` to `4` only changes `d_k` from `12` to `24` while keeping $H \\times d_k = 96$ constant. Option A omits `Wo` ($9{,}312$ params) and falsely assumes MHA parameters scale with `H`. Option B omits the `384` parameters from the two `LayerNorm` layers.",
      sourceSection: "## 3. Build and train a compact transformer"
    },
    {
      id: "11-q23",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Silent Broadcasting Bug in PositionalEncoding",
      difficulty: "hard",
      question: "A `PositionalEncoding` module stores `self.pe` with shape `(5000, 1, 96)` (`(max_len, 1, D)`), and its `forward` runs:\n```python\ndef forward(self, x):\n    return x + self.pe[:x.size(0)]\n```\nA student passes a `batch_first=True` tensor `x` of shape `(64, 44, 96)` (`B=64, L=44, D=96`). What happens at runtime?",
      options: [
        "PyTorch raises a `RuntimeError` because `(64, 44, 96)` and `(64, 1, 96)` have mismatched sizes along dimension `1` and cannot be broadcast.",
        "PyTorch slices `44` positional vectors automatically using `x.size(1)` whenever `self.pe` is registered via `register_buffer`, so positions remain intact.",
        "It executes silently without error, slicing `(64, 1, 96)` and broadcasting it across `L=44`—adding one constant batch-index vector to every token in each sentence."
      ],
      answerIndex: 2,
      explanation: "Since `x.size(0) == 64`, `self.pe[:64]` has shape `(64, 1, 96)`. Under PyTorch broadcasting, `(64, 44, 96) + (64, 1, 96)` succeeds silently! As a result, sample `b` receives `pe[b]` added identically to all `44` of its tokens, destroying token order information. Fix: store `pe` as `(1, max_len, D)` and add `self.pe[:, :x.size(1), :]`. Options A and B are false.",
      sourceSection: "## 1. What is a transformer?"
    },
    {
      id: "11-q24",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Non-Contiguous .view() Crash After .transpose()",
      difficulty: "medium",
      question: "At the end of Multi-Head Attention, `ctx` has shape `(32, 8, 44, 12)` (`(B, H, L, d_k)`). The code executes:\n```python\nout = ctx.transpose(1, 2).view(32, 44, 96)\n```\nWhat happens at runtime and why?",
      options: [
        "It raises a `RuntimeError` because `.transpose(1, 2)` is non-contiguous for `.view()`; fix with `.contiguous().view(32, 44, 96)` or `.reshape(...)`.",
        "It runs without error but silently interleaves batch items across heads because `.transpose(1, 2)` modifies the underlying storage in place without updating strides.",
        "It raises a `ValueError` because `.view()` cannot reduce a 4D tensor directly to a 3D tensor without first calling `torch.flatten(ctx, start_dim=2)`."
      ],
      answerIndex: 0,
      explanation: "`.transpose(1, 2)` swaps strides without copying memory, returning a non-contiguous tensor. `.view()` requires contiguous memory across merged axes (`8` and `12`) and throws `RuntimeError: view size is not compatible with input tensor's size and stride`. Calling `.contiguous().view(...)` (or `.reshape(...)`) allocates contiguous memory first. Options B and C misstate how `.transpose()` and `.view()` work.",
      sourceSection: "## 3. Build and train a forecasting transformer"
    },
    {
      id: "11-q25",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Causal Mask Sized by Batch Size Instead of Sequence Length",
      difficulty: "medium",
      question: "While building a decoder self-attention block for input `tgt` of shape `(32, 20, 512)` (`B=32, L=20, D=512`), a student constructs the causal mask as:\n```python\nmask = torch.triu(torch.full((tgt.size(0), tgt.size(0)), float('-inf')), diagonal=1)\nscores = (Q @ K.transpose(-2, -1)) / math.sqrt(64)  # shape: (32, 8, 20, 20)\nscores = scores + mask\n```\nWhat fails and how do you fix it?",
      options: [
        "`diagonal=1` masks the main diagonal as well, causing every row of `softmax(scores)` to become `NaN`; fix by changing `diagonal=1` to `diagonal=0`.",
        "`mask` has shape `(32, 32)` (sized by `B` instead of `L`), causing a broadcasting `RuntimeError` against `(32, 8, 20, 20)`; fix by sizing `mask` to `(tgt.size(1), tgt.size(1))`.",
        "Adding `float('-inf')` to `scores` works only when `scores` is on CPU; on GPU it throws a `TypeError` unless replaced with `torch.zeros((20, 20))`."
      ],
      answerIndex: 1,
      explanation: "Because `tgt` is `batch_first=True`, `tgt.size(0) == 32` is `batch_size`, whereas the attention score matrix has spatial size `(L, L) = (20, 20)`. Adding `(32, 32)` to `(32, 8, 20, 20)` raises a broadcasting `RuntimeError`. Sizing the mask to `(tgt.size(1), tgt.size(1)) = (20, 20)` broadcasts cleanly across `(B, H)`. Option A is backwards (`diagonal=1` keeps the main diagonal unmasked; `diagonal=0` would mask it), and Option C is false.",
      sourceSection: "## 1. What is a transformer?"
    },
    {
      id: "11-q26",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Missing .transpose(1, 2) Before RevIN in SAMformer",
      difficulty: "hard",
      question: "In a channel-wise forecasting Transformer, `x` has shape `(B, 7, 96)` (`7` channels, `96` time steps), and `self.revin = RevIN(num_features=7, affine=True)` expects `(B, seq_len, num_features)` so it normalises over `dim=1` and scales the last axis by `affine_weight` of shape `(7,)`.\n```python\ndef forward(self, x):\n    x_norm = self.revin(x, mode='norm')\n    ...\n```\nWhat happens at runtime, and why is changing `RevIN(num_features=96)` NOT a valid fix?",
      options: [
        "It silently produces valid normalised channels, but `RevIN(num_features=96)` would raise a shape mismatch in the downstream `(7, 7)` cross-channel attention layer; fix by calling `x.reshape(B, 96, 7)`.",
        "It raises a broadcasting `RuntimeError` (`96 != 7`), and `num_features=96` would wrongly normalise across heterogeneous channels instead of time; fix via `self.revin(x.transpose(1, 2), mode='norm').transpose(1, 2)`.",
        "It raises a broadcasting `RuntimeError` (`96 != 7`), and `num_features=96` would fail because `RevIN` requires `num_features` to be a power of 2; fix by padding the temporal axis from `96` to `128`."
      ],
      answerIndex: 1,
      explanation: "Passing `(B, 7, 96)` into `RevIN(num_features=7)` triggers a broadcasting `RuntimeError` when multiplying the last dimension (`96`) by `affine_weight` of shape `(7,)`. Setting `num_features=96` silences the crash but computes mean/std along `dim=1` *across the 7 heterogeneous physical channels* instead of per-channel over the `96` time steps; the correct fix is `self.revin(x.transpose(1, 2), mode='norm').transpose(1, 2)`. Option A is wrong because it crashes immediately (and `reshape` scrambles channel/time alignment rather than transposing). Option C is wrong because `RevIN` has no power-of-2 restriction.",
      sourceSection: "## 3. Build and train a forecasting transformer"
    }
  ]
});

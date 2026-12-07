window.QUIZ_BANK = window.QUIZ_BANK || [];
window.QUIZ_BANK.push({
  moduleId: "10",
  moduleTitle: "10 - RNNs, LSTMs & NLP",
  sourceFiles: [
    "notes_md/Day10-RNNs_and_LSTMs_morning_solutions.md"
  ],
  questions: [
    {
      id: "10-q01",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Sequential Data & Recurrent State Representation",
      difficulty: "medium",
      question: "Why can a Recurrent Neural Network process variable-length sequences with a fixed parameter budget, whereas a standard Feed-Forward Network (FFN) mapped directly over concatenated time steps cannot?",
      options: [
        "An RNN applies the same shared transition matrices $W_{ih}$ and $W_{hh}$ recursively to a persistent hidden state $h_t$, decoupling model parameters from sequence length.",
        "An RNN dynamically allocates a fresh weight matrix $W_t$ for each incoming time step at runtime and averages those matrices back into a fixed buffer after each batch.",
        "An RNN converts variable-length input sequences into fixed-size frequency histograms before the first hidden layer, whereas an FFN must operate strictly in the raw time domain."
      ],
      answerIndex: 0,
      explanation: "Because an RNN reuses the exact same weight matrices $W_{ih}$ and $W_{hh}$ at every step $t$ via $h_t = \\phi(W_{ih} x_t + b_{ih} + W_{hh} h_{t-1} + b_{hh})$, its parameter count depends only on `input_size` and `hidden_size`, not sequence length, while $h_t$ summarises prior context. Option B is false (weights are shared, never dynamically allocated per step), and Option C is false (RNNs process sequences step-by-step in the time domain without histogram conversion).",
      sourceSection: "## 3. Recurrent Neural Networks (RNNs)"
    },
    {
      id: "10-q02",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Word Embeddings vs One-Hot Encoding Geometry",
      difficulty: "medium",
      question: "Beyond reducing memory from sparse $V$-dimensional vectors, what fundamental geometric limitation of one-hot token encodings is overcome by a learned `nn.Embedding(V, E)` layer?",
      options: [
        "One-hot vectors cannot be differentiated through during backpropagation because their entries are binary integers, whereas `nn.Embedding` stores continuous float weights.",
        "Every pair of distinct one-hot vectors is orthogonal with identical distance $\\sqrt{2}$, whereas embeddings place related words closer in $\\mathbb{R}^E$.",
        "One-hot vectors force every token in a vocabulary to share the exact same output logit bias in the final linear projection, preventing rare words from ever being predicted."
      ],
      answerIndex: 1,
      explanation: "In one-hot space, $e_i^T e_j = 0$ and $\\Vert e_i - e_j \\Vert_2 = \\sqrt{2}$ for all $i \\ne j$, so 'cat' is just as dissimilar to 'dog' as to 'submarine'. A learned `nn.Embedding(V, E)` maps tokens into a dense continuous space $\\mathbb{R}^E$ ($E \\ll V$) where co-occurring or semantically similar words acquire aligned vector directions. Option A is false (one-hot float tensors are trivially differentiable into $W_{ih}$), and Option C is false (output biases belong to the final classifier head, independent of input encoding).",
      sourceSection: "## 2. Text representation"
    },
    {
      id: "10-q03",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "BPTT Eigenvalue Mechanics & Gradient Instability",
      difficulty: "hard",
      question: "During Backpropagation Through Time (BPTT) across $T$ steps in a vanilla `tanh` RNN, the gradient $\\frac{\\partial h_t}{\\partial h_{t-k}}$ involves a product of $k$ Jacobians $\\prod_{j=1}^{k} \\text{diag}(\\tanh'(z_{t-j+1})) W_{hh}^T$. Under what spectral condition do gradients vanish versus explode?",
      options: [
        "Gradients explode whenever the hidden dimension $H$ exceeds sequence length $T$, and vanish whenever $T > H$, regardless of the eigenvalues of $W_{hh}$ or the activation derivative.",
        "Gradients vanish whenever the largest singular value of $W_{hh}$ exceeds $1$ because $\\tanh'$ saturates to $0$, and explode whenever all eigenvalues of $W_{hh}$ lie strictly inside $(-1, 1)$.",
        "If the dominant eigenvalue of $W_{hh}$ is $< 1$ (compounded by $\\tanh' \\in (0, 1]$), gradients decay exponentially (vanish); if it is $> 1$ and activations are unsaturated, they grow exponentially (explode)."
      ],
      answerIndex: 2,
      explanation: "Repeatedly multiplying by $W_{hh}^T$ raises its eigenvalues to the $k$-th power. Because $\\tanh'(z) = 1 - \\tanh^2(z) \\le 1$, any spectral radius $\\rho(W_{hh}) < 1$ guarantees exponential shrinkage (vanishing gradients). Conversely, if $\\rho(W_{hh}) > 1$ and $\\tanh'$ is not near zero, repeated multiplication causes exponential growth (exploding gradients). Option A falsely ties stability to $H$ vs $T$, and Option B inverts the $< 1$ and $> 1$ spectral regimes.",
      sourceSection: "## 3. Recurrent Neural Networks (RNNs)"
    },
    {
      id: "10-q04",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "LSTM Cell State Highway vs Multiplicative Hidden State",
      difficulty: "hard",
      question: "How does the gradient path through an LSTM's cell state $c_t = f_t \\odot c_{t-1} + i_t \\odot \\tilde{c}_t$ fundamentally differ from the hidden-state recurrence $h_t = \\tanh(W_{ih} x_t + W_{hh} h_{t-1})$ of a vanilla RNN?",
      options: [
        "The cell state updates additively via forget-gate scaling $f_t$, keeping $\\frac{\\partial c_t}{\\partial c_{t-1}} \\approx 1$ when $f_t \\approx 1$ without $W_{hh}^T$ or $\\tanh'$ decay.",
        "The cell state bypasses backpropagation entirely by using a closed-form exponential moving average with fixed non-learnable decay constants instead of trainable gate weights.",
        "The cell state applies a second $W_{hh}$ projection after every forget gate so that eigenvalues are normalised to exact unit length at every time step during BPTT."
      ],
      answerIndex: 0,
      explanation: "Because $c_t$ is updated linearly and additively from $c_{t-1}$ via element-wise multiplication by $f_t$, the direct temporal derivative $\\frac{\\partial c_t}{\\partial c_{t-1}} = \\text{diag}(f_t)$ avoids both repeated dense matrix multiplication by $W_{hh}^T$ and squashing derivatives $\\tanh'$, acting like a temporal residual highway. Option B is false ($f_t, i_t, o_t$ are fully learnable via BPTT), and Option C is false (there is no $W_{hh}$ normalisation on $c_t$).",
      sourceSection: "## 4. Long Short-Term Memory (LSTM) networks"
    },
    {
      id: "10-q05",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "LSTM Gate Activations & Hidden State Exposure",
      difficulty: "medium",
      question: "In an LSTM cell, why is the cell state $c_t$ transformed via $h_t = o_t \\odot \\tanh(c_t)$ rather than passing $c_t$ directly to the next layer and output head?",
      options: [
        "Because $c_t$ is stored as an integer buffer for discrete memory indexing, so $\\tanh(c_t)$ is required to cast it back into a differentiable floating-point tensor.",
        "Because $c_t$ can accumulate unbounded sums across steps; $\\tanh(c_t)$ bounds values to $(-1, 1)$ while the sigmoid output gate $o_t \\in (0, 1)$ selectively exposes only step-relevant memory.",
        "Because the forget gate $f_t$ already zeroes out $c_t$ after every step, so multiplying by $o_t$ and $\\tanh$ is necessary to reconstruct the erased short-term hidden state."
      ],
      answerIndex: 1,
      explanation: "Since $c_t = f_t \\odot c_{t-1} + i_t \\odot \\tilde{c}_t$ accumulates additive updates, its magnitude can grow beyond $[-1, 1]$ and store long-term facts not all needed at step $t$. Applying $\\tanh(c_t)$ squashes values into $(-1, 1)$ and gating by $o_t = \\sigma(\\cdot) \\in (0, 1)$ filters which components are exposed as $h_t$. Option A is false ($c_t$ is continuous float), and Option C is false ($f_t$ retains long-term memory rather than zeroing it each step).",
      sourceSection: "## 4. Long Short-Term Memory (LSTM) networks"
    },
    {
      id: "10-q06",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Next-Token Teacher Forcing vs Autoregressive Decoding",
      difficulty: "medium",
      question: "Why does a next-token RNN language model train on 1-step-shifted ground-truth pairs $([w_t, \\dots, w_{t+p-1}], [w_{t+1}, \\dots, w_{t+p}])$ in parallel loss evaluation, yet must run strictly sequentially one sampled token at a time during generation?",
      options: [
        "During training, PyTorch disables the recurrent hidden state $h_{t-1}$ to compute all positions independently, whereas generation re-enables $h_{t-1}$ sequentially.",
        "During training, softmax is replaced by argmax so future words are ignored, whereas generation requires softmax over the entire vocabulary at every layer.",
        "Training feeds known ground-truth prefixes upfront (teacher forcing), whereas generation must sample $w_{t+1}$ from $\\text{softmax}(y_t)$ before feeding it back."
      ],
      answerIndex: 2,
      explanation: "In training, the ground-truth input sequence $[w_t, \\dots, w_{t+p-1}]$ is provided upfront (teacher forcing) so the RNN unrolls over known tokens and compares all $p$ logit vectors against $[w_{t+1}, \\dots, w_{t+p}]$. At inference, future tokens do not exist yet, so each generated token must be sampled from $\\text{softmax}(y_t)$ and fed back as input for step $t+1$. Option A is false (RNNs always propagate $h_{t-1}$ during training), and Option B is false.",
      sourceSection: "## 3. Recurrent Neural Networks (RNNs)"
    },
    {
      id: "10-q07",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "ConvLSTM Spatial-Temporal Mechanism",
      difficulty: "medium",
      question: "In a ConvLSTM applied to sequential video frames, how does replacing dense matrix multiplications with 2D convolutions inside the gates change both representation and parameter scaling?",
      options: [
        "It preserves 2D spatial topology $(C, H, W)$ in both $h_t$ and $c_t$ while keeping gate parameters independent of spatial resolution $H \\times W$ through local convolutional weight sharing.",
        "It removes the forget and output gates so that spatial pooling layers can act as deterministic memory filters without requiring any recurrent state tensor $c_t$.",
        "It flattens each frame into a 1D spatial vector before applying depthwise convolutions along the batch axis so neighbouring mini-batch items share temporal states."
      ],
      answerIndex: 0,
      explanation: "A standard LSTM flattens an image into a vector of size $C \\cdot H \\cdot W$, destroying 2D spatial adjacency and causing parameter counts to explode quadratically with pixel count. ConvLSTM replaces $W x_t + U h_{t-1}$ inside every gate with 2D convolutions $W * x_t + U * h_{t-1}$, preserving 2D feature maps in $h_t, c_t$ and sharing kernel weights across space. Options B and C misdescribe the ConvLSTM formulation.",
      sourceSection: "## Recent Advances"
    },
    {
      id: "10-q08",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "BPTT Jacobian Analysis: Vanilla RNN vs LSTM",
      difficulty: "hard",
      question: "In an LSTM cell update $c_t = f_t \\odot c_{t-1} + i_t \\odot \\tilde{c}_t$, why does the cell state mitigate vanishing gradients compared to a vanilla `tanh` RNN, and under what condition can gradients still vanish along the cell highway?",
      options: [
        "The direct Jacobian $\\frac{\\partial c_t}{\\partial c_{t-1}} = \\text{diag}(f_t)$ bypasses repeated $W_{hh}^T$ and $\\tanh'$ factors when $f_t \\approx 1$, but still decays exponentially if $f_t \\approx 0$ persists.",
        "The direct Jacobian $\\frac{\\partial c_t}{\\partial c_{t-1}} = \\text{diag}(i_t + o_t)$ guarantees unit-norm gradients across arbitrary horizons, and vanishes only when the candidate activation $\\tilde{c}_t$ saturates near $\\pm 1$.",
        "The additive update eliminates all multiplicative terms from BPTT so $\\frac{\\partial c_t}{\\partial c_{t-1}} = I$ identically, and gradients vanish only when the output gate $o_t$ approaches $1$ across consecutive steps."
      ],
      answerIndex: 0,
      explanation: "In a vanilla `tanh` RNN, $\\frac{\\partial h_t}{\\partial h_{t-k}} = \\prod_{j=1}^{k} \\text{diag}(\\tanh'(z_{t-j+1})) W_{hh}^T$ shrinks exponentially whenever $\\rho(W_{hh}) < 1$ (compounded by $\\tanh' \\le 1$). In an LSTM, the additive cell highway gives a direct partial derivative $\\frac{\\partial c_t}{\\partial c_{t-1}} = \\text{diag}(f_t)$, avoiding repeated $W_{hh}^T$ and $\\tanh'$ multiplication when $f_t \\approx 1$; however, if $f_t \\approx 0$ across consecutive steps, $\\prod f_j$ still shrinks exponentially to intentionally reset forgotten segments. Option B is wrong because the direct cell-to-cell derivative depends on $f_t$, not $i_t + o_t$. Option C is wrong because $f_t \\odot c_{t-1}$ still multiplies by $f_t$ (so the Jacobian is $\\text{diag}(f_t)$, not $I$), and $o_t \\approx 1$ passes rather than blocks gradients.",
      sourceSection: "## 4. Long Short-Term Memory (LSTM) networks"
    },
    {
      id: "10-q09",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Exploding Gradients & Gradient Clipping Limits",
      difficulty: "hard",
      question: "While training a 2-layer vanilla RNN on 100-token sequences, the loss spikes to `NaN` after epoch 2. You add global gradient norm clipping (`max_norm=1.0`), which stabilises training, yet the model still fails to learn dependencies spanning more than ~8 tokens. What explains both observations?",
      options: [
        "Gradient clipping rescales all gradient norms to exact unit length at every time step, which eliminates vanishing gradients but accidentally zeroes out the embedding gradients.",
        "Clipping caps large norms from BPTT factors with eigenvalue $> 1$, preventing `NaN` spikes, but cannot restore decayed gradients when eigenvalues $< 1$ and $\\tanh' \\le 1$.",
        "Gradient clipping only applies to the output linear layer $W_{ho}$ and leaves the recurrent weights $W_{hh}$ unclipped, so long-range dependencies continue to diverge silently."
      ],
      answerIndex: 1,
      explanation: "Gradient clipping is an asymmetric remedy: when the gradient norm exceeds `max_norm`, it scales the vector down to prevent destructive parameter jumps (`NaN`s from exploding gradients). However, when long-range gradient components have already decayed exponentially to $\\approx 0$ (vanishing gradients), clipping does nothing to restore them—requiring a gated architecture like an LSTM. Options A and C misstate how global gradient clipping operates.",
      sourceSection: "## 3. Recurrent Neural Networks (RNNs)"
    },
    {
      id: "10-q10",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Diagnosing Short-Range Bias in Vanilla RNNs",
      difficulty: "medium",
      question: "A 1-layer vanilla `tanh` RNN language model (`embed_dim=128`, `hidden_size=128`, trained with Adam at `lr=5e-3` using sliding windows of `seq_len=4` tokens and `CrossEntropyLoss`) is trained on a corpus of short text jokes (`vocab_size ≈ 6,000`). Training cross-entropy loss falls from `7.505` to `1.195`, yet autoregressively generated jokes sound fluent for only 3–5 words before drifting incoherently off-topic. What is the primary cause?",
      options: [
        "The Adam optimiser with `lr=5e-3` decays the recurrent weight matrix $W_{hh}$ to zero after 10 epochs, converting the RNN into a unigram bag-of-words model.",
        "A final cross-entropy loss of `1.195` corresponds to uniform random guessing over the vocabulary, indicating that the embedding layer never received gradients.",
        "Truncating training windows to `seq_len=4` restricts BPTT to 4-token spans, and a vanilla RNN's decaying hidden state favours local n-gram phrasing over global setup-to-punchline coherence."
      ],
      answerIndex: 2,
      explanation: "Because BPTT only unrolls across `seq_len=4` tokens, the model is never explicitly penalised for failing to remember a joke setup 15 words earlier, and a vanilla RNN's multiplicative hidden state rapidly overwrites older context. Consequently, it achieves low per-token loss (`1.195`) via local phrasing while drifting globally during autoregressive generation. Options A and B contradict the training dynamics and loss drop from `7.505`.",
      sourceSection: "## 3. Recurrent Neural Networks (RNNs)"
    },
    {
      id: "10-q11",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "LSTM vs Vanilla RNN Convergence & Capacity",
      difficulty: "medium",
      question: "A 1-layer LSTM language model (`embed_dim=128`, `hidden_size=128`) and a 1-layer vanilla `tanh` RNN language model (`embed_dim=128`, `hidden_size=128`) are trained under identical settings (Adam, `CrossEntropyLoss`, `seq_len=4` token windows, untied embedding and output weights) on a corpus of short text jokes. The LSTM reaches a lower training loss (`1.051` vs `1.195`) and produces more coherent multi-clause text. Which two factors jointly explain this gain?",
      options: [
        "The LSTM's gated cell state selectively retains clause-level context without rapid decay, and its four-gate structure provides $4\\times$ the recurrent parameters for the same hidden size `128`.",
        "The LSTM eliminates all non-linear activations inside the recurrent update to create a convex objective, and automatically doubles `seq_len` from `4` to `8` internally.",
        "The LSTM replaces `nn.CrossEntropyLoss` with a sequence-level BLEU objective and shares weights between `nn.Embedding` and the output linear classifier by default."
      ],
      answerIndex: 0,
      explanation: "Matching `hidden_size=128` does not mean equal capacity: an LSTM has $4\\times$ the recurrent parameters (forget, input, candidate, output gates) and an additive cell state $c_t$ that preserves relevant context across clauses far better than a vanilla RNN's `tanh` recurrence. Option B is false (LSTMs use sigmoid and `tanh` and keep `seq_len=4`), and Option C is false (both use `CrossEntropyLoss` and untied weights).",
      sourceSection: "## 4. Long Short-Term Memory (LSTM) networks"
    },
    {
      id: "10-q12",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Autoregressive Sampling & Exposure Bias",
      difficulty: "medium",
      question: "A student trains an LSTM language model with teacher forcing and observes low validation loss, but during long autoregressive generation the output occasionally spirals into repetitive nonsense after one awkward word choice. What theoretical phenomenon best explains this?",
      options: [
        "PyTorch's `nn.LSTM` resets its cell state $c_t$ to zero whenever a token appears twice in the same generated sequence, erasing all prior context.",
        "Training conditions on clean ground-truth prefixes, whereas generation conditions on its own samples, so one off-distribution token compounds errors.",
        "Because `F.softmax` is non-monotonic on negative logits, sampling from `softmax(y_t)` systematically selects the lowest-probability vocabulary tokens whenever hidden norms grow."
      ],
      answerIndex: 1,
      explanation: "This mismatch between training (conditioning on ground-truth history via teacher forcing) and inference (conditioning on the model's own previously sampled tokens) is known as exposure bias: once an atypical token is sampled, the hidden/cell state enters a region unseen during training, causing compounding errors. Option A is false (`nn.LSTM` never auto-resets on repeated tokens), and Option C is false (`softmax` is strictly order-preserving).",
      sourceSection: "## 3. Recurrent Neural Networks (RNNs)"
    },
    {
      id: "10-q13",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "One-Hot Input vs nn.Embedding Equivalence & Bottleneck",
      difficulty: "hard",
      question: "A colleague claims that feeding `V=10,000` one-hot vectors directly into `nn.RNN(input_size=10000, hidden_size=128, bias=True)` is parameter-equivalent to `nn.Embedding(10000, 128)` followed by `nn.RNN(128, 128, bias=True)`, so dropping `nn.Embedding` saves memory and compute. Which evaluation is accurate?",
      options: [
        "The claim is valid: removing `nn.Embedding(10000, 128)` eliminates $1{,}280{,}000$ lookup weights while `W_ih` in `nn.RNN(10000, 128)` uses sparse indexing automatically, reducing both parameter count and GPU memory.",
        "The claim is flawed: `W_ih` alone already holds $1{,}280{,}000$ weights (matching the embedding table), while materialising dense `(B, T, 10000)` one-hot tensors wastes GPU memory and compute on 99.99% zeros.",
        "The claim is partially right: both architectures have strictly identical total parameter counts down to the last weight, but one-hot inputs cannot be backpropagated because their entries are binary integers."
      ],
      answerIndex: 1,
      explanation: "Multiplying a one-hot vector $e_i \\in \\mathbb{R}^{10000}$ by $W_{ih} \\in \\mathbb{R}^{128 \\times 10000}$ uses $10{,}000 \\times 128 = 1{,}280{,}000$ weights—the exact same size as `nn.Embedding(10000, 128)`—while forcing PyTorch to allocate dense `(B, T, 10000)` float tensors and multiply across 99.99% zeros instead of an $O(1)$ row lookup (and `nn.Embedding` also decouples $E$ from $H$ and supports pre-trained vectors). Option A is wrong because `W_ih` still holds all $1{,}280{,}000$ weights and performs dense matmuls, not sparse indexing. Option C is wrong because adding `nn.Embedding(10000, 128)` before `nn.RNN(128, 128)` adds `128 * 128 = 16,384` weights in `W_ih` (not identical), and float one-hot tensors are trivially differentiable into `W_ih`.",
      sourceSection: "## 2. Text representation"
    },
    {
      id: "10-q14",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Stacked nn.RNN Output & Final Hidden Shapes",
      difficulty: "medium",
      question: "Trace the shapes of `output`, `h_n`, and `logits` in this stacked RNN language model (`batch_first=True`):\n```python\nemb = nn.Embedding(num_embeddings=8000, embedding_dim=64)\nrnn = nn.RNN(input_size=64, hidden_size=128, num_layers=3, batch_first=True)\nfc  = nn.Linear(128, 8000)\n\nx = torch.randint(0, 8000, (16, 20))  # (B=16, seq_len=20)\nh0 = torch.zeros(3, 16, 128)\noutput, h_n = rnn(emb(x), h0)\nlogits = fc(output)\n```",
      options: [
        "`output`: `(16, 20, 384)`, `h_n`: `(16, 3, 128)`, `logits`: `(16, 20, 8000)`",
        "`output`: `(20, 16, 128)`, `h_n`: `(3, 16, 128)`, `logits`: `(20, 16, 8000)`",
        "`output`: `(16, 20, 128)`, `h_n`: `(3, 16, 128)`, `logits`: `(16, 20, 8000)`"
      ],
      answerIndex: 2,
      explanation: "`emb(x)` maps `(16, 20)` $\\to$ `(16, 20, 64)`. With `batch_first=True`, `output` holds only the top (3rd) layer's hidden states at all `20` steps: `(16, 20, 128)`. Regardless of `batch_first`, `h_n` always has shape `(num_layers, B, H) = (3, 16, 128)`. Finally, `fc(output)` projects the last axis `128 -> 8000`, giving `(16, 20, 8000)`. Option A wrongly concatenates all 3 layers (`3 * 128 = 384`) and swaps `h_n`'s axes; Option B ignores `batch_first=True`.",
      sourceSection: "## 3. Recurrent Neural Networks (RNNs)"
    },
    {
      id: "10-q15",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Stacked nn.LSTM with Default batch_first=False",
      difficulty: "hard",
      question: "Consider a stacked `nn.LSTM` using PyTorch's default `batch_first=False`:\n```python\nlstm = nn.LSTM(input_size=64, hidden_size=128, num_layers=3)  # batch_first=False\nx  = torch.randn(20, 16, 64)   # (seq_len=20, B=16, input_size=64)\nh0 = torch.zeros(3, 16, 128)\nc0 = torch.zeros(3, 16, 128)\nout, (h_n, c_n) = lstm(x, (h0, c0))\nlast_step = out[-1]\n```\nWhat are the shapes of `out`, `c_n`, and `last_step`?",
      options: [
        "`out`: `(20, 16, 128)`, `c_n`: `(3, 16, 128)`, `last_step`: `(16, 128)`",
        "`out`: `(16, 20, 128)`, `c_n`: `(3, 16, 128)`, `last_step`: `(20, 128)`",
        "`out`: `(20, 16, 128)`, `c_n`: `(20, 16, 128)`, `last_step`: `(16, 128)`"
      ],
      answerIndex: 0,
      explanation: "With `batch_first=False`, `out` preserves `(seq_len, B, H) = (20, 16, 128)` from the final layer. Indexing `out[-1]` selects the last time step across the batch, yielding `(16, 128)` (identical to `h_n[-1]`). Meanwhile `c_n` stores only the final-step cell state for each of the `3` layers: `(3, 16, 128)`. Option B assumes `batch_first=True`; Option C confuses `c_n` with a full-sequence output tensor.",
      sourceSection: "## Pre-packaged implementations"
    },
    {
      id: "10-q16",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Language Model Permute for CrossEntropyLoss",
      difficulty: "medium",
      question: "Trace the shapes of `y_pred` and `logits_ce` for token batch `x` of shape `(32, 10)` (`B=32, seq_len=10`):\n```python\nemb  = nn.Embedding(6000, 128)\nlstm = nn.LSTM(128, 256, num_layers=2, batch_first=True)\nfc   = nn.Linear(256, 6000)\n\nh, _ = lstm(emb(x))\ny_pred = fc(h)\nlogits_ce = y_pred.permute(0, 2, 1)\n```",
      options: [
        "`y_pred`: `(32, 10, 256)`, `logits_ce`: `(32, 256, 10)`",
        "`y_pred`: `(32, 10, 6000)`, `logits_ce`: `(32, 6000, 10)`",
        "`y_pred`: `(32, 10, 6000)`, `logits_ce`: `(10, 6000, 32)`"
      ],
      answerIndex: 1,
      explanation: "`emb(x)` produces `(32, 10, 128)`, `lstm` outputs `(32, 10, 256)`, and `fc(h)` maps `256 -> 6000`, giving `y_pred` of shape `(32, 10, 6000)`. Calling `.permute(0, 2, 1)` keeps axis 0 (`32`) and swaps axes 1 and 2, producing `(32, 6000, 10)` so class dimension `V=6000` sits at `dim=1` for `nn.CrossEntropyLoss`. Option A forgets the `fc` projection to `6000`; Option C applies `.permute(1, 2, 0)`.",
      sourceSection: "## 3. Recurrent Neural Networks (RNNs)"
    },
    {
      id: "10-q17",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Custom LSTMCell Gate Chunking & State Update",
      difficulty: "medium",
      question: "Inside a custom `LSTMCell.forward(x_t, (h_prev, c_prev))`:\n```python\ni2h = nn.Linear(96, 4 * 160)\nh2h = nn.Linear(160, 4 * 160)\n# x_t: (24, 96), h_prev: (24, 160), c_prev: (24, 160)\ngates = i2h(x_t) + h2h(h_prev)\nf_g, i_g, c_tilde, o_g = gates.chunk(4, dim=1)\nc_next = torch.sigmoid(f_g) * c_prev + torch.sigmoid(i_g) * torch.tanh(c_tilde)\n```\nWhat are the shapes of `gates`, `f_g`, and `c_next`?",
      options: [
        "`gates`: `(24, 640)`, `f_g`: `(6, 640)`, `c_next`: `(24, 160)`",
        "`gates`: `(24, 160)`, `f_g`: `(24, 40)`, `c_next`: `(24, 160)`",
        "`gates`: `(24, 640)`, `f_g`: `(24, 160)`, `c_next`: `(24, 160)`"
      ],
      answerIndex: 2,
      explanation: "Both `i2h(x_t)` and `h2h(h_prev)` output `(24, 4 * 160) = (24, 640)`, so `gates` has shape `(24, 640)`. `gates.chunk(4, dim=1)` splits dimension 1 (`640`) into 4 tensors of shape `(24, 160)`. Element-wise multiplication and addition with `c_prev` `(24, 160)` preserves shape `(24, 160)` for `c_next`. Option A chunks along `dim=0` (`24 / 4 = 6`), which would also crash on `f_g * c_prev`; Option B misses the `4 *` multiplier.",
      sourceSection: "## 4. Long Short-Term Memory (LSTM) networks"
    },
    {
      id: "10-q18",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "End-to-End Multi-Layer LSTM Language Model Trace",
      difficulty: "hard",
      question: "Given an integer token batch `x` of shape `(8, 15)` (`B=8, seq_len=15`), what are the exact shapes of `lstm_out`, `h_n`, `logits_ce`, and `next_token_probs`?\n```python\nemb  = nn.Embedding(4000, 64)\nlstm = nn.LSTM(input_size=64, hidden_size=192, num_layers=3, batch_first=True)\nfc   = nn.Linear(192, 4000)\n\ne = emb(x)\nh0 = torch.zeros(3, 8, 192)\nc0 = torch.zeros(3, 8, 192)\nlstm_out, (h_n, c_n) = lstm(e, (h0, c0))\nlogits = fc(lstm_out)\nlogits_ce = logits.permute(0, 2, 1)\nnext_token_probs = F.softmax(logits[:, -1, :], dim=-1)\n```",
      options: [
        "`lstm_out`: `(8, 15, 192)`, `h_n`: `(8, 3, 192)`, `logits_ce`: `(8, 4000, 15)`, `next_token_probs`: `(8, 4000)`",
        "`lstm_out`: `(15, 8, 192)`, `h_n`: `(3, 8, 192)`, `logits_ce`: `(15, 4000, 8)`, `next_token_probs`: `(15, 4000)`",
        "`lstm_out`: `(8, 15, 192)`, `h_n`: `(3, 8, 192)`, `logits_ce`: `(8, 4000, 15)`, `next_token_probs`: `(8, 4000)`"
      ],
      answerIndex: 2,
      explanation: "`emb(x)` produces `(8, 15, 64)`. With `batch_first=True`, `lstm_out` has shape `(B, seq_len, H) = (8, 15, 192)`, whereas final states `h_n` and `c_n` always stay `(num_layers, B, H) = (3, 8, 192)`. Projecting via `fc` yields `logits` of `(8, 15, 4000)`, `.permute(0, 2, 1)` gives `logits_ce` of `(8, 4000, 15)` for `CrossEntropyLoss`, and slicing `logits[:, -1, :]` + `softmax(dim=-1)` yields `(8, 4000)`. Option A wrongly applies `batch_first=True` to `h_n` (`(8, 3, 192)`). Option B ignores `batch_first=True` on `lstm_out`, swapping `B=8` and `seq_len=15` downstream.",
      sourceSection: "## Pre-packaged implementations"
    },
    {
      id: "10-q19",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "Stacked 2-Layer nn.RNN Parameter Count",
      difficulty: "medium",
      question: "How many trainable parameters are in `nn.RNN(input_size=64, hidden_size=128, num_layers=2, bias=True)`? (Recall PyTorch's `RNN` stores separate `b_ih` and `b_hh` biases per layer, and layer `l >= 1` receives the previous layer's `hidden_size`.)",
      options: [
        "`57,856`",
        "`49,664`",
        "`57,344`"
      ],
      answerIndex: 0,
      explanation: "Using $H(I + H + 2)$ per layer:\n- **Layer 0** ($I=64, H=128$): $128 \\times (64 + 128 + 2) = 128 \\times 194 = 24{,}832$.\n- **Layer 1** ($I=128, H=128$): $128 \\times (128 + 128 + 2) = 128 \\times 258 = 33{,}024$.\nTotal $= 24{,}832 + 33{,}024 = 57{,}856$. Option B mistakenly uses `input_size=64` for Layer 1 as well ($2 \\times 24{,}832 = 49{,}664$); Option C omits all bias vectors (`bias=False`: $24{,}576 + 32{,}768 = 57{,}344$).",
      sourceSection: "## 3. Recurrent Neural Networks (RNNs)"
    },
    {
      id: "10-q20",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "LSTMCell + Linear Head Parameter Count",
      difficulty: "hard",
      question: "How many total trainable parameters are in the two modules below combined (both use default `bias=True`, and PyTorch's `LSTMCell` stores both `b_ih` and `b_hh` of size `4 * H`)?\n```python\ncell = nn.LSTMCell(input_size=64, hidden_size=128, bias=True)\nhead = nn.Linear(128, 50, bias=True)\n```",
      options: [
        "`104,754`",
        "`105,778`",
        "`105,266`"
      ],
      answerIndex: 1,
      explanation: "Breaking it down:\n- `LSTMCell(64, 128, bias=True)`: $4 \\times 128 \\times (64 + 128 + 2) = 512 \\times 194 = 99{,}328$.\n- `Linear(128, 50, bias=True)`: $128 \\times 50 + 50 = 6{,}400 + 50 = 6{,}450$.\nTotal $= 99{,}328 + 6{,}450 = 105{,}778$. Option A omits both LSTM bias vectors (`98,304 + 6,450 = 104,754`); Option C includes only one `4H` bias vector in `LSTMCell` instead of both `b_ih` and `b_hh` (`98,816 + 6,450 = 105,266`).",
      sourceSection: "## 4. Long Short-Term Memory (LSTM) networks"
    },
    {
      id: "10-q21",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "Embedding + Stacked 2-Layer bias=False LSTM Parameters",
      difficulty: "hard",
      question: "Calculate the exact total trainable parameters in this sequence encoder (note `bias=False` on `nn.LSTM`, and `nn.Embedding` has no bias):\n```python\nemb  = nn.Embedding(num_embeddings=1000, embedding_dim=32)\nlstm = nn.LSTM(input_size=32, hidden_size=64, num_layers=2, bias=False)\n```",
      options: [
        "`81,152`",
        "`46,336`",
        "`89,344`"
      ],
      answerIndex: 2,
      explanation: "Per-layer breakdown:\n- `Embedding(1000, 32)`: $1{,}000 \\times 32 = 32{,}000$.\n- **LSTM Layer 0** ($I=32, H=64$, `bias=False`): $4 \\times 64 \\times (32 + 64) = 256 \\times 96 = 24{,}576$.\n- **LSTM Layer 1** ($I=64, H=64$, `bias=False`): $4 \\times 64 \\times (64 + 64) = 256 \\times 128 = 32{,}768$.\nTotal $= 32{,}000 + 24{,}576 + 32{,}768 = 89{,}344$. Option A wrongly uses `input_size=32` for Layer 1 (`32,000 + 2 * 24,576`); Option B forgets the $4\\times$ LSTM gate factor (`32,000 + 6,144 + 8,192`).",
      sourceSection: "## 4. Long Short-Term Memory (LSTM) networks"
    },
    {
      id: "10-q22",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "Full 2-Layer LSTM Language Model Parameter Breakdown",
      difficulty: "hard",
      question: "What is the exact total number of trainable parameters in this 2-layer LSTM language model? (All `bias=True` where applicable; PyTorch's `nn.LSTM` includes both `b_ih` and `b_hh` per layer.)\n```python\nemb  = nn.Embedding(2000, 64)\nlstm = nn.LSTM(input_size=64, hidden_size=128, num_layers=2, bias=True)\nfc   = nn.Linear(128, 2000, bias=True)\n```",
      options: [
        "`617,424` (`128,000` + `99,328` + `132,096` + `258,000`)",
        "`584,656` (`128,000` + `99,328` + `99,328` + `258,000`)",
        "`616,400` (`128,000` + `98,816` + `131,584` + `258,000`)"
      ],
      answerIndex: 0,
      explanation: "`nn.Embedding(2000, 64)` has $2{,}000 \\times 64 = 128{,}000$ weights (no bias). LSTM Layer 0 ($I=64, H=128$) has $4 \\times 128 \\times (64 + 128 + 2) = 99{,}328$ parameters; LSTM Layer 1 takes Layer 0's hidden state ($I=128, H=128$), giving $4 \\times 128 \\times (128 + 128 + 2) = 132{,}096$. Finally, `nn.Linear(128, 2000, bias=True)` has $128 \\times 2{,}000 + 2{,}000 = 258{,}000$. Summing gives $128{,}000 + 99{,}328 + 132{,}096 + 258{,}000 = 617{,}424$. Option B mistakenly reuses $I=64$ for Layer 1 instead of $I=128$. Option C counts only one bias vector per gate instead of both `b_ih` and `b_hh`, undercounting by $4 \\times 128 = 512$ per layer ($1{,}024$ total).",
      sourceSection: "## Pre-packaged implementations"
    },
    {
      id: "10-q23",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "CrossEntropyLoss Axis Permute Bug",
      difficulty: "medium",
      question: "In an RNN language model training step, `y_pred` has shape `(32, 4, 6000)` (`(B, seq_len, vocab_size)`) and `y_true` has shape `(32, 4)` (`(B, seq_len)`). The code executes:\n```python\ncriterion = nn.CrossEntropyLoss()\nloss = criterion(y_pred, y_true)\n```\nWhat happens at runtime and what is the exact fix?",
      options: [
        "It raises a `RuntimeError` because `CrossEntropyLoss` expects `(B, C, seq_len)` with classes on `dim=1`; fix it with `criterion(y_pred.permute(0, 2, 1), y_true)`.",
        "It executes silently by averaging logits across the vocabulary axis, causing near-zero gradients; fix it by applying `F.log_softmax(y_pred, dim=-1)` before passing to `criterion`.",
        "It raises a `ValueError` because `y_true` contains 2D integer token IDs instead of 3D one-hot targets; fix it by calling `F.one_hot(y_true, 6000).float()`."
      ],
      answerIndex: 0,
      explanation: "For multi-dimensional classification, `nn.CrossEntropyLoss` expects logits of shape `(B, C, d_1, ...)` and integer targets of shape `(B, d_1, ...)`. Here PyTorch interprets `dim=1` (`4`) as `C` and expects targets of shape `(32, 6000)`, immediately raising a shape mismatch `RuntimeError`. Permuting to `(32, 6000, 4)` fixes it. Option B is wrong (it crashes immediately, and applying `log_softmax` before `CrossEntropyLoss` is itself a bug), and Option C is wrong (`CrossEntropyLoss` accepts integer class indices directly).",
      sourceSection: "## 3. Recurrent Neural Networks (RNNs)"
    },
    {
      id: "10-q24",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "nn.LSTM Tuple Unpacking & Argument Bug",
      difficulty: "medium",
      question: "While refactoring a custom LSTM loop to PyTorch's pre-packaged `nn.LSTM`, a student writes:\n```python\nh, c = self.init_hidden(batch_size)\noutput, h, c = self.lstm(embedded, h, c)\n```\nWhy does this line fail, and how must it be written?",
      options: [
        "`nn.LSTM` only accepts `h` as input and computes `c` internally without returning it, so it must be called as `output, h = self.lstm(embedded, h)`.",
        "`nn.LSTM` expects a single tuple `(h, c)` and returns `(output, (h, c))`, so passing 3 arguments or unpacking 3 top-level values crashes.",
        "`nn.LSTM` requires `h` and `c` to be concatenated along `dim=0` into a single tensor of shape `(2 * num_layers, B, H)` before calling `self.lstm(embedded, hc)`."
      ],
      answerIndex: 1,
      explanation: "PyTorch's `nn.LSTM.forward(input, hx=None)` expects `hx` to be a single 2-tuple `(h_0, c_0)` and returns a 2-tuple `(output, (h_n, c_n))`. Passing `h, c` as separate positional arguments raises a `TypeError` (too many arguments), and unpacking 3 values raises a `ValueError`. Fix: `output, (h, c) = self.lstm(embedded, (h, c))`. Options A and C misstate the `nn.LSTM` API.",
      sourceSection: "## Pre-packaged implementations"
    },
    {
      id: "10-q25",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Silent Axis Swap with batch_first=False & Omitted h0",
      difficulty: "hard",
      question: "A student creates `lstm = nn.LSTM(input_size=128, hidden_size=256, num_layers=1)` (forgetting `batch_first=True`), feeds `x` of shape `(32, 10, 128)` (`B=32, seq_len=10`), and omits `(h0, c0)`:\n```python\nout, (h_n, c_n) = lstm(x)\n```\nWhat happens at runtime?",
      options: [
        "PyTorch immediately raises a `RuntimeError` because `x.size(0) == 32` is larger than `x.size(1) == 10`, which violates `batch_first=False`.",
        "PyTorch automatically infers `batch_first=True` whenever `(h0, c0)` is omitted and returns `out` of shape `(32, 10, 256)` with `h_n` of shape `(1, 32, 256)`.",
        "It runs silently without error, treating `32` as `seq_len` and `10` as `batch_size`, so states propagate across independent batch samples and `h_n` has shape `(1, 10, 256)`."
      ],
      answerIndex: 2,
      explanation: "When `(h0, c0)` is omitted, `nn.LSTM` auto-initialises zeros using `x.size(1)` as the batch size because `batch_first=False` by default. Thus NO runtime error is raised! Instead, PyTorch treats the `32` independent batch items as a 32-step time sequence and the `10` time steps as the batch dimension, producing `h_n` of shape `(1, 10, 256)` and completely corrupting training. Options A and B describe non-existent PyTorch checks.",
      sourceSection: "## Pre-packaged implementations"
    },
    {
      id: "10-q26",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Missing torch.no_grad() in Autoregressive Generation Loop",
      difficulty: "hard",
      question: "What subtle runtime issue occurs in this autoregressive LSTM generation function when `max_tokens = 2000`, even though `.backward()` is never called, and how should it be fixed?\n```python\ndef generate(model, seed_ids, max_tokens=2000):\n    model.eval()\n    h, c = model.init_hidden(batch_size=1)\n    inp = seed_ids  # shape: (1, 1)\n    generated = []\n    for _ in range(max_tokens):\n        logits, (h, c) = model(inp, (h, c))\n        probs = F.softmax(logits[:, -1, :], dim=-1)\n        next_id = torch.multinomial(probs, num_samples=1)\n        generated.append(next_id.item())\n        inp = next_id\n    return generated\n```",
      options: [
        "`model.eval()` freezes `(h, c)` to zeros after step 1, causing the loop to repeat the first token; fix by calling `model.train()` before entering the loop.",
        "`model.eval()` does not disable autograd, so `(h, c)` retains a 2000-step computation graph and leaks memory; fix by wrapping the loop in `with torch.no_grad():`.",
        "`torch.multinomial` requires raw logits rather than probabilities and raises a `RuntimeError` on step 1; fix by removing `F.softmax` and passing `logits[:, -1, :]` directly."
      ],
      answerIndex: 1,
      explanation: "`model.eval()` only switches layer modes such as Dropout and BatchNorm—it does **not** disable PyTorch's autograd engine. Because `(h, c)` is fed back into `model` on every iteration, all `2000` steps of intermediate gate activations remain pinned in the autograd graph, causing GPU/RAM usage to grow linearly until OOM; wrapping the loop in `with torch.no_grad():` prevents graph construction. Option A is wrong because `model.eval()` never freezes hidden states to zero. Option C is wrong because `torch.multinomial` specifically requires non-negative probabilities (so `F.softmax` is necessary, not a bug).",
      sourceSection: "## Pre-packaged implementations"
    }
  ]
});

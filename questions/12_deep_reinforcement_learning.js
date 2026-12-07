window.QUIZ_BANK = window.QUIZ_BANK || [];
window.QUIZ_BANK.push({
  moduleId: "12",
  moduleTitle: "12 - Deep Reinforcement Learning & DQN",
  sourceFiles: [
    "notes_md/Day12-Deep_RL_additional_solutions.md"
  ],
  questions: [
    {
      id: "12-q01",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "MDP Property vs POMDP & FrameStack(4)",
      difficulty: "medium",
      question: "Why does a single `(1, 84, 84)` greyscale screenshot of Super Mario Bros violate the Markov property $p(r, s' \\mid S_t, A_t) = p(r, s' \\mid \\mathcal{H}_t, A_t)$, and how does `FrameStack(4)` address this?",
      options: [
        "One frame hides velocity and direction (a POMDP); stacking 4 consecutive frames along the channel axis restores approximate Markov observability.",
        "A single frame omits RGB colour channels needed to compute immediate rewards; stacking 4 frames reconstructs a 4-channel RGBA tensor that satisfies the Bellman equation.",
        "A single frame prevents `nn.Conv2d` from computing spatial gradients over `(84, 84)` pixels; stacking 4 frames enables 3D temporal pooling across independent episodes."
      ],
      answerIndex: 0,
      explanation: "Under the Markov property, the current state $S_t$ must be a sufficient statistic of the entire history $\\mathcal{H}_t$ for predicting $(r, s')$. From one frozen screenshot, Mario's jump velocity and enemy travel directions are unobservable (a POMDP). Stacking 4 consecutive skipped frames into `(4, 84, 84)` lets the first `Conv2d` layer extract temporal motion cues, restoring approximate Markovianity. Options B and C misstate the role of colour and `Conv2d`.",
      sourceSection: "## Implementing a Deep RL algorithm"
    },
    {
      id: "12-q02",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Bellman Expectation vs Bellman Optimality Equations",
      difficulty: "hard",
      question: "How does the Bellman Expectation equation $V_\\pi(s) = \\mathbb{E}_\\pi[R_{t+1} + \\gamma V_\\pi(S_{t+1})]$ differ mathematically and operationally from the Bellman Optimality equation $Q^*(s, a) = \\mathbb{E}[R_{t+1} + \\gamma \\max_{a'} Q^*(S_{t+1}, a')]$?",
      options: [
        "The expectation equation only applies to deterministic environments with $\\gamma = 1$, whereas the optimality equation introduces stochasticity via the $\\max_{a'}$ operator.",
        "The expectation equation evaluates a fixed policy $\\pi$ linearly via its action expectation, whereas the optimality equation is non-linear (via $\\max_{a'}$) and defines the optimal value function directly.",
        "The expectation equation requires a neural network target copy to converge, whereas the optimality equation can be solved in closed form as a single linear system for any pixel state space."
      ],
      answerIndex: 1,
      explanation: "The Bellman Expectation equation is a linear system in $V_\\pi$ that evaluates the expected return of following a *specific* policy $\\pi$. In contrast, the Bellman Optimality equation replaces the policy expectation with the non-linear $\\max_{a'}$ operator, characterizing the *optimal* action-value function $Q^*$ independently of any sub-optimal behaviour policy (which is the basis of off-policy Q-learning/DQN). Options A and C misstate both linearity and applicability.",
      sourceSection: "## What is Reinforcement Leaning?"
    },
    {
      id: "12-q03",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Discount Factor Trade-offs & Return Horizon",
      difficulty: "medium",
      question: "In the discounted return $G_t = \\sum_{k=0}^{\\infty} \\gamma^k R_{t+k+1}$ with $\\gamma \\in [0, 1)$, what is the fundamental trade-off when tuning $\\gamma$ closer to $0$ versus closer to $1$?",
      options: [
        "A smaller $\\gamma \\to 0$ increases sensitivity to distant future rewards and slows convergence, whereas $\\gamma \\to 1$ makes the agent strictly myopic and eliminates bootstrap variance.",
        "Setting $\\gamma \\to 0$ disables $\\epsilon$-greedy exploration in favour of pure exploitation, whereas setting $\\gamma \\to 1$ forces the target network to synchronise at every gradient step.",
        "Small $\\gamma \\to 0$ yields a myopic policy favouring immediate rewards, whereas $\\gamma \\to 1$ values long horizons with higher variance and slower bootstrapping."
      ],
      answerIndex: 2,
      explanation: "Because reward $k$ steps ahead is weighted by $\\gamma^k$, small $\\gamma$ exponentially suppresses distant consequences (myopic, fast to bootstrap), while $\\gamma \\to 1$ values long-horizon outcomes (farsighted) but accumulates more future uncertainty/variance and takes longer to propagate credit backward (and in continuing tasks $\\gamma < 1$ is needed to keep $G_t$ bounded). Option A reverses the extremes; Option B confuses $\\gamma$ with $\\epsilon$ and `sync_every`.",
      sourceSection: "## What is Reinforcement Leaning?"
    },
    {
      id: "12-q04",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Why Experience Replay Stabilises Deep Q-Learning",
      difficulty: "medium",
      question: "Why does storing transitions $(S_t, A_t, R_{t+1}, S_{t+1}, \\text{done})$ in an Experience Replay `deque` and sampling uniform random mini-batches (`batch_size=32`) dramatically stabilise DQN training?",
      options: [
        "Random replay breaks strong temporal correlations between consecutive frames (approximating i.i.d. SGD), prevents catastrophic overwriting of earlier level regions, and reuses rare transitions.",
        "Random replay converts off-policy Q-learning into strictly on-policy Monte Carlo training by discarding every transition whose action differs from the current greedy `argmax` policy.",
        "Random replay guarantees that every mini-batch contains exactly one terminal transition `done=True`, eliminating the need for a `(1 - done.float())` mask in the TD target."
      ],
      answerIndex: 0,
      explanation: "Consecutive gameplay frames are almost identical and temporally correlated, which violates SGD's i.i.d. assumption and causes the CNN to overwrite Q-values for earlier level segments as it focuses on the current obstacle. Uniformly sampling a replay buffer decorrelates mini-batches, mitigates catastrophic forgetting, and improves sample efficiency by reusing informative transitions multiple times. Options B and C are false (replay is inherently off-policy and still requires terminal masking).",
      sourceSection: "## Implementing a Deep RL algorithm"
    },
    {
      id: "12-q05",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Double DQN Decoupling & Overestimation Bias",
      difficulty: "hard",
      question: "Standard DQN computes targets using $\\max_a Q_{\\text{target}}(S_{t+1}, a)$, whereas Double DQN computes $Q_{\\text{target}}(S_{t+1}, \\arg\\max_a Q_{\\text{prediction}}(S_{t+1}, a))$. What specific statistical bias does this decoupling mitigate?",
      options: [
        "Using the same network for selection and evaluation systematically underestimates Q-values because $\\mathbb{E}[\\max_a \\hat{Q}] \\le \\max_a \\mathbb{E}[\\hat{Q}]$ under zero-mean estimation noise.",
        "Since $\\mathbb{E}[\\max_a \\hat{Q}] \\ge \\max_a \\mathbb{E}[\\hat{Q}]$, one noisy network overestimates Q-values; separating selection (`prediction`) and evaluation (`target`) curbs this bias.",
        "Evaluating with `prediction` and selecting with `target` reduces GPU memory usage by half because `argmax` does not require allocating activation buffers for the convolutional backbone."
      ],
      answerIndex: 1,
      explanation: "By Jensen's inequality, taking the maximum over noisy Q-value estimates is positively biased: whichever action happens to have positive estimation error gets selected and its inflated value is bootstrapped into the target. Double DQN decouples action selection (using online `prediction`) from value evaluation (using the periodically frozen `target`), substantially reducing systematic overestimation bias. Option A flips the inequality sign, and Option C reverses the two networks and misstates the motivation.",
      sourceSection: "## Implementing a Deep RL algorithm"
    },
    {
      id: "12-q06",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "RL vs Supervised Learning & Active Data Distribution",
      difficulty: "medium",
      question: "Why does the standard i.i.d. generalisation assumption of supervised learning break down in Reinforcement Learning even before introducing a deep neural network?",
      options: [
        "Because RL models are strictly forbidden from using gradient descent or backpropagation, relying solely on evolutionary search over discrete policy tables.",
        "Because RL environments always provide dense per-step ground-truth labels indicating the exact optimal action $a^*$ at every visited state $S_t$.",
        "Because an RL agent's policy actively alters the distribution of future states and delayed rewards it encounters, creating a non-stationary feedback loop between exploration and learning."
      ],
      answerIndex: 2,
      explanation: "RL is characterised by optimisation, delayed consequences, active exploration, and generalisation: unlike supervised learning on a fixed static dataset with immediate labels, an RL agent chooses actions that determine which states and delayed rewards it sees next. As the policy updates, the induced state-visitation distribution shifts continuously. Options A and B directly contradict how Deep RL works.",
      sourceSection: "## What is Reinforcement Leaning?"
    },
    {
      id: "12-q07",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Why Tabular Q-Learning Fails on Pixel State Spaces",
      difficulty: "medium",
      question: "Why is tabular Q-learning fundamentally intractable for `(4, 84, 84)` pixel observations in a 2-action video-game environment, and what key capability does parameterising $Q_\\theta(s, a)$ with a convolutional Q-network introduce?",
      options: [
        "The number of distinct `(4, 84, 84)` pixel configurations is astronomical and cannot be stored or visited exhaustively; a CNN approximates $Q(s, a)$ compactly and generalises across visually similar states.",
        "Tabular Q-learning cannot represent discrete action spaces of size `2`, whereas a convolutional neural network maps continuous pixel tensors directly into continuous torque commands.",
        "Tabular Q-learning is mathematically unable to satisfy the Bellman optimality equation in finite MDPs, whereas gradient descent on a CNN Q-network is guaranteed to find the global optimum $Q^*$."
      ],
      answerIndex: 0,
      explanation: "Even discretised `(4, 84, 84)` greyscale stacks span an unimaginably vast state space where almost every frame is visited at most once; a lookup table cannot store entries or transfer knowledge between two frames differing by 1 pixel. A convolutional Q-network learns shared spatial features that generalise Q-estimates across similar unseen frames. Option B is false (the environment has `2` discrete actions), and Option C reverses theoretical guarantees (tabular Q-learning converges to $Q^*$ in small finite MDPs, while DQN is an approximation).",
      sourceSection: "## Types of (Deep) RL algorithms"
    },
    {
      id: "12-q08",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Super Mario Bros Preprocessing Wrapper Design",
      difficulty: "medium",
      question: "In a pixel-based Double DQN preprocessing pipeline (`SkipFrame(4)`, `GrayScaleObservation`, `ResizeObservation(84)`, `FrameStack(4)`), which wrapper specifically restores approximate Markovianity by allowing the CNN to infer velocity and motion direction?",
      options: [
        "`FrameStack(4)`, because stacking 4 consecutive skipped frames into `(4, 84, 84)` exposes temporal motion cues absent from any single static frame.",
        "`SkipFrame(4)`, because repeating the chosen action for 4 consecutive frames automatically encodes Mario's horizontal and vertical velocity into the summed scalar reward.",
        "`ResizeObservation(84)` with `/255` scaling, because downsampling to `(84, 84)` blends adjacent pixels into motion-blur trails that reveal the direction of moving enemies."
      ],
      answerIndex: 0,
      explanation: "A single static game frame cannot distinguish whether Mario or an enemy is rising, falling, or moving left vs. right; `FrameStack(4)` concatenates 4 consecutive skipped frames along the channel axis into `(4, 84, 84)` so the CNN can infer velocity and direction, restoring approximate Markovianity. Option B is wrong because `SkipFrame(4)` merely repeats an action for 4 frames and sums rewards to speed up training, without encoding velocity into a single observation. Option C is wrong because `ResizeObservation(84)` spatially downsamples each frame independently without creating temporal motion-blur trails.",
      sourceSection: "## Implementing a Deep RL algorithm"
    },
    {
      id: "12-q09",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Moving-Target Instability Without a Frozen Target Network",
      difficulty: "hard",
      question: "In a Deep Q-Network (DQN) trained with Adam (`lr=2.5e-4`), suppose you remove the frozen `self.target` copy (normally synced from the online network every `sync_every = 1e4` steps) and compute both `td_est` and `td_tgt` from the live `self.prediction` network updated at every step. Why does training frequently oscillate or diverge?",
      options: [
        "Because `SmoothL1Loss` produces zero gradient whenever both `td_est` and `td_tgt` originate from weights inside the same PyTorch `nn.Module`.",
        "Each update pushing $Q_\\theta(S_t, A_t)$ toward its target also shifts $Q_\\theta(S_{t+1}, a')$ for correlated states, causing chasing oscillations.",
        "Because removing `self.target` forces `Adam` to double its effective learning rate from `2.5e-4` to `5.0e-4` across all convolutional kernels."
      ],
      answerIndex: 1,
      explanation: "Because $S_t$ and $S_{t+1}$ are visually almost identical, updating shared CNN weights $\\theta$ to move $Q_\\theta(S_t, A_t)$ toward the bootstrapped target simultaneously moves the target $Q_\\theta(S_{t+1}, a')$ itself. Without holding `self.target` fixed for `1e4` steps, the regression target shifts on every gradient step, causing oscillations or runaway divergence. Options A and C are false.",
      sourceSection: "## Implementing a Deep RL algorithm"
    },
    {
      id: "12-q10",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "SmoothL1Loss (Huber) vs MSELoss in DDQN",
      difficulty: "medium",
      question: "Why does a Double DQN agent typically minimise `nn.SmoothL1Loss()` (Huber loss) between `td_est` and `td_tgt` instead of `nn.MSELoss()`?",
      options: [
        "`SmoothL1Loss` automatically zeroes out the loss on terminal transitions where `done == True`, eliminating the need for `(1 - done.float())`.",
        "`MSELoss` is undefined for negative TD errors `td_est - td_tgt < 0`, whereas `SmoothL1Loss` handles signed errors across all real numbers.",
        "`SmoothL1Loss` behaves quadratically near zero for smooth convergence but linearly for large TD errors, capping gradient magnitudes from outlier rewards or noisy bootstrap spikes."
      ],
      answerIndex: 2,
      explanation: "Under `MSELoss`, the gradient magnitude $|\\frac{\\partial L}{\\partial e}| = 2|e|$ grows unboundedly for large TD errors (e.g., sudden death penalty or noisy bootstrap targets), which can destabilise CNN weights. `SmoothL1Loss` transitions from L2 (smooth, vanishing gradient near $0$) for $|e| < 1$ to L1 (bounded gradient magnitude $\\pm 1$) for $|e| \\ge 1$, preventing exploding updates. Options A and B are false.",
      sourceSection: "## Implementing a Deep RL algorithm"
    },
    {
      id: "12-q11",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Diagnosing Discount Factor & Exploration Collapse",
      difficulty: "hard",
      question: "During two separate ablations of an $\\epsilon$-greedy Double DQN agent (`td_target = r + (1 - done) * gamma * Q_target(...)`): (A) `gamma` is set to `0.0` (with normal $\\epsilon$-decay), and (B) `exploration_rate` is fixed to `0.0` from step `0` (with `gamma = 0.9`). What distinct failure mode occurs in each run?",
      options: [
        "Run (A) becomes myopic, ignoring delayed penalties beyond 1 step; Run (B) exploits random initial Q-values and gets stuck without discovering better trajectories.",
        "Run (A) causes Q-values to diverge to $+\\infty$ because the geometric series fails to converge; Run (B) explores uniformly at random forever and never exploits its learned Q-network.",
        "Run (A) crashes inside `td_target` due to division by zero; Run (B) prevents the replay buffer from storing transitions because `act()` cannot return integer actions when $\\epsilon = 0$."
      ],
      answerIndex: 0,
      explanation: "When $\\gamma = 0$, $L_{\\text{target}} = R_{t+1}$, so the agent ignores all delayed consequences beyond the immediate step (myopic). When $\\epsilon = 0$ from step 0, `act()` always picks $\\arg\\max_a Q_{\\text{prediction}}(s, a)$ from randomly initialised weights, never exploring alternative actions and starving the replay buffer of diverse rewarding transitions. Option B reverses both effects, and Option C is false.",
      sourceSection: "## Implementing a Deep RL algorithm"
    },
    {
      id: "12-q12",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Target Network Sync Frequency Trade-off",
      difficulty: "hard",
      question: "In a Double DQN agent, the frozen target network `self.target` (`requires_grad=False`) is synchronised with `self.prediction` every `sync_every = 1e4` steps. What happens if `sync_every` is set way too small (e.g., `1`) versus way too large (e.g., `1e8`)?",
      options: [
        "`sync_every = 1` slows down credit propagation across episodes without affecting stability, whereas `sync_every = 1e8` causes immediate moving-target divergence on step 100.",
        "`sync_every = 1` removes target stationarity and reintroduces moving-target instability, whereas `sync_every = 1e8` freezes targets at stale initial weights so value improvements propagate extremely slowly.",
        "Both `sync_every = 1` and `sync_every = 1e8` produce identical learning curves because `Adam` updates `self.target` directly via `self.net.parameters()` regardless of `sync_every`."
      ],
      answerIndex: 1,
      explanation: "Syncing every step (`sync_every = 1`) makes `self.target` identical to `self.prediction`, losing the stationary target benefit and risking oscillation/divergence. Conversely, an excessively large `sync_every` (`1e8`) traps `td_target` at stale, nearly random Q-estimates for millions of steps, severely delaying Bellman backup propagation. Option A swaps the two regimes, and Option C is false (`self.target` has `requires_grad=False`).",
      sourceSection: "## Implementing a Deep RL algorithm"
    },
    {
      id: "12-q13",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Online DQN Without Experience Replay: Failure Analysis",
      difficulty: "hard",
      question: "If you remove the Experience Replay buffer from a pixel-based Double DQN agent and instead perform a gradient update on every consecutive transition `(s_t, a_t, r_t, s_{t+1}, done)` online as the agent plays, which combination of failure mechanisms occurs?",
      options: [
        "The Bellman target becomes identically zero because `done` is rarely `True`, and the target network weights diverge because `load_state_dict` cannot run without a deque.",
        "Consecutive frames violate SGD's i.i.d. assumption (causing correlated, biased updates), recent corridors overwrite earlier Q-values, and policy-data feedback loops destabilise training.",
        "Online updates force the DDQN to become strictly on-policy, which guarantees monotonic convergence to the optimal Q-function at the cost of higher GPU memory usage from storing gradients."
      ],
      answerIndex: 1,
      explanation: "Without Experience Replay, consecutive game frames are strongly temporally correlated (violating SGD's i.i.d. assumption), repeated updates on the current corridor cause catastrophic forgetting of earlier level regions, small Q-weight shifts alter the greedy policy and future visited states in a destabilising feedback loop, and each transition is used only once (severe sample inefficiency). Option A is wrong because `done=False` keeps the bootstrapped $\\gamma Q$ term active (not zero) and `load_state_dict` is independent of the replay buffer. Option C is wrong because nonlinear Q-learning with online correlated updates diverges or oscillates rather than converging monotonically.",
      sourceSection: "## Implementing a Deep RL algorithm"
    },
    {
      id: "12-q14",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Wrapper Pipeline & Replay Mini-Batch Shapes",
      difficulty: "medium",
      question: "A raw RGB game frame has shape `(240, 256, 3)` (`H x W x RGB`). For input to a PyTorch `nn.Conv2d` Q-network, the environment is wrapped with `SkipFrame(4)` (repeats each action 4 steps), `GrayScaleObservation` (single-channel greyscale), `ResizeObservation(84)` (resizes spatial dimensions to `84 x 84`), and `FrameStack(4)` (stacks 4 consecutive frames along the channel axis). After sampling a replay batch of `batch_size = 32` transitions, what are the shapes of a single observation `state` and the batched tensor `states`?",
      options: [
        "`state`: `(84, 84, 4)`, `states`: `(32, 84, 84, 4)`",
        "`state`: `(4, 240, 256)`, `states`: `(32, 4, 240, 256)`",
        "`state`: `(4, 84, 84)`, `states`: `(32, 4, 84, 84)`"
      ],
      answerIndex: 2,
      explanation: "`GrayScaleObservation` converts RGB `(240, 256, 3)` to `(1, 240, 256)`, `ResizeObservation(84)` resizes spatial axes to `(84, 84)`, and `FrameStack(4)` stacks 4 skipped frames along the channel axis to produce `(4, 84, 84)` (matching PyTorch's `(C, H, W)` layout). Stacking `32` sampled transitions along `dim=0` yields `(32, 4, 84, 84)`. Option A is channel-last; Option B ignores `ResizeObservation(84)`.",
      sourceSection: "## Implementing a Deep RL algorithm"
    },
    {
      id: "12-q15",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "MarioNet 3-Layer Convolutional Backbone Shape Trace",
      difficulty: "medium",
      question: "In a DQN convolutional backbone, a replay batch `x` of shape `(32, 4, 84, 84)` passes through the layers below (all layers use defaults `padding=0, dilation=1`):\n```python\nnn.Sequential(\n    nn.Conv2d(4, 32, kernel_size=8, stride=4),\n    nn.ReLU(),\n    nn.Conv2d(32, 64, kernel_size=4, stride=2),\n    nn.ReLU(),\n    nn.Conv2d(64, 64, kernel_size=3, stride=1),\n    nn.ReLU()\n)\n```\nWhat are the spatial shapes after Conv1, Conv2, and Conv3 respectively?",
      options: [
        "`(32, 32, 20, 20)` $\\to$ `(32, 64, 9, 9)` $\\to$ `(32, 64, 7, 7)`",
        "`(32, 32, 21, 21)` $\\to$ `(32, 64, 10, 10)` $\\to$ `(32, 64, 8, 8)`",
        "`(32, 32, 20, 20)` $\\to$ `(32, 64, 8, 8)` $\\to$ `(32, 64, 6, 6)`"
      ],
      answerIndex: 0,
      explanation: "Using $H_{\\text{out}} = \\lfloor (H_{\\text{in}} - k)/s \\rfloor + 1$:\n- **Conv1** (`k=8, s=4`): $(84 - 8)/4 + 1 = 76/4 + 1 = 20$ $\\to$ `(32, 32, 20, 20)`.\n- **Conv2** (`k=4, s=2`): $(20 - 4)/2 + 1 = 16/2 + 1 = 9$ $\\to$ `(32, 64, 9, 9)`.\n- **Conv3** (`k=3, s=1`): $(9 - 3)/1 + 1 = 6 + 1 = 7$ $\\to$ `(32, 64, 7, 7)`.\nOption B divides `84 / 4 = 21` (forgetting `- k` and `+ 1`); Option C forgets `+ 1` on Conv2 (`16 / 2 = 8`).",
      sourceSection: "## Implementing a Deep RL algorithm"
    },
    {
      id: "12-q16",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "MarioNet Flatten, Linear Head & Action Indexing Trace",
      difficulty: "medium",
      question: "Given a DQN convolutional backbone output `feat` of shape `(32, 64, 7, 7)` and an integer `action` tensor of shape `(32,)` with values in `{0, 1}`:\n```python\nflat = nn.Flatten()(feat)\nq_all = nn.Linear(512, 2)(F.relu(nn.Linear(3136, 512)(flat)))\ncurrent_Q = q_all[np.arange(0, 32), action]\n```\nWhat are the exact shapes of `flat`, `q_all`, and `current_Q`?",
      options: [
        "`flat`: `(32, 448)`, `q_all`: `(32, 2)`, `current_Q`: `(32, 2)`",
        "`flat`: `(32, 3136)`, `q_all`: `(32, 2)`, `current_Q`: `(32,)`",
        "`flat`: `(32, 3136)`, `q_all`: `(32, 2)`, `current_Q`: `(32, 32)`"
      ],
      answerIndex: 1,
      explanation: "`nn.Flatten()` defaults to `start_dim=1`, collapsing `64 * 7 * 7 = 64 * 49 = 3136` into `(32, 3136)`. The linear head maps `(32, 3136) -> (32, 512) -> (32, 2)`. Finally, advanced indexing `q_all[row_idx, action]` pairs each batch index `i` with `action[i]`, extracting one scalar Q-value per transition to produce `(32,)`. Option A computes `64 * 7 = 448`; Option C assumes outer-product indexing.",
      sourceSection: "## Implementing a Deep RL algorithm"
    },
    {
      id: "12-q17",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Double DQN td_target Tensor Shapes",
      difficulty: "hard",
      question: "In a Double DQN `td_target(reward, next_state, done)` method where `self.net` maps `(B, 4, 84, 84) -> (B, 2)` (`batch_size = 32`, `action_dim = 2`, `next_state`: `(32, 4, 84, 84)`, `reward`: `(32,)`, `done`: `(32,)`):\n```python\nnext_state_Q = self.net(next_state, model='online')\nbest_action  = torch.argmax(next_state_Q, axis=1)\nnext_Q = self.net(next_state, model='target')[np.arange(0, 32), best_action]\ntarget = (reward + (1 - done.float()) * self.gamma * next_Q).float()\n```\nWhat are the shapes of `next_state_Q`, `best_action`, `next_Q`, and `target`?",
      options: [
        "`(32, 2)`, `(32, 1)`, `(32, 2)`, `(32, 2)`",
        "`(32, 2)`, `(2,)`, `(32,)`, `(32,)`",
        "`(32, 2)`, `(32,)`, `(32,)`, `(32,)`"
      ],
      answerIndex: 2,
      explanation: "`next_state_Q` outputs 2 action Q-values per batch item: `(32, 2)`. `torch.argmax(..., axis=1)` reduces the action axis without `keepdim=True`, giving `(32,)`. Advanced indexing `[np.arange(0, 32), best_action]` selects 1 target Q-value per row, yielding `(32,)`. Element-wise arithmetic with `reward` `(32,)` and `done` `(32,)` preserves `(32,)`. Option A assumes `keepdim=True` and misses indexing reduction; Option B reduces along `axis=0` instead of `axis=1`.",
      sourceSection: "## Implementing a Deep RL algorithm"
    },
    {
      id: "12-q18",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Full Single-State Inference Shape Trace in act()",
      difficulty: "medium",
      question: "Inside a DQN agent's greedy action-selection method `act(state)`, a single stacked observation `state` has shape `(4, 84, 84)`. With `padding=0, dilation=1` on all convolutions, what are the exact shapes of `x1`, `x2`, `x3`, `fl`, and the return type of `a`?\n```python\nstate = state.unsqueeze(0)\nx1 = conv1(state)          # Conv2d(4, 32, k=8, s=4)\nx2 = conv2(F.relu(x1))     # Conv2d(32, 64, k=4, s=2)\nx3 = conv3(F.relu(x2))     # Conv2d(64, 64, k=3, s=1)\nfl = flatten(F.relu(x3))   # nn.Flatten()\nq  = fc2(F.relu(fc1(fl)))  # Linear(3136, 512) -> Linear(512, 2)\na  = torch.argmax(q, axis=1).item()\n```",
      options: [
        "`x1`: `(1, 32, 21, 21)`, `x2`: `(1, 64, 10, 10)`, `x3`: `(1, 64, 8, 8)`, `fl`: `(1, 4096)`, `a`: Python `int`",
        "`x1`: `(1, 32, 20, 20)`, `x2`: `(1, 64, 9, 9)`, `x3`: `(1, 64, 7, 7)`, `fl`: `(3136,)`, `a`: `torch.Tensor` of shape `(1,)`",
        "`x1`: `(1, 32, 20, 20)`, `x2`: `(1, 64, 9, 9)`, `x3`: `(1, 64, 7, 7)`, `fl`: `(1, 3136)`, `a`: Python `int`"
      ],
      answerIndex: 2,
      explanation: "`state.unsqueeze(0)` yields `(1, 4, 84, 84)`. Applying $\\lfloor(H - k)/s\\rfloor + 1$: `x1` has $(84 - 8)/4 + 1 = 20 \\to$ `(1, 32, 20, 20)`; `x2` has $(20 - 4)/2 + 1 = 9 \\to$ `(1, 64, 9, 9)`; `x3` has $(9 - 3)/1 + 1 = 7 \\to$ `(1, 64, 7, 7)`. `nn.Flatten()` (`start_dim=1`) preserves the batch axis, giving `(1, 64 * 7 * 7) = (1, 3136)`, and `.item()` converts the `(1,)` argmax tensor to a Python `int`. Option A computes $84/4 = 21$ (forgetting to subtract `k` before dividing). Option B forgets that `nn.Flatten()` keeps `dim=0` and that `.item()` returns a Python scalar `int`, not a tensor.",
      sourceSection: "## Implementing a Deep RL algorithm"
    },
    {
      id: "12-q19",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "MarioNet Conv1 + Conv2 Parameter Count",
      difficulty: "medium",
      question: "How many trainable parameters are in the first two convolutional layers of this DQN backbone combined (both use default `bias=True`, and `ReLU` has 0 parameters)?\n```python\nnn.Conv2d(in_channels=4, out_channels=32, kernel_size=8, stride=4, bias=True)\nnn.Conv2d(in_channels=32, out_channels=64, kernel_size=4, stride=2, bias=True)\n```",
      options: [
        "`41,056`",
        "`40,960`",
        "`34,912`"
      ],
      answerIndex: 0,
      explanation: "Per-layer calculation:\n- **Conv1:** $32 \\times 4 \\times 8 \\times 8 + 32 = 8{,}192 + 32 = 8{,}224$.\n- **Conv2:** $64 \\times 32 \\times 4 \\times 4 + 64 = 32{,}768 + 64 = 32{,}832$.\nTotal $= 8{,}224 + 32{,}832 = 41{,}056$. (Stride never affects parameter count.) Option B omits the `32 + 64 = 96` bias terms (`40,960`); Option C uses `in_channels=1` instead of `4` for Conv1 (`2,080 + 32,832 = 34,912`).",
      sourceSection: "## Implementing a Deep RL algorithm"
    },
    {
      id: "12-q20",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "MarioNet Complete 3-Conv Backbone Parameter Count",
      difficulty: "hard",
      question: "Compute the exact total trainable parameters across all three convolutional layers of this DQN backbone (`bias=True` for all layers; `ReLU` has 0 parameters):\n- `Conv2d(4, 32, kernel_size=8, stride=4)`\n- `Conv2d(32, 64, kernel_size=4, stride=2)`\n- `Conv2d(64, 64, kernel_size=3, stride=1)`",
      options: [
        "`77,824`",
        "`77,984`",
        "`53,408`"
      ],
      answerIndex: 1,
      explanation: "Per-layer breakdown:\n- **Conv1:** $32 \\times 4 \\times 8 \\times 8 + 32 = 8{,}192 + 32 = 8{,}224$.\n- **Conv2:** $64 \\times 32 \\times 4 \\times 4 + 64 = 32{,}768 + 64 = 32{,}832$.\n- **Conv3:** $64 \\times 64 \\times 3 \\times 3 + 64 = 36{,}864 + 64 = 36{,}928$.\nTotal $= 8{,}224 + 32{,}832 + 36{,}928 = 77{,}984$. Option A omits all `32 + 64 + 64 = 160` bias parameters (`77,824`); Option C multiplies by `3` instead of `3 * 3 = 9` in Conv3 (`8,224 + 32,832 + 12,352 = 53,408`).",
      sourceSection: "## Implementing a Deep RL algorithm"
    },
    {
      id: "12-q21",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "MarioNet Linear Head Trainable Parameters (Prediction vs Target)",
      difficulty: "hard",
      question: "In a Double DQN module containing both `self.prediction` (trainable) and `self.target` (`p.requires_grad = False`), each network ends with the linear head below (default `bias=True`; `Flatten` and `ReLU` have 0 parameters):\n```python\nnn.Sequential(nn.Flatten(), nn.Linear(3136, 512), nn.ReLU(), nn.Linear(512, 2))\n```\nHow many **trainable** parameters does the full Double DQN module hold across this linear head?",
      options: [
        "`1,606,656`",
        "`3,214,340`",
        "`1,607,170`"
      ],
      answerIndex: 2,
      explanation: "Only `self.prediction` has `requires_grad=True`:\n- `Linear(3136, 512, bias=True)`: $3{,}136 \\times 512 + 512 = 1{,}605{,}632 + 512 = 1{,}606{,}144$.\n- `Linear(512, 2, bias=True)`: $512 \\times 2 + 2 = 1{,}024 + 2 = 1{,}026$.\nTotal trainable $= 1{,}606{,}144 + 1{,}026 = 1{,}607{,}170$. Option A omits the `512 + 2 = 514` bias terms (`1,606,656`); Option B erroneously counts the frozen `self.target` copy as trainable (`2 * 1,607,170 = 3,214,340`).",
      sourceSection: "## Implementing a Deep RL algorithm"
    },
    {
      id: "12-q22",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "Full DDQN MarioNet Parameter Audit (Trainable vs Frozen)",
      difficulty: "hard",
      question: "A Double DQN module contains `self.prediction` built from `Conv2d(4, 32, k=8, s=4)` $\\to$ `Conv2d(32, 64, k=4, s=2)` $\\to$ `Conv2d(64, 64, k=3, s=1)` (`77,984` convolutional parameters total) followed by `Flatten()` $\\to$ `Linear(3136, 512)` $\\to$ `Linear(512, 2)` (`1,607,170` linear-head parameters total, all `bias=True`), plus a frozen copy `self.target = copy.deepcopy(self.prediction)` with `p.requires_grad = False`. What are the exact **trainable**, **frozen**, and **total stored** parameter counts, and which single layer dominates `self.prediction`?",
      options: [
        "`1,685,154` trainable, `1,685,154` frozen, `3,370,308` total; `nn.Linear(3136, 512)` alone holds ~95.3% (`1,606,144`) due to dense spatial-to-hidden connections.",
        "`3,370,308` trainable, `0` frozen, `3,370,308` total; `Conv2d(64, 64, k=3)` dominates because convolutional filters are replicated across every spatial location.",
        "`1,685,154` trainable, `77,984` frozen, `1,763,138` total; `nn.Linear(512, 2)` dominates because Q-value outputs require full gradient tracking across all action heads."
      ],
      answerIndex: 0,
      explanation: "`self.prediction` holds $77{,}984 + 1{,}607{,}170 = 1{,}685{,}154$ trainable parameters, and `self.target` holds an identical $1{,}685{,}154$ frozen parameters (`requires_grad=False`, synced via `load_state_dict`), for $2 \\times 1{,}685{,}154 = 3{,}370{,}308$ total stored parameters. `nn.Linear(3136, 512)` alone accounts for $3{,}136 \\times 512 + 512 = 1{,}606{,}144$ parameters (~95.3%) because dense connections lack the spatial weight sharing of convolutions. Option B forgets that `self.target` is frozen and wrongly claims `Conv2d` does not share weights across space. Option C freezes only the conv backbone instead of the full target copy, and `nn.Linear(512, 2)` has only $1{,}026$ parameters.",
      sourceSection: "## Implementing a Deep RL algorithm"
    },
    {
      id: "12-q23",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Missing Terminal Mask (1 - done.float()) Bug",
      difficulty: "medium",
      question: "Identify the bug in this DDQN `td_target` implementation:\n```python\n@torch.no_grad()\ndef td_target(self, reward, next_state, done):\n    next_state_Q = self.net(next_state, model='online')\n    best_action = torch.argmax(next_state_Q, axis=1)\n    next_Q = self.net(next_state, model='target')[np.arange(0, self.batch_size), best_action]\n    return (reward + self.gamma * next_Q).float()\n```\nWhat failure does this introduce?",
      options: [
        "Omitting `(1 - done.float())` still bootstraps `gamma * next_Q` on terminal states even though no future rewards can occur, biasing Q-values.",
        "It raises a `TypeError` because `done` is passed as a boolean tensor argument to `td_target` but never referenced inside the return expression.",
        "It selects `best_action` with `model='online'` instead of `model='target'`, which disables Double DQN and reverts the update to biased standard DQN."
      ],
      answerIndex: 0,
      explanation: "On a terminal step (`done == True`), the episode ends and the true return is strictly `reward` with zero future value. Multiplying `self.gamma * next_Q` by `(1 - done.float())` masks out future bootstrapping on terminal transitions; omitting it hallucinates post-terminal value and destabilises learning. Option B is false (unused arguments never crash Python), and Option C is false (online selection + target evaluation IS Double DQN).",
      sourceSection: "## Implementing a Deep RL algorithm"
    },
    {
      id: "12-q24",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Missing @torch.no_grad() and requires_grad=False on Target Network",
      difficulty: "hard",
      question: "In a Double DQN where `self.net` holds both `self.prediction` and `self.target = copy.deepcopy(self.prediction)` as registered submodules, a student forgets BOTH `@torch.no_grad()` on `td_target` AND `p.requires_grad = False` on `self.target`, while initialising `optimizer = Adam(self.net.parameters(), lr=2.5e-4)` and `loss_fn = nn.SmoothL1Loss()`. What happens during `loss = loss_fn(td_est, td_tgt); loss.backward(); optimizer.step()`?",
      options: [
        "`loss.backward()` immediately raises a `RuntimeError` because `nn.SmoothL1Loss` forbids both its prediction and target inputs from having `requires_grad=True`.",
        "Gradients flow through `td_tgt` into `self.target` and Adam updates it every step, breaking target stationarity and wasting autograd memory.",
        "PyTorch skips updating `self.target` because `copy.deepcopy` detaches all cloned tensors from the optimiser's parameter list automatically."
      ],
      answerIndex: 1,
      explanation: "Because `self.target` is a registered submodule of `self.net` with `requires_grad=True` and `td_target` runs inside autograd, `loss.backward()` computes gradients for `self.target` (pushing `td_tgt` toward `td_est`!) and `Adam` updates `self.target` every step, completely destroying the frozen target network and wasting memory. Option A is false (`SmoothL1Loss` differentiates both inputs), and Option C is false (`deepcopy` preserves `requires_grad=True`).",
      sourceSection: "## Implementing a Deep RL algorithm"
    },
    {
      id: "12-q25",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Missing .unsqueeze(0) in act() & nn.Flatten Crash",
      difficulty: "hard",
      question: "A DQN Q-network is defined as:\n```python\nq_net = nn.Sequential(\n    nn.Conv2d(4, 32, kernel_size=8, stride=4), nn.ReLU(),\n    nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),\n    nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),\n    nn.Flatten(),\n    nn.Linear(3136, 512), nn.ReLU(),\n    nn.Linear(512, 2)\n)\n```\nGiven a single unbatched observation `state` of shape `(4, 84, 84)`, a student omits `state = state.unsqueeze(0)` and calls `q_net(state)` directly. What happens at runtime?",
      options: [
        "The first `Conv2d` immediately raises a `RuntimeError` because PyTorch's `nn.Conv2d` strictly rejects 3D `(C, H, W)` tensors without a batch dimension.",
        "It succeeds and returns a 1D tensor of shape `(2,)`, which later crashes `torch.argmax(q, axis=1)` with an `IndexError` on `axis=1`.",
        "The 3D input passes through all three `Conv2d` layers to `(64, 7, 7)`, then `nn.Flatten()` (default `start_dim=1`) yields `(64, 49)`, crashing `nn.Linear(3136, 512)`."
      ],
      answerIndex: 2,
      explanation: "PyTorch's `nn.Conv2d` natively supports unbatched 3D `(C, H, W)` inputs, so all three conv layers succeed and output `(64, 7, 7)`. However, `nn.Flatten()` defaults to `start_dim=1`, treating `64` as the batch axis and flattening `7 x 7` to `49`, producing `(64, 49)` which immediately crashes `nn.Linear(3136, 512)` with a matrix multiplication shape mismatch. Adding `state.unsqueeze(0)` creates `(1, 4, 84, 84)` so `Flatten()` yields `(1, 3136)`. Options A and B misdiagnose where the crash occurs.",
      sourceSection: "## Implementing a Deep RL algorithm"
    },
    {
      id: "12-q26",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Burn-in Guard & Evaluation Exploration Rate Bugs",
      difficulty: "medium",
      question: "What exact failure occurs in each of these two Double DQN snippets (where `act()` uses $\\epsilon$-greedy selection with `self.exploration_rate`)?\n```python\n# Snippet 1: Training loop (batch_size=32, memory starts empty)\nfor step in range(10000):\n    agent.cache(state, next_state, action, reward, done)\n    q, loss = agent.learn()  # immediately calls random.sample(self.memory, 32)\n\n# Snippet 2: Evaluating a trained checkpoint\nagent.load(checkpoint_path)  # restores weights; exploration_rate remains 0.1\naction = agent.act(state)\n```",
      options: [
        "Snippet 1 silently samples with replacement and overfits step 0; Snippet 2 crashes with an `AttributeError` because `exploration_rate` must be deleted before calling `act()`.",
        "Snippet 1 raises `ValueError` on step 0 (`len(memory) < 32`, missing `burnin` guard); Snippet 2 takes random actions 10% of the time unless `exploration_rate = 0` is set.",
        "Snippet 1 causes an infinite loop waiting for `memory` to reach 32 transitions; Snippet 2 freezes the agent in place because `exploration_rate = 0.1` disables greedy `argmax` selection."
      ],
      answerIndex: 1,
      explanation: "In Snippet 1, `random.sample(self.memory, 32)` samples *without* replacement, so calling it on step `0` when `len(self.memory) == 1 < 32` immediately raises `ValueError: Sample larger than population or is negative`; `learn()` must guard with `if self.curr_step < self.burnin: return None, None` (with `burnin >= batch_size`). In Snippet 2, leaving `exploration_rate = 0.1` causes the evaluated agent to act randomly 10% of the time instead of executing its greedy policy (`exploration_rate = 0`). Option A is wrong because `random.sample` never samples with replacement and `act()` reads `exploration_rate` normally. Option C is wrong because `random.sample` raises immediately rather than looping, and `0.1` still selects greedy actions 90% of the time.",
      sourceSection: "## Implementing a Deep RL algorithm"
    },
    {
      id: "12-q27",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Off-Policy Learning & Experience Replay Compatibility",
      difficulty: "medium",
      question: "Why can Q-learning and Double DQN legally train on old transitions stored in an Experience Replay buffer from earlier $\\epsilon$-greedy policies, whereas strictly on-policy algorithms cannot naively do so?",
      options: [
        "Q-learning is off-policy: its Bellman target evaluates $\\max_{a'}$ independently of whichever exploratory policy collected the transition.",
        "Q-learning is strictly on-policy: the replay buffer automatically re-runs the simulator on every sampled transition to match the current neural network weights.",
        "On-policy algorithms cannot store tuples in a Python `deque` because their reward signals are non-scalar tensors that exceed standard replay memory limits."
      ],
      answerIndex: 0,
      explanation: "An off-policy algorithm separates the *behaviour policy* (e.g., older $\\epsilon$-greedy policies that collected transitions in the replay buffer) from the *target policy* being learned (the greedy policy via $\\max_{a'}$). Because the Bellman optimality backup only needs valid environment transitions $(s, a, r, s')$, stale replay data remains unbiased for $Q^*$. Strictly on-policy methods estimate returns under the *current* policy $\\pi$, so reusing stale trajectories biases updates unless corrected. Options B and C are false.",
      sourceSection: "## Types of (Deep) RL algorithms"
    },
    {
      id: "12-q28",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Value-Based vs Policy-Based vs Model-Based RL Families",
      difficulty: "medium",
      question: "How do Value-Based (e.g., DQN), Policy-Based (e.g., Policy Gradients), and Model-Based Deep RL algorithms differ in what they explicitly learn?",
      options: [
        "Value-Based methods learn transition dynamics $p(s' \\mid s, a)$, Policy-Based methods learn Q-tables via Bellman backups, and Model-Based methods learn only scalar rewards.",
        "Value-Based methods learn $Q(s, a)$ and act greedily, Policy-Based methods directly parameterise $\\pi_\\theta(a \\mid s)$, and Model-Based methods learn environment dynamics.",
        "All three families train an identical Q-network with `SmoothL1Loss`, differing only in whether `FrameStack(4)` or `SkipFrame(4)` is placed first in the wrapper pipeline."
      ],
      answerIndex: 1,
      explanation: "Value-Based methods (like DQN) approximate the action-value function $Q_\\theta(s, a)$ and derive an implicit policy via $\\arg\\max_a Q_\\theta(s, a)$. Policy-Based methods directly parameterise and optimise a policy $\\pi_\\theta(a \\mid s)$ (naturally supporting stochastic and continuous actions). Model-Based methods learn a predictive model of environment transitions and rewards $p(s', r \\mid s, a)$ for planning or simulated rollouts. Options A and C misstate the three RL families.",
      sourceSection: "## Types of (Deep) RL algorithms"
    },
    {
      id: "12-q29",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "State-Value V(s) vs Action-Value Q(s, a) in Model-Free Control",
      difficulty: "hard",
      question: "Why does model-free Deep Q-Learning approximate the action-value function $Q(s, a)$ rather than only the state-value function $V(s)$ when selecting optimal actions?",
      options: [
        "Because $V(s)$ is only defined for terminal states where `done == True`, whereas $Q(s, a)$ is defined for non-terminal states throughout an episode.",
        "Because neural networks cannot output a single scalar per state for $V(s)$, whereas outputting a vector of $Q(s, a)$ values is required by `nn.Linear`.",
        "Picking actions from $V^*(s')$ requires knowing transition dynamics $p(s', r \\mid s, a)$, while $Q^*(s, a)$ gives $a^* = \\arg\\max_a Q^*(s, a)$."
      ],
      answerIndex: 2,
      explanation: "To pick the best action using only $V^*$, an agent must perform a 1-step lookahead $\\arg\\max_a \\mathbb{E}[R_{t+1} + \\gamma V^*(S_{t+1}) \\mid S_t=s, A_t=a]$, which requires knowing the environment's transition and reward dynamics $p(s', r \\mid s, a)$. By caching the expected return of every state-action pair in $Q^*(s, a)$, a model-free agent can select the greedy action directly via $\\arg\\max_a Q^*(s, a)$ without a world model. Options A and B are false.",
      sourceSection: "## What is Reinforcement Leaning?"
    },
    {
      id: "12-q30",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Deterministic vs Stochastic Policies in MDPs & Games",
      difficulty: "medium",
      question: "Although every finite, fully observable MDP admits an optimal deterministic policy $a = \\mu^*(s)$, why are stochastic policies $a \\sim \\pi(\\cdot \\mid s)$ still essential in Reinforcement Learning?",
      options: [
        "Stochastic policies enable exploration during learning and can be strictly optimal in partially observable environments (POMDPs) or adversarial games like Poker.",
        "Stochastic policies guarantee zero variance in Monte Carlo return estimates because randomising actions cancels out stochastic environment transition noise.",
        "Deterministic policies cannot be evaluated by the Bellman Expectation equation because $V_\\pi(s)$ requires every action to have non-zero probability $\\pi(a \\mid s) > 0$."
      ],
      answerIndex: 0,
      explanation: "In a fully observable MDP, an optimal deterministic policy always exists, yet stochastic policies remain critical both for exploring uncertain environments (e.g., $\\epsilon$-greedy) and because in POMDPs or competitive imperfect-information games (e.g., Poker or Rock-Paper-Scissors), any predictable deterministic policy can be exploited, making a stochastic policy strictly superior. Option B is false (action stochasticity adds variance rather than cancelling it), and Option C is false (deterministic policies are valid special cases of $\\pi$).",
      sourceSection: "## What is Reinforcement Leaning?"
    },
    {
      id: "12-q31",
      type: "mcq",
      category: "conceptual",
      archetype: "concept_mechanism",
      topic: "Temporal-Difference (TD) Bootstrapping vs Monte Carlo Returns",
      difficulty: "hard",
      question: "How does 1-step Temporal-Difference (TD) learning (as used in DQN) trade off bias, variance, and online applicability compared to Monte Carlo (MC) return estimation?",
      options: [
        "TD updates have zero bias and higher variance than MC because they wait until episode termination before summing all discounted future rewards $G_t$.",
        "MC updates bootstrap from a neural network estimate at every step without needing episodes to end, whereas TD updates require finite-horizon episodic tasks.",
        "TD learns online with lower variance by bootstrapping $R_{t+1} + \\gamma Q(S_{t+1}, a')$, trading bias against unbiased, high-variance MC."
      ],
      answerIndex: 2,
      explanation: "Monte Carlo waits until an episode finishes to observe the full sampled return $G_t$, which is an unbiased estimate of $Q_\\pi(s, a)$ but suffers from high variance (accumulating randomness across the entire trajectory) and cannot learn in continuing non-episodic tasks. 1-step TD bootstraps from the current value estimate $R_{t+1} + \\gamma Q(S_{t+1}, a')$, allowing step-by-step online learning with much lower variance at the cost of initial estimation bias. Options A and B reverse TD and MC.",
      sourceSection: "## What is Reinforcement Leaning?"
    },
    {
      id: "12-q32",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Reward Hypothesis & Reward Hacking Diagnosis",
      difficulty: "medium",
      question: "To speed up training in a platformer game where the true goal is reaching the flag at the end of the level, an engineer adds a large `+10` shaping reward every time the agent collects a respawning coin near the start, with no time penalty. After training, the agent achieves high cumulative reward yet never finishes the level. Why?",
      options: [
        "Because `SmoothL1Loss` clips all rewards above `+1` to zero, making the end-of-level flag reward invisible to the Q-network during backpropagation.",
        "RL strictly maximises discounted return: looping on the respawning coin yields higher return than risking death to reach the flag.",
        "Because adding a shaping reward violates the Markov property of the state tensor `(4, 84, 84)`, preventing `FrameStack(4)` from encoding agent velocity."
      ],
      answerIndex: 1,
      explanation: "Under the Reward Hypothesis, an RL agent has no intrinsic understanding of the designer's intent—it solely maximises expected discounted cumulative reward $G_t$. If a proxy shaping reward allows safe, repeatable high return (reward hacking), the optimal policy for that reward function will exploit the loop rather than complete the intended goal. Option A is false (`SmoothL1Loss` bounds gradient magnitude, not reward values), and Option C is false.",
      sourceSection: "## What is Reinforcement Leaning?"
    },
    {
      id: "12-q33",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Replay Buffer Capacity (maxlen) Trade-off Diagnosis",
      difficulty: "hard",
      question: "In a pixel-based Double DQN trained for 2 million steps, what distinct training pathology arises if the Experience Replay `deque` capacity `maxlen` is set far too small (e.g., `maxlen = 500`) versus far too large (e.g., `maxlen = 5,000,000`)?",
      options: [
        "`maxlen = 500` prevents `Adam` from computing momentum terms across mini-batches, whereas `maxlen = 5,000,000` causes `FrameStack(4)` to overflow GPU VRAM on step 1.",
        "`maxlen = 500` traps the buffer with stale random initial transitions forever, whereas `maxlen = 5,000,000` discards every transition after one gradient step.",
        "`maxlen = 500` only holds recent correlated frames causing catastrophic forgetting of earlier areas, whereas `maxlen = 5,000,000` dilutes new skills with stale early random data."
      ],
      answerIndex: 2,
      explanation: "A tiny replay buffer (`500` transitions) barely spans a few seconds of gameplay, so sampled mini-batches remain strongly correlated and the agent quickly overwrites Q-values for earlier level regions (catastrophic forgetting). Conversely, an excessively huge buffer (`5,000,000`) retains millions of early random-exploration transitions long after the policy improves, diluting fresh late-game experiences and slowing adaptation (besides massive RAM usage). Option B reverses the two regimes, and Option A is false.",
      sourceSection: "## Implementing a Deep RL algorithm"
    },
    {
      id: "12-q34",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "SkipFrame Action-Repeat Horizon & Reaction Trade-off",
      difficulty: "medium",
      question: "A pixel-based DQN wraps the game environment with `SkipFrame(k)` (repeating each chosen action for `k` consecutive frames and summing their rewards). Why does `k = 4` speed up learning effectively, whereas setting `k = 30` causes the agent to repeatedly miss jumps and die?",
      options: [
        "`k = 4` cuts redundant frames and speeds credit propagation with agile control, while `k = 30` locks actions too long for precise timing.",
        "`k = 4` keeps the channel count equal to `FrameStack(4)`, whereas `k = 30` changes the input tensor to `(30, 84, 84)` and crashes `Conv2d(4, 32)` on step 1.",
        "`k = 4` multiplies the discount factor $\\gamma$ by `4` to eliminate bootstrap bias, whereas `k = 30` forces $\\gamma > 1$ so the Bellman equation diverges immediately."
      ],
      answerIndex: 0,
      explanation: "Consecutive raw 60 fps frames change very little, so repeating an action for `k = 4` frames cuts redundant decision steps by $4\\times$ and lets Bellman backups propagate rewards faster across the level without sacrificing timing precision. Setting `k = 30` (~0.5 seconds per decision) commits the agent blindly to one action for half a second, destroying the fine temporal control required to jump over gaps or enemies. Option B confuses `SkipFrame(k)` with `FrameStack(4)`, and Option C is false.",
      sourceSection: "## Implementing a Deep RL algorithm"
    },
    {
      id: "12-q35",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Experience Replay zip(*batch), torch.stack & .squeeze() Trace",
      difficulty: "medium",
      question: "Each cached transition in a replay buffer is a 5-tuple `(state, next_state, action, reward, done)` with shapes `(4, 84, 84)`, `(4, 84, 84)`, `(1,)`, `(1,)`, `(1,)`. During recall of `batch_size = 32` transitions:\n```python\nbatch = random.sample(memory, 32)\nstate, next_state, action, reward, done = map(torch.stack, zip(*batch))\naction_sq = action.squeeze()\n```\nWhat are the shapes of `state`, `action` (before `.squeeze()`), and `action_sq`?",
      options: [
        "`state`: `(32, 4, 84, 84)`, `action`: `(32,)`, `action_sq`: `()` (0D scalar)",
        "`state`: `(32, 4, 84, 84)`, `action`: `(32, 1)`, `action_sq`: `(32,)`",
        "`state`: `(4, 32, 84, 84)`, `action`: `(1, 32)`, `action_sq`: `(32,)`"
      ],
      answerIndex: 1,
      explanation: "`zip(*batch)` groups all 32 items by field. `torch.stack` inserts a new leading batch dimension (`dim=0` by default), so stacking `32` tensors of shape `(4, 84, 84)` produces `state: (32, 4, 84, 84)`, and stacking `32` tensors of shape `(1,)` produces `action: (32, 1)`. Calling `.squeeze()` removes the size-1 trailing dimension to give `action_sq: (32,)` for 1D indexing into `Q(s, a)`. Option A misses the `(1,)` dimension before `.squeeze()`; Option C stacks along `dim=1` instead of `dim=0`.",
      sourceSection: "## Implementing a Deep RL algorithm"
    },
    {
      id: "12-q36",
      type: "mcq",
      category: "code",
      archetype: "shape_trace",
      topic: "Dueling DQN Value & Advantage Stream Shape Trace",
      difficulty: "hard",
      question: "A Dueling DQN replaces a standard linear Q-head with separate state-value ($V$) and action-advantage ($A$) streams for `num_actions = 6`. Given flattened backbone features `feat` of shape `(32, 3136)`:\n```python\nh = F.relu(nn.Linear(3136, 512)(feat))\nV = nn.Linear(512, 1)(h)\nA = nn.Linear(512, 6)(h)\nA_mean = A.mean(dim=1, keepdim=True)\nQ = V + (A - A_mean)\n```\nWhat are the exact shapes of `V`, `A`, `A_mean`, and `Q`?",
      options: [
        "`V`: `(32, 1)`, `A`: `(32, 6)`, `A_mean`: `(32,)`, `Q`: `(32, 32)`",
        "`V`: `(32, 6)`, `A`: `(32, 6)`, `A_mean`: `(1, 6)`, `Q`: `(32, 6)`",
        "`V`: `(32, 1)`, `A`: `(32, 6)`, `A_mean`: `(32, 1)`, `Q`: `(32, 6)`"
      ],
      answerIndex: 2,
      explanation: "`h` has shape `(32, 512)`. `V = Linear(512, 1)(h)` outputs `(32, 1)`, and `A = Linear(512, 6)(h)` outputs `(32, 6)`. Taking `A.mean(dim=1, keepdim=True)` averages over the `6` actions while keeping axis 1, giving `A_mean: (32, 1)`. Broadcasting `(32, 1) + ((32, 6) - (32, 1))` cleanly yields `Q: (32, 6)`. Option A omits `keepdim=True` (which would fail to broadcast `(32, 6) - (32,)`), and Option B averages across the batch (`dim=0`) and misstates `V`'s output size.",
      sourceSection: "## Implementing a Deep RL algorithm"
    },
    {
      id: "12-q37",
      type: "mcq",
      category: "code",
      archetype: "param_count",
      topic: "Dueling Double DQN Linear Head Trainable Parameter Count",
      difficulty: "hard",
      question: "A Double DQN module contains a trainable `self.prediction` network and a frozen copy `self.target` (`p.requires_grad = False`). Each network ends with this Dueling Q-head (`bias=True` for all `Linear` layers; `ReLU` has 0 parameters):\n```python\nshared = nn.Linear(3136, 512, bias=True)\nval    = nn.Linear(512, 1, bias=True)\nadv    = nn.Linear(512, 6, bias=True)\n```\nHow many **trainable** parameters does the full Double DQN module hold across this head?",
      options: [
        "`1,609,735`",
        "`3,219,470`",
        "`1,609,216`"
      ],
      answerIndex: 0,
      explanation: "Only `self.prediction` is trainable (`self.target` has `requires_grad=False`):\n- `shared: Linear(3136, 512, bias=True)`: $3{,}136 \\times 512 + 512 = 1{,}605{,}632 + 512 = 1{,}606{,}144$.\n- `val: Linear(512, 1, bias=True)`: $512 \\times 1 + 1 = 513$.\n- `adv: Linear(512, 6, bias=True)`: $512 \\times 6 + 6 = 3{,}078$.\nTotal trainable $= 1{,}606{,}144 + 513 + 3{,}078 = 1{,}609{,}735$. Option B counts the frozen `self.target` copy as trainable (`2 * 1,609,735 = 3,219,470`); Option C omits all `512 + 1 + 6 = 519` bias terms (`1,609,216`).",
      sourceSection: "## Implementing a Deep RL algorithm"
    },
    {
      id: "12-q38",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Missing optimizer.zero_grad() in DQN Update Function",
      difficulty: "medium",
      question: "In a Double DQN agent's weight-update helper called every `learn_every = 3` steps:\n```python\ndef update_Q_prediction(self, td_est, td_tgt):\n    loss = self.loss_fn(td_est, td_tgt)\n    loss.backward()\n    self.optimizer.step()\n    return loss.item()\n```\nWhat happens during training as `update_Q_prediction` is invoked thousands of times?",
      options: [
        "PyTorch raises a `RuntimeError` on the second call because `loss.backward()` refuses to overwrite non-empty `.grad` buffers without `zero_grad()`.",
        "Gradients accumulate unboundedly across all past mini-batches because `self.optimizer.zero_grad()` is missing, causing erratic updates and Q-value divergence.",
        "The model weights remain completely frozen at initialisation because `self.optimizer.step()` requires `self.optimizer.zero_grad()` to unlock parameter updates."
      ],
      answerIndex: 1,
      explanation: "PyTorch's `.backward()` *adds* newly computed gradients into existing `param.grad` buffers rather than overwriting them. Omitting `self.optimizer.zero_grad()` before `loss.backward()` accumulates every past mini-batch's TD gradient into `param.grad`, producing huge, stale gradient sums that rapidly destabilise Q-values. Option A is false (PyTorch intentionally allows gradient accumulation without raising), and Option C is false (`step()` still updates weights using the corrupted gradients).",
      sourceSection: "## Implementing a Deep RL algorithm"
    },
    {
      id: "12-q39",
      type: "mcq",
      category: "code",
      archetype: "debug_code",
      topic: "Shallow Alias Instead of copy.deepcopy() for Target Network",
      difficulty: "hard",
      question: "While initialising a Double DQN module, a student writes a shallow assignment instead of `copy.deepcopy`:\n```python\nself.prediction = build_conv_qnet(input_dim, output_dim)\nself.target = self.prediction\nfor p in self.target.parameters():\n    p.requires_grad = False\n```\nWhat happens as soon as the agent calls `loss.backward()` on its first learning step?",
      options: [
        "Training succeeds normally with an online Q-network, but `self.target` never syncs because `load_state_dict` cannot copy weights between identical modules.",
        "`self.prediction` stays trainable while only `self.target` is frozen, because Python automatically copies `nn.Module` parameters on attribute assignment.",
        "`self.target` and `self.prediction` alias the exact same object, so the loop freezes `self.prediction` too and `loss.backward()` crashes with `does not require grad`."
      ],
      answerIndex: 2,
      explanation: "In Python, `self.target = self.prediction` binds both attributes to the exact same `nn.Module` instance in memory (no copy is made). Setting `p.requires_grad = False` on `self.target.parameters()` therefore freezes `self.prediction`'s parameters as well! Consequently `td_est` has `requires_grad=False`, and `loss.backward()` immediately raises `RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn`. Using `copy.deepcopy(self.prediction)` creates an independent frozen copy. Options A and B misstate Python reference semantics.",
      sourceSection: "## Implementing a Deep RL algorithm"
    },
    {
      id: "12-q40",
      type: "mcq",
      category: "conceptual",
      archetype: "diagnosis_theory",
      topic: "Double DQN Target Calculation",
      difficulty: "hard",
      question: "In a 2-action Double DQN update with discount factor $\\gamma = 0.9$, a non-terminal transition (`done = False`) yields reward $R_{t+1} = 2.0$. At the next state $S_{t+1}$, the online network outputs $Q_{\\text{pred}}(S_{t+1}) = [4.0,\\; 5.0]$ while the frozen target network outputs $Q_{\\text{target}}(S_{t+1}) = [6.0,\\; 3.0]$. What is the exact Double DQN target $L_{\\text{target}} = R_{t+1} + \\gamma\\, Q_{\\text{target}}(S_{t+1}, \\arg\\max_a Q_{\\text{pred}}(S_{t+1}, a))$?",
      options: [
        "$7.4$",
        "$6.5$",
        "$4.7$"
      ],
      answerIndex: 2,
      explanation: "Double DQN decouples action selection from value evaluation: first select the greedy next action using the online network, $a^* = \\arg\\max_a Q_{\\text{pred}}(S_{t+1}, a) = \\arg\\max([4.0, 5.0]) = 1$. Then evaluate action $a^* = 1$ using the frozen target network: $Q_{\\text{target}}(S_{t+1}, 1) = 3.0$. The TD target is therefore $2.0 + 0.9 \\times 3.0 = 4.7$. Option A ($2.0 + 0.9 \\times 6.0 = 7.4$) computes standard DQN's $\\max_a Q_{\\text{target}}$, which suffers from overestimation bias; Option B ($2.0 + 0.9 \\times 5.0 = 6.5$) mistakenly evaluates the target using $Q_{\\text{pred}}$ instead of $Q_{\\text{target}}$.",
      sourceSection: "## Implementing a Deep RL algorithm"
    }
  ]
});

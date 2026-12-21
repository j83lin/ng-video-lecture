
# nanogpt-lecture

Code created in the [Neural Networks: Zero To Hero](https://karpathy.ai/zero-to-hero.html) video lecture series, specifically on the first lecture on nanoGPT. Publishing here as a Github repo so people can easily hack it, walk through the `git log` history of it, etc.

NOTE: sadly I did not go too much into model initialization in the video lecture, but it is quite important for good performance. The current code will train and work fine, but its convergence is slower because it starts off in a not great spot in the weight space. Please see [nanoGPT model.py](https://github.com/karpathy/nanoGPT/blob/master/model.py) for `# init all weights` comment, and especially how it calls the `_init_weights` function. Even more sadly, the code in this repo is a bit different in how it names and stores the various modules, so it's not possible to directly copy paste this code here. My current plan is to publish a supplementary video lecture and cover these parts, then I will also push the exact code changes to this repo. For now I'm keeping it as is so it is almost exactly what we actually covered in the video.

### Theoretical Foundations & Equations

The lecture builds from `bigram.py` to `gpt.py`, implementing a Pre-LN decoder-only Transformer on TinyShakespeare (`input.txt`).

#### Notation (with default values in `gpt.py`)
| Symbol | Meaning | Value in `gpt.py` |
| :--- | :--- | :--- |
| $`B`$ | Batch size (`batch_size`) | `64` independent character chunks |
| $`T`$ | Context length (`block_size`) | `256` characters |
| $`C`$ | Embedding / residual stream dimension (`n_embd`) | `384` |
| $`H`$, $`d_h`$ | Number of heads (`n_head`) & head size ($`d_h = C/H`$) | `n_head = 6` $`\implies d_h = 64`$ |
| $`L`$ | Number of Transformer blocks (`n_layer`) | `6` |
| $`\lvert V \rvert`$ | Character vocabulary size (`vocab_size`) | `65` unique characters in `input.txt` |

#### 1. Token & Positional Embeddings (`GPTLanguageModel.forward`)
`get_batch` samples random `T`-character slices `xb` and 1-step shifted targets `yb` (shape `(B, T)`). Each token index $`x_{b,t}`$ is mapped to a learned vector, and each position $`t \in \{0, \dots, T-1\}`$ is added to encode order:

```math
X^{(0)}_{b,t} = E_{\text{tok}}[x_{b,t}] + E_{\text{pos}}[t] \in \mathbb{R}^{C}, \qquad E_{\text{tok}} \in \mathbb{R}^{|V| \times C},\; E_{\text{pos}} \in \mathbb{R}^{T \times C}
```

**Example:** `(B, T)` $`\to`$ `(B, T, C)` = `(64, 256, 384)`. If $`E_{\text{tok}}[2] = [0.5, -0.3]`$ and $`E_{\text{pos}}[0] = [0.1, 0.2]`$, then $`X^{(0)}_{0,0} = [0.6, -0.1]`$.

#### 2. Causal Self-Attention (`Head` & `MultiHeadAttention`)
Each `Head` projects $`X \in \mathbb{R}^{B \times T \times C}`$ into queries, keys, and values (without bias):

```math
Q = X W_Q,\quad K = X W_K,\quad V = X W_V \in \mathbb{R}^{B \times T \times d_h}
```

Attention weights measure token-to-token affinity via scaled dot-product. Dividing by $`\sqrt{d_h} = \sqrt{64} = 8`$ keeps variance $`\approx 1`$ so `softmax` does not saturate. A lower-triangular buffer `tril` masks future tokens ($`j \gt i`$) to $`-\infty`$ before softmax:

```math
A = \text{Dropout}\left(\text{softmax}\left(\frac{Q K^\top}{\sqrt{d_h}} + M\right)\right) \in \mathbb{R}^{B \times T \times T}, \qquad M_{ij} = \begin{cases} 0 & i \ge j \\ -\infty & i \lt j \end{cases}
```

Each head outputs $`A V \in \mathbb{R}^{B \times T \times d_h}`$. `MultiHeadAttention` runs $`H=6`$ heads in parallel, concatenates them along the channel axis ($`6 \times 64 = 384`$), and projects back into the residual stream:

```math
\text{MHA}(X) = \text{Dropout}\big(\text{Concat}(\text{head}_1, \dots, \text{head}_H) W_O\big) \in \mathbb{R}^{B \times T \times C}
```

**Example ($`T = 2`$, $`d_h = 2`$):** Given

```math
Q = \begin{bmatrix} 1.0 & 0.0 \\ 0.5 & 1.0 \end{bmatrix}, \quad K = \begin{bmatrix} 1.0 & 0.5 \\ 0.0 & 1.0 \end{bmatrix}, \quad V = \begin{bmatrix} 0.2 & 0.8 \\ 0.6 & 0.4 \end{bmatrix}
```

```math
\frac{QK^\top}{\sqrt{2}} + M \approx \begin{bmatrix} 0.707 & -\infty \\ 0.707 & 0.707 \end{bmatrix} \xrightarrow{\text{row softmax}} A = \begin{bmatrix} 1.0 & 0.0 \\ 0.5 & 0.5 \end{bmatrix} \implies A V = \begin{bmatrix} 0.2 & 0.8 \\ 0.4 & 0.6 \end{bmatrix}
```

Position 1 attends only to itself ($`[0.2, 0.8]`$); position 2 blends both ($`0.5[0.2, 0.8] + 0.5[0.6, 0.4] = [0.4, 0.6]`$).

#### 3. Pre-LN Transformer Block & Feed-Forward Network (`Block` & `FeedFoward`)
In `Block.forward`, `LayerNorm` is applied *before* each sub-layer, and residual connections (`x + ...`) let gradients flow directly back to early layers:

```math
X' = X + \text{MHA}(\text{LN}_1(X)), \qquad X'' = X' + \text{Dropout}\big(W_2 \text{ReLU}(W_1 \text{LN}_2(X') + b_1) + b_2\big)
```

Here `FeedFoward` expands the channel dimension $`4\times`$ ($`384 \to 1536 \to 384`$), giving each token independent per-position computation after attention has mixed information across positions. For example, if $`X = [1.0, -0.5]`$ and `MHA(LN_1(X))` outputs $`[0.2, 0.3]`$, the residual output is $`X' = [1.2, -0.2]`$; inside the MLP, $`\text{ReLU}([-0.4, 0.8]) = [0.0, 0.8]`$.

#### 4. Cross-Entropy Loss & Optimization
After $`L=6`$ blocks and final normalization `ln_f`, `lm_head` maps each position to vocabulary logits:

```math
Z = \text{LN}_f(X^{(L)}) W_{\text{lm}} + b_{\text{lm}} \in \mathbb{R}^{B \times T \times |V|}
```

Flattening to `(B*T, |V|)` = `(16384, 65)`, `F.cross_entropy(logits, targets)` minimizes:

```math
\mathcal{L} = -\frac{1}{BT} \sum_{b=1}^{B} \sum_{t=1}^{T} \log \frac{\exp(Z_{b,t,\, y_{b,t}})}{\sum_{v=1}^{|V|} \exp(Z_{b,t,v})}
```

**Concrete example:** On `input.txt` ($`|V|=65`$), untrained loss is $`-\log(1/65) \approx 4.17`$, and `5000` steps of `AdamW` (`lr=3e-4`) drive validation loss down to $`\approx 1.48`$. Plugging a 4-class logit vector $`z_1 = [0.1, -0.5, 0.2, 1.2]`$ with true target index $`3`$:

```math
e^{z_1} \approx [1.105,\; 0.607,\; 1.221,\; 3.320] \xrightarrow{\text{sum } = 6.253} \hat{y}_1 \approx [0.177,\; 0.097,\; 0.195,\; 0.531], \qquad \mathcal{L}_1 = -\ln(0.531) \approx 0.633
```
### License

MIT

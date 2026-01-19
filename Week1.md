# Day1 

1. 一个transformer block里有什么？

transformer是由重复的block组成的
每个block: attention + MLP + Norm 
我只关心forward inference


2. Q/K/V 到底在算什么

https://medium.com/@funcry/in-depth-understanding-of-attention-mechanism-part-ii-scaled-dot-product-attention-and-its-7743804e610e

```
X: [batch, seq, hidden]
Q/K/V:[batch,  seq, num_heads, head_dim]
```
Q=X@Wq (1个gemm)
K/V同理（一共3个GEMM）
head只是reshape/view (不是新算子）

3. Attention在kernel眼里是什么？
attention其实是memory-heavy kerenel pattern
$Attention(Q,K,V) = softmax(\frac{QK^T}{\sqrt(d_k)})V
```
scores = Q@ K^T
scores = softmax(scores)
out =scores@V
```
$\{softmax}(x_{i})=\frac{exp(x_i)}{\sum_j exp(x_j)}$


## scores = QK^T

Q：[nq, seq]
K: [nk, seq]
如果column维度不一样 -> seq = [input_q_dim,dk]/[input_k_dim, dk]。需要在相同的向量空间。这个gemm的意义：
1. 把input query和key map到相同的向量空间然后做点积，越高的值代表越接近的q/k pair
2. compute attention table

## softmax(scores):
对于attention table的**每一行**，softmax将其map到[0,1]，然后这一行的和为1
- 在比较extreme的值，softmax的gradient接近为0.反向传播时就会很难更新这层权重
- 如果是key的dimension越大，做点积的时候，这个数就会倾向于更大，就会增加这个issue
- 所以加入scaling factor $\sqrt(d_k)$

## scores@V
score/Attention table:
- same # of rows as Q
- #of column = # of rows of keys
- element[i,j]: [0,1]; significance of input query i with key j
- value 和 key的第一个dimension是一样的，一一对应

所以attention：
1.算一个lookup table（Q@K^T, scaled,softmax）
2. 跟value做点积，或者说weighted sum


attention至少2次gemm
softmax是reuction heavy, 分母上要对每一行的exp求和
scores/attention table是一个巨大的中间层，dimension是query的行 x key的行

“Attention is slow because it materializes and reloads a large [Nq, Nk] matrix.
复杂度是O（N^2）(assuming Nq=Nk)

QKV GEMM  →  [Q, K, V in HBM]
      ↓
Q @ Kᵀ GEMM  →  scores (HBM)
      ↓
softmax (read/write scores)
      ↓
scores @ V GEMM  →  out

慢的不是 GEMM，是 scores 这条“中间河流”。

# Day 4 flashattention 为什么快

FlashAttention 快，不是因为算得更少，
而是因为：
它不把 attention score（S×S）写回 HBM。
Flash attention 并不是先算完scores再softmax再乘V
而是一边算，一边softmax，一边乘V
也就是：
streaming attention + tiling
Flash attention的核心：
1. 按照tile处理Q/K
   不算完整的NXN，一次只处理：
   ```
   Q_{block}:[B_r,D]
   K_{block}:[B_c,D]
   ```
   这是triton/kernel友好的粒度
2. Softmax是在线算的(streaming)

```
softmax(x_i) = exp(x_i-max)/sum(exp(x_j-max))
```

- max可以逐块更新
- sum可以逐块累积
- 不需要等全部score
3. 中间结果只存在SRAM
  - 不写到HBM
  - 只写到register，shared mem
 
  - I/O从O(S^2) -> O(S)
   
```
for each Q_tile
  initial running max, sum, output
  for each K_tile
    update partial_scores
    update softmax stats
    update output
```
关键是
- tile size
- SRAM是否能装得下
- 访问pattern是否连续


# Day 5
- transformer inference是一条重复的kernel pipeline
- attention是memory-bound的核心瓶颈
- MLP是compute-bound
- Norm是latency-sensitive

[Input X]
   ↓
LayerNorm            (reduction kernel)
   ↓
QKV Projection       (GEMM, often fused)
   ↓
Attention            (FlashAttention kernel)
   ↓
Residual Add         (elementwise)
   ↓
LayerNorm            (reduction kernel)
   ↓
MLP:
  - Linear 1          (GEMM)
  - Activation        (elementwise)
  - Linear 2          (GEMM, often fused)
   ↓
Residual Add


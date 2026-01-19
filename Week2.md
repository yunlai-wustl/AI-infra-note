# Day 6 Triton execution model

| CUDA          | Triton         |
| ------------- | -------------- |
| thread        | vector lane    |
| warp          | SIMD execution |
| block         | program        |
| grid          | program grid   |
| shared memory | SRAM / shared  |



Triton kernel = 很多“program”并行执行
每个 program 负责一小块（tile）数据。
🔹 Triton 的最小执行单元：program

一个 program ≈ CUDA 里的 thread block

一个 program：
- 处理一个 tile
- 内部是 vectorized 操作
- GPU 上会同时跑 成千上万个 program

Triton里的grid是怎么来的？
pid = tl.program_id(axis=0)


grid = program的集合
program_id决定你处理哪一块数据，你的offset是多少
```
pid_m = tl.program_id(0)
pid_n = tl.program_id(1)
```
等价于：
二维grid，每个program处理一个(m,n) tile

      

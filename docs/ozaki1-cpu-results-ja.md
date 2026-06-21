# Ozaki-I INT8 CPU oracle 初期結果

実行日: 2026-06-21

## 条件

- shape: 16x16x16
- binary64入力: (U-0.5) * exp(phi*N)
- phi: 0, 1, 2, 4
- seed: 1, 2, 3
- slices: 6--10
- beta: 7
- reference: 各binary64積をPythonで計算しmath.fsumで加算
- 指標: ||C_ozaki-C_ref||inf / ||C_ref||inf
- slice GEMM: Python arbitrary integerによるexact INT8 x INT8 oracle

## 各3 seedの最大normwise error

| phi | slices | BM/EF | RN/H |
|---:|---:|---:|---:|
| 0 | 7 | 1.26e-14 | 5.84e-15 |
| 0 | 8 | 2.21e-16 | 1.23e-16 |
| 0 | 9 | 1.23e-16 | 1.23e-16 |
| 1 | 7 | 1.59e-13 | 5.89e-14 |
| 1 | 8 | 1.39e-15 | 4.62e-16 |
| 1 | 9 | 2.15e-16 | 2.15e-16 |
| 2 | 7 | 7.07e-14 | 8.74e-14 |
| 2 | 8 | 7.51e-16 | 3.75e-16 |
| 2 | 9 | 1.88e-16 | 1.88e-16 |
| 4 | 7 | 4.26e-13 | 9.77e-14 |
| 4 | 8 | 5.45e-15 | 2.71e-15 |
| 4 | 9 | 1.48e-16 | 1.48e-16 |

## 読み取り

- narrow exponentのphi=0では8 slicesでFP64級に到達した。
- この小規模試験ではphi=0--4の全seedを安定してFP64級へ置くには9 slicesが必要だった。
- RN/Hは多くの条件でBM/EFよりtruncation errorを減らしたが、phi=2、7 slicesの最大値では悪化した。
  従ってHの無条件採用ではなく、入力分布またはsplit residualに基づくBM/EF fallbackが必要である。
- BMとEF、RNとHのerrorがこのoracleで同一なのは、最終項をmath.fsumで加算して
  reduction orderの差を除いているためである。実機では通常FP64加算とgroupwise加算の差も測る。
- 8から9 slicesへの変更はINT8 GEMM数を36から45へ25%増加させる。
  K=16,384のH reductionは8から10回への増加に留まる。

この結果はアルゴリズム配線の初期確認であり、K3 performanceや大規模Kでの誤差を示すものではない。
完全CSVはexperiments/ozaki1_sweep.pyで再生成できる。

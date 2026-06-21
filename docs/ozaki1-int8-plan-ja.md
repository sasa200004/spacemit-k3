# SpacemiT K3向け Ozaki-I INT8 詳細設計・実験計画

更新日: 2026-06-21

## 1. 推奨する実装

K3の第一実装はOzaki-IのH variantとする。

- 分割: FP64 round-to-nearest-evenによるsigned INT8 slice抽出
- 低精度積: A100 vmadot、INT8 x INT8 -> INT32
- 積の選択: slice index i+j <= S+1の三角領域
- 中間加算: 同じi+jをINT32 accumulator内でgroupwise加算
- 最終加算: X100でINT32 -> FP64、2の冪scale、FP64 reduction

Hが精度上の利益を示さない入力では、bitmask分割 + groupwise accumulationのEFへ切り替えられる。
公開論文でもRN/Hが常に優れるとは保証されず、傾向として同一精度に必要なsliceを1枚減らせる場合がある、
という位置づけである。このためBM、RN、EF、Hを全て同じ入力で比較する。

## 2. アルゴリズム

inner dimensionをK、INT32 accumulatorの有効bit数を31とすると、slice当たりのbit数は

    beta = min(7, floor((31 - ceil(log2 K)) / 2))

である。行ごとのshared scaleをmu_i、列ごとのshared scaleをnu_jとし、

    A ~= diag(mu) * sum_s 2^(-beta*s) A_s
    B ~= sum_t 2^(-beta*t) B_t * diag(nu)

と分割する。A_s、B_tはsigned INT8である。S slicesのfast modeは

    C ~= sum_(s+t<S) diag(mu) A_s B_t diag(nu) 2^(-beta*(s+t))

を計算し、INT8 GEMM数はS(S+1)/2となる。

### BM

shared exponent位置からbeta bitずつtruncationする。高速で予測しやすいが、slice境界で
有効bitを無駄にし、同じSでRNよりtruncation errorが大きくなる場合がある。

### RN

各sliceをround-to-nearest-evenで抽出し、残差を次sliceへ送る。負のcorrection digitも生じる。
BMよりsplit処理は重い。単純RNではsliceごとのscaleが変わり得るためFP64 reductionをまとめにくい。

### EF

BMを維持し、同じg=s+tのA_s B_tをINT32 accumulatorへまとめる。全項のscaleが同一なので、
groupごとに一度だけFP64へ変換できる。

### H

幾何級数の共通scaleを使うRN分割とEFを組み合わせる。K3の主候補。

## 3. INT32 groupwise accumulation境界

同じweightのGEMMを安全にまとめられる最大数rは保守的に

    r = max(1, 2^(31 - 2*beta - ceil(log2 K)))

とする。

| K | beta | r |
|---:|---:|---:|
| 1,024 | 7 | 128 |
| 4,096 | 7 | 32 |
| 16,384 | 7 | 8 |
| 65,536 | 7 | 2 |
| 131,072 | 7 | 1 |
| 262,144 | 6 | 2 |

r=1ではEFのreduction削減効果はない。K blockingを導入するとrは増えるが、block間reductionが増え、
vmadot利用率も変化するため、K全長方式とK block方式を両方測定する。

公開accelerator実装にはnon-power-of-two Kに対するceil(log2 K)計算で
count-trailing-zerosを使用している箇所がある。これは一般のKで正しいceil(log2 K)にはならないため、
K3版ではinteger bit_lengthを使い、K=1000、4095、4097等を境界テストへ含める。

## 4. GEMM数とFP64 reduction数

| S | INT8 GEMM | 通常FP64 reduction | EF/H reduction (K=16,384) | EF/H reduction (K=65,536) |
|---:|---:|---:|---:|---:|
| 6 | 21 | 21 | 6 | 12 |
| 7 | 28 | 28 | 7 | 16 |
| 8 | 36 | 36 | 8 | 20 |
| 9 | 45 | 45 | 10 | 25 |
| 10 | 55 | 55 | 12 | 30 |

HでBMより1 slice減らせれば、9 -> 8 slicesではGEMM数が45 -> 36、slice memoryが8/9へ減る。
さらにK=16,384ならFP64 reductionは45 -> 8となる。

## 5. K3内のprocess構成

同一threadをX100とA100間で移動しない。

    X100 splitter processes
      row/column max exponent
      BM or H slice extraction
      A/B slice packing
              |
              | shared-memory queues
              v
    A100 workers (8 processes)
      output tile ownership
      for g = 0..S-1
        clear INT32 tile
        accumulate A_s B_(g-s), chunked by r
        publish completed INT32 group tile
              |
              v
    X100 reducer processes
      exact INT32 -> FP64 conversion
      row scale * column scale * 2^(-beta*g)
      S-group FP64 accumulation
      alpha*C_ozaki + beta*C_input

A100 workerはslice pairではなくoutput tileを所有する。同じgroupのpairを別coreへ割ると、
INT32 group resultをcore間reduceする必要があり、EFの利点を損なうためである。

## 6. slice layout

Ozaki-Iは各sliceを複数回再利用するため、Ozaki-IIと違って全slice常駐が基本となる。

- A_s: output-row tile優先、8x16 vmadot A panelへpack
- B_s: output-column tile優先、通常のKxNからN-major 8x16 panelへ事前transpose
- slice indexを最外周に置き、同じg内でA/B panelを順次読む
- 128-byte alignment、panel paddingはzero
- K tailは16までzero padding
- M/N tailはscalar/RVV cleanupまたはmask可能性を別測定

slice storageのみのbyte数は

    W_slices = S * (M*K + K*N)

である。これにFP64入力16MK相当、INT32 group tile、FP64 accumulator、packing bufferが加わる。
同じA/Bで複数GEMMを行う場合はsliceを常駐させる。単発GEMMでmemoryが厳しい場合も、
三角領域でslice再利用があるため単純streamingは不利であり、M/N output tilingを優先する。

## 7. 実験段階

### O1: splitter oracle

- BM/Hのsliceを再構成し、FP64入力との差をbit/ULPで測る。
- exponent span、subnormal、signed zero、最大/最小normalを含む。
- row Aとcolumn Bでshared exponentが正しく異なることを確認。
- S=6..12、beta=1..7を全て試す。

現在のPython oracleはslice scaleそのものをbinary64で保持するため、最小subnormalからさらに
2^(-beta)したscaleと、最大finiteを越えるnext-power-of-twoを明示的にrejectする。K3 production版は
scaleをFP64値ではなく符号付き整数のbase-2 exponentとして保持し、この両端を扱う。

### O2: slice GEMM exactness

- 全(s,t) pairをscalar INT64 oracleとbitwise比較。
- K={16,17,31,32,1000,4095,4096,4097,16384,65536,131072}。
- INT32 overflow直前と直後を分ける。
- probeのozaki1_groupwise_distinct_pairsで異なる8 pairのaccumulationを確認。

### O3: BM/RN/EF/H accuracy sweep

入力:

- phi={0,0.5,1,2,4,8}のexponent分布
- normal/uniform
- cancellation、rank-1、identity、Hilbert-like、近似逆行列
- sparse density={1,0.1,0.01}
- subnormalを含むadversarial vector

S=6..12で、次を保存する。

- normwise error、elementwise error、ULP histogram
- split residualの最大/平均bit loss
- GEMM数、FP64 reduction数、working memory
- BMに対してHが同じ精度を1 slice少なく達成する割合

### O4: performance

各phaseを個別timerで測る。

    Ttotal = Trowmax + TsplitA + TsplitB + Tpack
             + S(S+1)/2 * Tgemm
             + Treduce_INT32 + Treduce_FP64 + Tfinal

kernel-only、pack済みGEMM、slice resident、end-to-endを混同しない。
M/N/Kは8から16384まで、squareとrectangularを測る。最低30 warm-up、100 samples、
median/p5/p95、温度とclockを保存する。

### O5: native FP64比較

比較対象:

- X100 scalar FP64
- X100 RVV FP64 GEMM
- A100 RVV FP64 GEMM
- Ozaki-I BM、RN、EF、H

INT8 peakを32.8 TOPSと仮置きした演算部分だけのFP64-equivalent上限は、
S=8で約0.91 TFLOP/s、S=9で約0.73 TFLOP/sである。これはsplit/reduction/memoryを無視した
上限なので、実測ではphase別の差を説明する。

## 8. 合否基準

### Gate I1

- 全slice digitがINT8範囲。
- 全slice GEMMとgroup accumulationがINT32 oracleとbitwise一致。
- non-power-of-two Kでoverflow plannerが正しい。

### Gate I2

- S=8または9で対象入力のFP64級normwise error。
- Hが不利な入力を検出でき、EF/BMへfallback可能。
- groupwiseと非groupwiseの差が理論的rounding範囲内。

### Gate I3

- 8 A100 coresでINT8 GEMMがscale。
- EF/Hが通常reductionよりend-to-endで高速。
- native FP64を上回るM/N/K領域が再現可能なmetadata付きで得られる。

## 9. クラスタ

ノード間でもslice pair分割ではなく、独立batchまたはoutput tile分割を優先する。
各nodeがBM/H split、全pair、FP64 reductionを完結して最終FP64 tileだけ返す。
同じA/Bを全nodeへ常駐させられる場合に最も有効である。slice pairをnodeへ割ると、
巨大なINT32/FP64部分行列のreduction通信が必要になり、10GbEが支配する。

## 10. 実行

CPU oracle:

    python3 -m reference.ozaki1_ref --size 16 --slices 8 --phi 4 --split nearest

accuracy sweep:

    python3 -m experiments.ozaki1_sweep \
      --size 16 --slices 6,7,8,9,10 --phis 0,1,2,4 --seeds 1,2,3 \
      --output results/ozaki1-sweep.csv

K3:

    make k3
    ai ./build/ozaki_ime_probe --repeats 100000000

## 11. 一次資料

- [Ootomo, Ozaki, Yokota, DGEMM on Integer Matrix Multiplication Unit, 2024](https://arxiv.org/abs/2306.11975)
- [Uchino, Ozaki, Imamura, Performance Enhancement of the Ozaki Scheme on Integer Matrix Multiplication Unit, 2025](https://arxiv.org/abs/2409.13313)
- [enp1s0/ozIMMU](https://github.com/enp1s0/ozIMMU)
- [RIKEN-RCCS/accelerator_for_ozIMMU](https://github.com/RIKEN-RCCS/accelerator_for_ozIMMU)

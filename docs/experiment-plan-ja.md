# SpacemiT K3 x Ozaki-II 実装・実験計画

更新日: 2026-06-21

## 1. 判断の要約

K3はOzaki-IIの研究対象として有望です。ただし、その理由は単に60 TOPSだからではありません。
同一SoCで通常のLinuxプロセスとしてX100とA100が共有メモリを扱え、X100に量子化・CRT、
A100に低精度GEMMを分担できる点が本質です。

最初に実装すべきものは完全なDGEMMではなく、A100のvmadot適性を棄却可能な形で測る
8x8x16 probeです。ここが不合格ならOzaki-II全体を最適化しても意味がありません。

優先順位はINT8 Ozaki-II、INT8 Ozaki-I、FP8調査の順です。公開IME仕様ではFP8入力の
accumulatorがFP16であり、FP8 Ozaki-II論文のE4M3入力をFP32へ誤差なくaccumulateする
必要条件を満たしません。未公開のFP32 accumulation modeが見つからない限り、
K3 FP8版は停止判定とします。

## 2. 公開情報から確定したこと

| 項目 | 公開仕様 | Ozaki適性 |
|---|---|---|
| signed INT8 x INT8 | vmadot | あり |
| accumulator | INT32、出力は連続2 vector registers | あり |
| A100 VLEN | 1024 bit | 8x8x16 INT8 tile |
| 整数丸め | 積は整数。overflow前は丸めなし | あり |
| overflow | 仕様にwrap/saturateの明記なし | 実機probe必須 |
| FP8 | vfmadot入力として記載 | あり |
| FP8 accumulator | FP16 | FP8 Ozaki-IIには不足 |
| 任意形状GEMM | 公開exampleは固定4x4x8のみ | 独自blockingが必要 |
| A100起動 | /proc/set_ai_thread、ai/aix利用例あり | 別process化が必要 |

IME文書はproposalとされ、公開exampleの最終commitは2025-11-18です。K3 silicon、
kernel、assemblerが同じ版を実装していることは実機で確認します。

## 3. 60 TOPSの読み替え

公開IMEタイル表では、VLEN=1024で次の演算量になります。

| 入力 | tile | MAC/instruction | ops/instruction |
|---|---:|---:|---:|
| INT4 | 8x8x32 | 2048 | 4096 |
| INT8 | 8x8x16 | 1024 | 2048 |
| INT16 | 8x8x8 | 512 | 1024 |

1 instruction/cycle、2.0 GHz、8 A100 coresと仮定するとINT4は65.536 TOPS、
INT8は32.768 TOPSです。従って公称60 TOPSはINT4値とみるのが自然です。
これは仕様からの推論なので、single-core issue rateと8-process aggregateを実測します。

## 4. Phase 0: IME qualification

probe/ozaki_ime_probe.cは次をCSV形式で出力します。

1. vlenb == 128の確認。X100での誤実行を拒否。
2. lane mapping。A/B packingと8x8出力順をscalar oracleと比較。
3. signed random。負数を含む7回accumulationをbitwise比較。
4. 最大正値のoverflow直前。(-128 * -128) * 16 * 8191を比較。
5. 8192/8193回でwrap32、saturate32、otherを分類。
6. 同一register tileの反復でvmadot命令上限を測定。

### Gate Q0

- buildでき、A100上でillegal instructionを起こさない。
- vlenb=128である。
- lane mapping、signed random、overflow直前が全64 laneでbitwise一致する。

overflow後のwrapは必須条件ではありません。Ozaki kernelはoverflowさせないからです。
ただし挙動がotherなら安全余裕を増し、K blockingごとにINT32を退避します。

INT8 centered residueの最悪値は128なので、dot length kについて次が安全条件です。

    k * 128 * 128 <= INT32_MAX
    k < 2^17

k >= 2^17ではK blockingと、block間のINT64またはmod-p reductionを使います。

## 5. Phase 1: 一つのresidue GEMM

8x8x16 microkernelを次の三層に分けます。

    pack A: row-major 8x16
    pack B: conventional KxN -> N-major 8x16
    vmadot: INT8 x INT8 -> INT32, K block accumulation
    unpack/reduce: INT32 -> residue modulo p (UINT8)

測定を混ぜないことが重要です。

- kernel-only: L1 resident、pack済み、timer内はvmadotのみ
- packed GEMM: pack済みの任意M/N/K
- end-to-end residue: centered modulo変換、pack、GEMM、mod-p reduction
- eight-core: A100 processを8個起動し、output tileを分割

形状は最初にM,N={8,64,256,1024}、K={16,64,256,1024,4096,16384}を測り、
端数形状13x29x37もscalar tailでbitwise比較します。

### Gate Q1

- 全形状・全modulusでscalar INT64 oracleとbitwise一致。
- p=256で+128がINT8 -128へ写ることを確認。
- packing込みとkernel-onlyを別々に報告。
- 8-process aggregateでsingle process比のscaleとLPDDR帯域飽和点を記録。

## 6. Phase 2: Ozaki-II end-to-end

最初はfast scalingだけを実装します。入力行Aと出力列Bごとに2の冪のscaleを選び、
FP64入力を整数化します。各modulusについてcentered INT8 residueを作り、A100へ渡します。

CRTはFP64の単純加算では実装しません。14/15/16 moduliの積はそれぞれ111/118/126 bitであり、
2 limb (128 bit)で扱えます。17 moduli以上は133 bitを越えるので3 limbが必要です。
参照実装はPython arbitrary integer、K3実装は符号付きmulti-limbまたはGarner reconstructionを使います。

    X100 producer                 A100 workers                 X100 consumer
    scale/trunc
    centered residue A/B  ->      packed INT8 GEMM      ->     INT32 mod p
    double buffer                                                incremental CRT
                                                                inverse scaling

同一threadをX100とA100の間でmigrationしません。X100 producer/consumerとA100 workerは
別processとし、共有メモリring、sequence number、release/acquire semanticsで接続します。
VLEN依存のdispatch決定をcore移動前に行わせないことも必要です。

### 精度データセット

- 正規乱数
- 一様乱数
- 符号交互で強いcancellationを持つ行列
- exponent span phi={0,0.25,0.5,0.75,1.0}相当
- sparse density={1,0.1,0.01}
- identity、diagonal、rank-1
- Kが16境界、2^17境界をまたぐ形状

指標はelementwise relative errorだけでなく、zero/cancellationに強い
||C-Cref||inf / ||Cref||inf、ULP histogram、最大absolute errorを保存します。
referenceは小サイズでMPFR、通常サイズでFP64 fsum/long accumulatorを使います。

### 性能モデル

N residue channelsのend-to-end時間を次で分解します。

    T = Tscale + Tquant(N) + N * 2MNK / P_INT8
        + Treduce(N) + T_CRT(N) + Tinverse
    P_equiv_FP64 = 2MNK / T

比較対象はX100 native DGEMM、X100 RVV tuned GEMM、A100 scalar/RVV INT8、
Ozaki-Iです。kernel-only TOPSをnative FP64と直接比較しません。

### Gate Q2

- 14--16 moduliで参照実装とbitwiseな整数再構成一致。
- 対象分布でnative FP64級のnormwise error。
- native FP64より速い領域をM/N/Kの相図として示す。
- 消費電力計測が可能ならGFLOP-equivalent/Jも併記。

## 7. メモリ方針

論文型の全residue保存はK3には重いので、二つのmodeを使います。

- streaming mode: A/B residueを1--2 channelだけ保持。単発GEMM向け。
- resident mode: 同じA/Bを繰り返す場合にN channelを事前量子化して常駐。

出力はINT32のまま保持せず、各channelのGEMM直後にmod-pしてUINT8へ落とします。
CRTまで逐次処理すれば、N枚のINT32出力を同時保持する必要はありません。

## 8. クラスタ方式の再評価

residue channelをノードへ割り当てる方式は実装しやすい一方、最終結果1要素あたり
最低N bytesのresidueをcoordinatorへ送ります。N=16、16384角では約4.29 GBで、
10GbEの線速だけでも3.4秒以上です（protocol/競合を除く）。

推奨順位は次です。

1. 独立GEMM batchをnode単位に割当。通信なしで最もよくscale。
2. output tileをnodeへ割当。各nodeが全residueとCRTを完結し、最終FP64の8 bytes/elementだけ返す。
3. residue channel分割。bring-up、冗長検査、node内memory不足時に限定。

output tile方式はA/Bを各nodeへ常駐させる必要がありますが、通信量はresidue方式の
N bytes/elementから8 bytes/elementへ下がります。さらに後続処理がtrace、norm、reduction、
solver updateならnode内で処理し、行列そのものを返さない構成が最良です。

check residueは計算誤り検出には使えますが、浮動量子化誤差の保証とは別です。
同じIME bugが全channelへ共通に出る可能性もあるため、定期的なX100 scalar spot-checkを併用します。

## 9. 実験結果に必ず保存するメタデータ

- board/RAM、kernel、firmware、compiler/binutils commit
- IME spec/toolchain version
- X100/A100 frequency governor、温度、電力、throttling
- vlenb、process count、CPU配置
- M/N/K、moduliの完全な列、scaling mode、K block
- pack/quant/GEMM/reduce/CRT/inverse各時間
- warm-up回数、試行回数、median/p5/p95
- checksum、bitwise pass/fail、overflow classification

moduli列は論文版で差があるため、個数だけでなく値そのものを結果へ保存します。

# K3 Ozaki laboratory

SpacemiT K3のX100/A100構成でOzaki schemeを評価するための参照実装とIME適性probeです。
現段階の目的はベンチマーク値を先に出すことではなく、A100のvmadotが
Ozaki-IIの誤差ゼロINT8 GEMM原語になるかをbitwiseに判定することです。

## 現在の主対象: Ozaki-I INT8

Ozaki-IIより実装・誤差解析が成熟しているOzaki-Iを先行します。推奨候補は、
round-to-nearest slice分割とgroupwise INT32 accumulationを組み合わせるH variantです。

- 8 slicesではINT8 GEMM 36回。K=16,384ならFP64 reductionは36回から8回へ削減可能。
- Hが常にbitmaskより高精度とは限らないため、BM/RN/EF/Hを同一入力で比較します。
- A100 workerはslice pairでなくoutput tileを所有し、同じ桁重みの積をlocal INT32へまとめます。
- 詳細は[Ozaki-I INT8計画](docs/ozaki1-int8-plan-ja.md)にあります。

## IMEについての結論

- 公開IME仕様のvmadotはsigned INT8入力、INT32 accumulatorを持ちます。
- A100のVLEN=1024ではINT8タイルは8x8x16、1命令は1024 MAC = 2048 opsです。
- 同じ仕様のFP8 vfmadotはFP16 accumulationです。2026年FP8 Ozaki-IIが仮定する
  FP32 accumulationを満たさないため、K3ではまずINT8版を優先します。
- 仕様はINT32 overflow時の挙動を明記していません。probeがwrap/saturate/otherを実測します。
- 公開IME exampleは固定タイルだけで、任意形状の最適化GEMM APIは確認できていません。
  最初の実装は8x8x16を原語とする独自blocked GEMMになります。
- 60 TOPSは公開タイル表と2 GHz x 8 coresから見るとINT4の理論値
  (約65.5 TOPS)と整合します。INT8の同じ上限計算は約32.8 TOPSです。
  これは公開仕様からの推論であり、probeの実測で確定します。

## 内容

- reference/ozaki2_ref.py: 依存なしのOzaki-II/CRT CPU oracle
- reference/ozaki1_ref.py: BM/RN/EF/Hを比較できるOzaki-I INT8 oracle/planner
- experiments/ozaki1_sweep.py: 精度・GEMM数・reduction数のCSV sweep
- probe/ozaki_ime_probe.c: A100 8x8x16 vmadot exactness/overflow/throughput probe
- tests/test_reference.py: CRT、符号付き剰余、FP64級精度、INT32境界のテスト
- docs/experiment-plan-ja.md: 実装段階、合否基準、性能モデル、クラスタ方式
- docs/ozaki1-int8-plan-ja.md: Ozaki-I INT8の主実験計画
- docs/ozaki1-cpu-results-ja.md: 16x16 CPU oracleの初期accuracy sweep結果
- scripts/run_on_k3.sh: K3上でメタデータとsingle/multi-process結果を採取

## ローカル参照テスト

    python3 -m unittest discover -s tests -v
    python3 -m reference.ozaki1_ref --size 8 --slices 8 --phi 4 --split nearest
    python3 -m experiments.ozaki1_sweep --size 8 --slices 7,8,9 --phis 0,4 --seeds 1
    python3 -m reference.ozaki2_ref --size 8 --moduli 14 --seed 1

## K3でのprobe

SpaceMIT IME対応assemblerでビルドし、RVV状態が初期化される前にA100へ移します。
X100とA100はVLENが異なるため、開始後のcore migrationは禁止です。

    make k3
    ai ./build/ozaki_ime_probe --repeats 100000000
    sh scripts/run_on_k3.sh

VLENB=128でなければprobeはexit 77で停止します。assemblerがvmadotを認識しない場合は、
公式IME対応toolchainを指定してmake k3 CC=/path/to/riscv64-unknown-linux-gnu-gccを実行します。

## 一次資料

- [Ozaki Scheme II (2025)](https://arxiv.org/abs/2504.08009)
- [DGEMM on Integer Matrix Multiplication Unit](https://arxiv.org/abs/2306.11975)
- [Ozaki-I INT8 performance enhancement](https://arxiv.org/abs/2409.13313)
- [ozIMMU](https://github.com/enp1s0/ozIMMU)
- [accelerator_for_ozIMMU](https://github.com/RIKEN-RCCS/accelerator_for_ozIMMU)
- [Ozaki-II error analysis (2026)](https://arxiv.org/abs/2602.02549)
- [FP8 Ozaki-II (2026)](https://arxiv.org/abs/2603.10634)
- [SpaceMIT RISC-V IME specification](https://github.com/spacemit-com/riscv-ime-extension-spec)
- [K3 A100 process launcher](https://github.com/brucehoult/k3_ai)

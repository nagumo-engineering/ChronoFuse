# ChronoFuse

実写動画向けの時系列フレーム参照型 **x4 超解像** デスクトップアプリです。  
OpenMMLab の RealBasicVSR を **MMCV 非依存** でローカル推論し、前後フレームを参照して時間的一貫性の高い復元を行います。

## 主な特徴

- **完全ローカル・オフライン動作** — 初回の `setup.bat` 以降、日常起動はネットワーク不要（`start.bat` でオフライン系環境変数を設定）
- **環境汚染なし** — embeddable Python を `runtime/` に隔離配置（`PYTHONNOUSERSITE=1`）
- **RealBasicVSR** — 画像クリーニングのあと BasicVSR で x4。固定スケールは 4 倍
- **チャンク分割＋オーバーラップ結合** — チャンク端の前後 2 フレームを捨てて繋ぎ、VRAM を抑えつつ継ぎ目を緩和
- **キュー処理** — ドラッグ＆ドロップで複数動画を順番に処理
- **エンコード自動選択** — 利用可能なら `h264_nvenc`、不可なら `libx264`
- **音声引き継ぎ** — MP4 にそのまま載せられるコーデックは copy、それ以外は AAC に変換
- **進捗と ETA** — 1 チャンク完了以降、残り時間の目安をステータス／ログに表示
- **実行ログ** — 画面ログと同内容を `logs/chronofuse_YYYYMMDD_HHMMSS.log` に保存

## 動作環境

| 項目 | 要件 |
|------|------|
| OS | Windows 10 / 11（64bit） |
| GPU | NVIDIA（CUDA 必須。`setup.bat` が `torch.cuda.is_available()` を検証） |
| VRAM | **8GB 以上推奨**（GUI の「入力上限解像度」表記に準拠） |
| その他 | 初回セットアップ時にネットワークと `curl.exe` が必要 |

ピン留め依存（`setup.bat`）: Python 3.10.11 embeddable、`torch 2.4.1+cu121`、`torchvision 0.19.1+cu121`、`numpy 1.26.4`、`PySide6 6.7.3`

## セットアップ

1. リポジトリを展開（または clone）する
2. **`setup.bat` を実行**する（初回のみ。ネットワーク必須）

`setup.bat` が行うこと:

- embeddable Python を `runtime/` に取得・展開（SHA256 検証）
- 上記のピン留め wheel を `wheelhouse/` 経由でインストール
- OpenMMLab 公式 RealBasicVSR 150k 重みを `models/` に取得（SHA256 検証）
- `ffmpeg.exe` / `ffprobe.exe` が無い場合、PowerShell で取得して `third_party\ffmpeg\` に配置  
  - 優先: [BtbN/FFmpeg-Builds](https://github.com/BtbN/FFmpeg-Builds) の `ffmpeg-master-latest-win64-gpl.zip`  
  - 失敗時: gyan.dev の `ffmpeg-release-essentials.zip`
- CUDA・チェックポイントキー・ffmpeg の存在を検証し、`runtime\.setup-ok` を書き出す

以降の日常利用ではネットワークは不要です。

## 使い方

1. **`start.bat`** を実行する（`runtime\python.exe -m app.gui`）
2. 動画をウィンドウへドロップ（またはキューへ追加）
3. 必要に応じて設定を選ぶ
4. **実行** を押す（**中止** で停止可）

### 対応拡張子

`app/paths.py` の定義どおり:

`.mp4` `.m4v` `.mov` `.mkv` `.avi` `.wmv` `.flv` `.webm` `.mpg` `.mpeg` `.ts` `.3gp` `.3g2`

（ドロップ案内では代表として mp4 / mov / mkv / avi / 3gp を表示）

### チャンク

| 値 | 意味 |
|----|------|
| `2` / `4`（既定） / `8` | 1 回の推論ウィンドウで採用するフレーム数。端の前後 2 フレームは捨てて結合 |

VRAM が足りないときはチャンクを小さくしてください。

### 入力上限解像度（長辺）

推論前に長辺をこの上限へ縮小します（`0` は縮小なし。偶数・最低 64px の調整のみ）。

| 表示 | 値 | 目安（GUI 表記） |
|------|-----|------------------|
| 720px（標準・VRAM 8GB推奨） | `720`（既定） | 標準 |
| 540px（軽量・高速） | `540` | 軽量 |
| 1080px（高精細・VRAM 12GB以上推奨） | `1080` | 高精細 |
| 制限なし（オリジナル解像度・高VRAM必須） | `0` | 高 VRAM 必須 |

チャンク・解像度の選択は `QSettings`（組織名 / アプリ名: ChronoFuse）に保存されます。

### 出力先・ファイル名

- **元のフォルダ**（既定）または **指定したフォルダ**
- ファイル名: `{元ファイル名}_chronofuse.mp4`  
  同名がある場合は `{元ファイル名}_chronofuse_2.mp4` のように連番

### 実行ログ

実行のたびに `logs/chronofuse_YYYYMMDD_HHMMSS.log` を作成し、画面上のログ（`STATUS:` / `PROGRESS:` / `ERROR:`、ffmpeg 関連メッセージなど）を追記します。失敗時ダイアログにもログパスを表示します。

## 制限事項・注意点

- **リアルタイム変換ではありません。** 品質重視のオフライン推論です。所要時間は解像度・チャンク・フレーム数・GPU に大きく依存します（1 チャンク完了後に残り時間の目安を表示）。
- **CUDA が必須**です。CPU のみでは動作しません。
- 入力上限を上げる・制限なしにするほど VRAM 消費が増えます。OOM 時はチャンクを `2` にするか、上限解像度を下げてください。
- 出力は H.264 の MP4（NVENC または x264、yuv420p）です。

## ライセンス

- **ChronoFuse 本体**（`app/` など）: [MIT License](LICENSE)

### サードパーティ・クレジット

| 構成要素 | ライセンス / 備考 |
|----------|-------------------|
| RealBasicVSR / OpenMMLab MMEditing（`vendor/realbasicvsr/` は推論用ポート、公式重み） | Apache License 2.0 |
| PySide6 | LGPL v3 |
| FFmpeg（`setup.bat` が取得するビルド） | 優先の BtbN `win64-gpl` は **GPL**。フォールバックの gyan.dev essentials も配布ビルドの条件に従う |
| PyTorch / torchvision | BSD 系（各パッケージの LICENSE に準拠） |
| NumPy | BSD |

配布・改変時は、同梱または自動取得する第三者コンポーネントのライセンス条件も確認してください。

## 開発元・お問い合わせ / Author & Contact

- Developer / Operator: 南雲技研 / Nagumo Engineering
- Website: https://nagumo-engineering.com/
- Contact: mail@nagumo-engineering.com

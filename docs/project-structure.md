# 実験の入口と保存先

導入先のプロジェクトルートを基準に、実行したコマンドから設定と出力をたどる。配置が違うときは、実際の相対パスを実験索引（標準は `docs/experiment-index.md`）の該当試行に記す。表に合わせて既存のファイルを移動したり、改名したりしない。登録から報告までの手順は[実験ガイド](experiment-guide.md)にある。

## 推奨する配置

既存の配置を優先する。導入時に空のフォルダーを一式作る必要はない。出力先と作業先は、該当する工程で必要になったときに用意する。

```text
プロジェクトルート/
├── .github/                    Copilot の共通指示と skills/
├── configs/                    学習・評価に渡す設定
├── experiments/                実験ごとの実装と手順
├── models/                     学習したモデル
├── logs/                       学習・評価のログと TensorBoard の記録
├── outputs/<name>/
│   ├── training/               学習時の条件とモデルの記録
│   └── evaluation/             評価結果と各ステップの記録
│       └── episodes/           録画した走行ごとの映像と画像
├── docs/                       実験索引、手順、共有資料
├── .report-work/<番号>/        報告の分析記録、作業用 JSON、確認画像
├── reports/<番号>_<題名>/      提出用の報告書.xlsx
│   └── assets/                 報告書に同梱する GIF がある場合だけ
└── archive/                    実行した PC に別途保管した過去の生データ
```

GIF を同梱するときは、保存先の親フォルダー `reports/` だけを用意する。`build_report.py --bundle` が新しい子フォルダーに Excel と `assets/` をまとめる。Excel 単体なら保存前に子フォルダーまで用意する。

## 標準の学習・評価（配布元リポジトリの例）

`train.py` と `evaluate.py` は `configs/experiment_config.py` で TOML と既定値を読み、コマンドライン引数を反映する。`env_factory.py` が学習用・評価用の環境を作る。保存先の基準は `project_paths.py`、下表の `<name>` は TOML の `name` で決まる。

| 探すもの | 標準の場所 | 確認すること |
| --- | --- | --- |
| 入力設定 | `--config` で指定した TOML（例 `configs/example_experiment.toml`） | ファイル名と `name` は別。学習・評価ごとの設定を確認する。 |
| 学習の記録 | `outputs/<name>/training/training_metadata.json` | `training` に実際の学習量や seed、`versions` に依存関係の版、`artifacts` に保存先がある。 |
| モデル | `models/<name>.zip` | 評価は `evaluation.model_path` や `--model` で別の ZIP を読める。 |
| 評価の記録 | `outputs/<name>/evaluation/evaluation.json`、同じ場所の `evaluation_steps.jsonl` | `episodes` に走行ごとの結果、`aggregate` に集計値、JSONL に各ステップの記録がある。 |
| 走行映像 | `outputs/<name>/evaluation/episodes/` の各走行フォルダー | `evaluation_results.py` が GIF・MP4・PNG を扱う。録画の有無と成否は `episodes[].visualization` で確認する。 |
| ログ | `logs/<name>_train.log`（`official` は `logs/full_train.log`）、`logs/evaluate_<output_prefix>.log`、`logs/tensorboard/<name>/` | 評価の `output_prefix` は既定で `name`。両工程とも `log_file` や `--log-file` でコンソールログの場所が変わる。 |

**実行前に保存先の重複を確認する。** 同じ `name` で再学習するとモデルや学習記録が更新され、前回の TensorBoard イベントが削除される。再評価では `--model` や `--output-prefix` を変えても評価先は同じで、`--no-record-gif` でも既存の `episodes/` が削除される。ログは起動時に上書きされるため、別の `name` でも衝突し得る。

## 別の PC や実験専用の配置で探す

その PC の README、起動スクリプト、保存処理を先に確かめる。配布元リポジトリの第11回の実験では、`experiments/scs_transfer/round11_report.py` が `experiments/scs_transfer/run_round11.py` の結果を下表の場所から読む。右列は条件・試験ごとのフォルダーを基準とする。

| 用途 | 標準の記録 | 第11回の例 |
| --- | --- | --- |
| 入力・実効設定 | 入力 TOML、学習・評価の JSON | `input_profile.toml`（親フォルダーの場合もある）、`roach/<方向>/effective_config.json` |
| 学習結果・最終モデル | `training_metadata.json`、`models/<name>.zip` | `roach/<方向>/training_summary.json`、同じ場所の `final.zip` |
| 評価結果 | `evaluation.json` | `evaluation/<ケース>/result.json`。方向・seed・評価した学習時点を照合する。 |

配布元リポジトリの `.gitignore` は `models/`、`logs/`、`outputs/` の生成物と、`.report-work/`、`reports/`、`archive/` を Git 管理から除外する。別の PC では、手元の Git で追跡中のファイルと除外設定を確かめる。古い絶対パスが残っていたら、手元の相対パスと記録内容・ハッシュを照合する。見つからない資料は「不足」、対応が分からない資料は「未確認」と記す。

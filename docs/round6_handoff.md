# 第6回 MetaDrive実験の記録と引き継ぎ

2026年12月3日実施。第4回の連続行動PPOを基準に、ロールアウト長、ミニバッチ、エポック数、学習率を順に変更し、交差点への進入・通過が改善するかを調べた。**第6回は最終16走行、途中288走行とも進入・通過・ゴール到達が0件だった。** [第4回までの実験履歴](metadrive_ppo_experiment_history.md) · [第5回SACとの比較](../experiments/scs_transfer/README.md)

## 学習条件

第4回と同じSXS（直線・交差点・直線）を使い、操舵とペダルを連続値にした。先読み位置ペナルティの重みは0.6、学習乱数シードは0。道路と初速を組み合わせた4条件ごとに独立して新規学習した。各モデルに600,000遷移を指定し、最後のロールアウトを完了した。表の遷移数・更新数は1モデルあたり。

| 設定 | 並列環境数 | `n_steps` | `batch_size` | `n_epochs` | 学習率 | 学習遷移数 | ロールアウト数 | 勾配更新数 |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| 第4回・保存済み比較元 | 4 | 4,096 | 64 | 10 | 0.0003固定 | 606,208 | 37 | 94,720 |
| 試験A | 32 | 1,024 | 64 | 10 | 0.0003固定 | 622,592 | 19 | 97,280 |
| 試験B | 32 | 1,024 | 256 | 10 | 0.0003固定 | 622,592 | 19 | 24,320 |
| 試験C | 32 | 1,024 | 256 | 5 | 0.0003固定 | 622,592 | 19 | 12,160 |
| 試験D | 32 | 1,024 | 256 | 5 | 0.0003 → 0.00003 | 622,592 | 19 | 12,160 |

候補表の「現行」欄は並列32環境での計算例だった。実際の第4回と試験Aでは、並列数と `n_steps` の両方が変わった。A→Bでは `batch_size`、B→Cでは `n_epochs`、C→Dでは学習率だけを変更した。Dの学習率は初回の更新で0.0003、19回目で0.00003になるよう線形に下げた。第6回の1ロールアウトは32,768遷移で、勾配更新はAが5,120回、Bが1,280回、CとDが640回。 [実験設定](../experiments/scs_transfer/round6_settings.py)

## 評価結果

各セルは発進位置から目標経路に沿った最大前進距離（m）。第6回の16走行では13件が交差点に入る前の道路逸脱で終了し、3件が交差点手前で停止して50秒で時間切れになった。比較元の第4回も4件とも進入前の道路逸脱だった。

| 条件 | 道路と初速 | 旋回開始まで | 第4回 | 試験A | 試験B | 試験C | 試験D |
|---|---|---:|---:|---:|---:|---:|---:|
| A-01 | シード0・左折・0 km/h | 116.3 | 10.21 | 9.14 | 10.70 | 6.58 | 8.29 |
| A-02 | シード0・左折・30 km/h | 116.3 | 13.13 | 8.54 | 9.23 | 6.04（時間切れ） | 6.65（時間切れ） |
| A-03 | シード1・右折・0 km/h | 123.6 | 15.30 | 21.58 | 12.42 | 17.15 | 9.29 |
| A-04 | シード1・右折・30 km/h | 123.6 | 17.82 | 25.54 | 9.48 | 9.25 | 6.79（時間切れ） |

試験Aは右折2条件で第4回より前進した。試験Dでは、学習率固定の試験Cで道路逸脱したA-04が停止・時間切れに変わった。試験AとBは各4件、Cは3件、Dは2件が道路逸脱で終了した。第6回の最終16走行すべてで、走行中に指定車線から外れた。

各モデルで18個の途中チェックポイントと最終モデルを、学習時と同じ道路・初速から決定論的に1走行ずつ評価した。途中の道路逸脱／時間切れは、Aが57／15件、Bが59／13件、Cが52／20件、Dが45／27件だった。最終16走行の再実行では、観測、操作、軌跡、報酬、終了理由が保存結果と一致した。学習は各条件1シードのため、他の乱数や道路で同じ傾向が出るかは未確認。 [比較HTML](../outputs/ppo_round6/report/index.html) · [最終評価CSV](../outputs/ppo_round6/report/comparison.csv)

## 別PCで結果を開く

別PCですでにリポジトリを取得している場合は、そのルートで実行する。

```bash
git fetch origin
git switch experiment/scs-ppo-transfer
git pull --ff-only
python3 -m experiments.scs_transfer.restore_round6
```

初めて取得する場合は次を実行する。

```bash
git clone --branch experiment/scs-ppo-transfer --single-branch https://github.com/SeigoKaji/metadrive_rl.git
cd metadrive_rl
python3 -m experiments.scs_transfer.restore_round6
```

WindowsのPowerShellでは、最後の行を `py -3 -m experiments.scs_transfer.restore_round6` に置き換え、`Invoke-Item .\outputs\ppo_round6\report\index.html` でブラウザーを開く。復元はPythonの標準ライブラリで動く。`outputs/ppo_round6/` と `outputs/scs_transfer_w0p6_continuous/` を同じ `outputs/` 内に置くと、20本のGIF・評価ログ・実効設定の相対リンクが機能する。

`docs/round6_artifacts/` のZIPには、第6回の16モデルと第4回A系列の4モデルの最終モデル、走行の評価結果・ログ、途中評価の集計に使う記録を収録した。途中チェックポイントのモデルZIPは元PCにあり、途中モデルで新しく走行させる場合は該当ZIPを移送するか、別の出力先へ再学習する。

## 保存モデルから作業を続ける

シミュレーターでの評価や学習はWSL/Linuxで行う。実行時はPython 3.12.3、MetaDriveとそのアセットは0.4.3、Stable-Baselines3は2.9.0、Torchは2.13.0、Panda3Dは1.10.16だった。プロジェクトルートの手順に沿って `../metadrive` を配置し、Python 3.12.3の仮想環境を作る。 [環境構築](../README.md#環境構築) · [依存バージョン一覧](../requirements.lock.txt)

```bash
git -C ../metadrive switch --detach 85e5dadc6c7436d324348f6e3d8f8e680c06b4db
.venv/bin/python -m pip install -r requirements.lock.txt
.venv/bin/python -m metadrive.pull_asset
```

- 第6回の最終モデルは `outputs/ppo_round6/trial_A/A-01/final.zip` のように試験・条件の下にある。第4回の4つの比較元モデルは `outputs/scs_transfer_w0p6_continuous/A-01/final.zip` のように配置する。各モデルの `effective_config.json` に実際の設定、`ppo_updates.csv` にロールアウトごとの指標がある。
- 保存された結果からHTMLとCSVを作り直すには次を実行する。学習済みモデルと評価結果を読み込んで照合する。

  ```bash
  .venv/bin/python -B -m experiments.scs_transfer.round6_report --require-complete
  ```

- 試験D・A-04の最終モデルを新しく走行させる例。モデル・実効設定・学習概要を別の出力先にコピーし、保存時と同じ環境設定で評価する。

  ```bash
  mkdir -p outputs/ppo_round6_D_A04_eval/A-04
  cp outputs/ppo_round6/trial_D/A-04/{final.zip,effective_config.json,training_summary.json} \
    outputs/ppo_round6_D_A04_eval/A-04/
  SCS_TRANSFER_PROFILE=outputs/ppo_round6/trial_D/input_profile.toml \
    SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy MPLBACKEND=Agg \
    .venv/bin/python -B -m experiments.scs_transfer.evaluate \
      --output-dir outputs/ppo_round6_D_A04_eval --model A-04
  ```

- 同じ設定で別の一式を学習する場合は、`.venv/bin/python -B -m experiments.scs_transfer.run_round6 --output-root outputs/ppo_round6_repeat` を実行する。学習途中で止まった場合は、同じ出力先を指定すると保存済みロールアウトから再開する。

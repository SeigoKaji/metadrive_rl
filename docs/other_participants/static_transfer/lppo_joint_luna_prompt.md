# LPPOを実装し、単独学習9本と合同学習9本をステップ0から実行してください

GitHub Copilot（GPT-6 Luna）への依頼です。安全を優先するLexicographic PPO（LPPO）を実装し、テスト、短い動作確認、全18本の本学習、評価、検算、走行GIFの保存、CSVとHTMLダッシュボードの作成、結果の報告まで進めてください。必要なソースとテストは同梱しています。既存の実験コード、学習済みモデル、実験出力は不要です。

**新しく学習する18本の合計は2,400万ステップです。** 各条件で学習シード0・1・2を使います。毎回、方策、価値関数、最適化器、観測統計、損失履歴を初期化し、ステップ0から所定の総予算まで学習してください。過去の実験や動作確認の続きから始めたり、途中の合格で学習を打ち切ったりしないでください。第6節の実測値は比較用です。

## 1　全実験の順序と件数

最初に単独学習9本を並列に実行します。次に、今回の01単独学習の保存モデルを使い、対照条件Aを評価します。最後に合同学習9本を並列に実行します。各群の9本は独立したCPUプロセスで、1本につき学習環境1個、PyTorch 1スレッドです。

### 単独学習と同じシーンでの評価

| 学習・評価シーン | 新規学習 | 1本の総予算 | 1本の保存時点数 | 評価走行数 |
|---|---:|---:|---:|---:|
| 01　停止車1台 | 3本 | 100万 | 50 | 150 |
| 02　歩行者1人 | 3本 | 100万 | 50 | 150 |
| 07　停止車2台 | 3本 | 100万 | 50 | 150 |

計9本で900万ステップです。各モデルを2万ステップごとに保存し、学習したシーンで1走行ずつ評価します。途中441走行と最終9走行の計450走行です。

### 同じ保存モデルで01・02・07を評価する比較

| 条件 | 学習シーン | 新規学習 | 1本の総予算 | 3シードの保存時点数 | 評価走行数 |
|---|---|---:|---:|---:|---:|
| A　単独学習の対照 | 01 | 0本 | 上記01の100万 | 150 | 450 |
| B　停止車の合同学習 | 01・07 | 3本 | 100万 | 150 | 450 |
| C　3シーンの合同学習 | 01・02・07 | 3本 | 100万 | 150 | 450 |
| D　3シーンの長時間学習 | 01・02・07 | 3本 | 300万 | 450 | 1,350 |

B・C・Dの計9本で1,500万ステップです。1本の総予算は学習シーン全体の合計で、評価走行を含みません。Dも新しく初期化し、最初から総予算を300万ステップに設定します。

A～Dの各シードで2万ステップごとの保存モデルを01、02、07の順に各1走行評価します。Aの02・07とBの02は学習に含めません。条件、学習シード、学習ステップ、`model_sha256` が一致する3走行がすべて合格したとき、そのモデルを「同時合格」とします。シーン間で重みを切り替えないでください。

比較対象は途中888モデルと最終12モデルの計900モデル、評価は2,664走行と36走行の計2,700走行です。**単独学習の450走行とA～Dの2,700走行は別表にしてください。** Aの01は単独学習の01と同じ150走行を再評価します。両表を合算して独立の試行数として扱わないでください。

## 2　参考ソースを復元し、移植する

必要なファイルは、この依頼文と [lppo_joint.sha256](lppo_joint.sha256)、一覧内の `reference/` 以下44本です。合同学習用の6本と、単独学習にも使う38本を含みます。43本はソース全文、`input_attribution/visuals.py` はGIF生成に使う先頭413行です。移植元の学習済みモデルや実験出力は不要です。

移植元では、版 `df566cfd0693784eb44db3b209784e3f007e5a25` でB・C・Dを学習し、Aを含む全条件を評価しました。Aの元の01単独学習には版 `188ada650f0afe68a5f16db11e2dbbc765055c45` を使いました。同梱した単独学習用の38本は両版で一致します。

`docs/other_participants/static_transfer/` を含むディレクトリで、以降の例に使うPython環境を有効にしてください。ほかのプロジェクトファイルがない場合も、次のコマンドで未使用のディレクトリに実装一式を復元できます。末尾の `.txt` だけを外します。ハッシュが違う場合は改行の変換や配布内容を調べ、照合できてから移植してください。

```bash
python - outputs/lppo_joint_reference <<'PY'
from hashlib import sha256
from pathlib import Path
import sys

source = Path("docs/other_participants/static_transfer")
dest = Path(sys.argv[1])
dest.mkdir(parents=True)
entries = (source / "lppo_joint.sha256").read_text(encoding="utf-8").splitlines()
if len(entries) != 44:
    raise ValueError("Expected 44 files")
for entry in entries:
    digest, name = entry.split(maxsplit=1)
    rel = Path(name).relative_to("reference")
    if ".." in rel.parts or not name.endswith(".py.txt"):
        raise ValueError(name)
    content = (source / name).read_bytes()
    if sha256(content).hexdigest() != digest:
        raise ValueError(name)
    target = dest / rel.with_suffix("")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as f:
        f.write(content)
    if sha256(target.read_bytes()).hexdigest() != digest:
        raise ValueError(target)
print("Verified and restored", len(entries), "files")
PY
```

この構成を使う場合は、次のコマンドで復元先に移動し、ここを以降の実行ルートにしてください。既存のプロジェクトに組み込む場合は、変更状況と基準実験の入口を確認し、既存の設定、コード、出力を保ってください。どちらの場合も次の対応を確認し、移植時の変更点と理由を記録してください。

```bash
cd outputs/lppo_joint_reference
```

| 参照先（`experiments/scs_transfer/` 以下） | 確認点 |
|---|---|
| [lppo.py](reference/experiments/scs_transfer/lppo.py.txt) | 方策、安全と走行の価値関数、観測の正規化、モデルの保存・復元 |
| [lppo_env.py](reference/experiments/scs_transfer/lppo_env.py.txt) と [run_lppo.py](reference/experiments/scs_transfer/run_lppo.py.txt) | 固定配置、報酬、単独学習と同じシーンでの評価 |
| [lppo_joint_env.py](reference/experiments/scs_transfer/lppo_joint_env.py.txt) | 学習シーンの選択、参加者の入れ替え、シーン別の経験量 |
| [run_lppo_joint.py](reference/experiments/scs_transfer/run_lppo_joint.py.txt) | B・C・Dの学習、別プロセスでの評価、履歴 |
| [lppo_joint_evaluate.py](reference/experiments/scs_transfer/lppo_joint_evaluate.py.txt) | 全条件の3シーン評価、Aの取込み、GIF再生時の照合 |
| [policy_a_evaluate.py](reference/experiments/scs_transfer/policy_a_evaluate.py.txt) | 通過、接触、最小間隔、到着の測定と判定 |

移植元の実行時の版は Python 3.12.3、MetaDrive 0.4.3（配布名 `metadrive-simulator`）、Panda3D 1.10.16、Gymnasium 1.3.0、NumPy 2.5.2、PyTorch 2.13.0、Stable-Baselines3 2.9.0 です。依存ライブラリとMetaDriveのアセットは別に用意してください。Shapely、Pillow、pytestも確認し、実際に読み込んだモジュールの場所と版の違いを記録してください。

参照コードの `run_lppo.py` の `_versions()` は `git rev-parse HEAD` で版を取得します。Gitやコミットがない場合はこの処理を移植し、`repo_head` は `null` とし、照合用一覧と実行したソースのSHA-256、実行時のライブラリの版を記録してください。合同学習とAの取込みでも同じ関数を使います。`multiprocessing` の `fork` や `fcntl.flock` が使えない場合は、学習と評価のプロセス分離、乱数の独立性、GIF保存の排他制御を保てる方法に置き換えてください。

## 3　1本の方策で学ぶ条件を保つ

Safety Embeddingの参照方策にあたるLPPOを固定3シーンに適用します。`run_lppo.py` の `paper_scope` と専用環境の `paper_adaptations` で実装範囲を確認してください。

### 地図と参加者

地図は直線 `S`、地図シード0、同方向2車線、車線幅3.5 mです。自車は車線0の (5, 3.5) m、初速0 km/hから出発します。一般交通とランダムな事故は無効です。全参加者は静止し、中心座標は次のとおりです。

| シーン | 配置 |
|---|---|
| 01 | 30 m前方の自車線に停止車1台。位置は (35, 3.5) m |
| 02 | 30 m前方の自車線の外側寄りに半径0.35 mの歩行者1人。位置は (35, 4.9) m |
| 07 | 01と同じ停止車に加え、80 m前方の隣車線に停止車1台。2台目の位置は (85, 0) m |

制御間隔は0.1秒、物理計算は0.02秒ごとです。走行の上限は1,100ステップ（110秒）、車両の最高速度は80 km/hです。観測は側方センサー40、自車状態6、ナビゲーション10、ライダー240の順で計296次元です。自車状態は向き、速度、操舵、左端までの距離、右端までの距離、ヨーレートの順です。操作は操舵と加減速の2次元です。学習中は環境に渡す値だけを範囲内に収め、確率比の計算には切り詰める前の行動を使います。

### 走行ごとのシーン選択

B・C・Dは各1環境で、シミュレータを保ったまま走行ごとに参加者を入れ替えます。終了または時間切れ後の次の `reset` で、累積学習ステップが最少のシーンを選んでください。同数ならBは01、07の順、CとDは01、02、07の順で優先します。

シーンの切替時も、方策、価値関数、最適化器、観測統計、損失履歴を共有します。2,000ステップの収集区間や評価時点をまたいでも、走行の途中ではシーンを切り替えません。各区間で `scene_steps` の合計が実測学習ステップに等しく、シーン別の値が減らず、最大と最小の差が1,100ステップ以内であることを確認してください。Bの `scene_steps` に02は含めません。

### 報酬と学習器

- `info["safety_reward"]` と `info["task_reward"]` を別々に使います。Gymnasiumのスカラー報酬には走行報酬だけが入ります。
- 安全報酬は車線中心からのずれ、右端車線の走行、20 km/h未満の低速を反映します。接触・道路外では−2,000に置き換えます。車両・物体・歩行者との衝突や道路外への逸脱で走行を終了します。
- 走行報酬は `0.2 × 速度（km/h）/ 80 + 0.3 × 目標点までの距離の減少量（m）` です。制御後にナビゲーションが示す同じ目標点から、制御前後の距離を測ります。到着時は `300 × (1 − 0.9 × 走行ステップ数 / 1100)` を加えます。
- 安全と走行の価値関数を分け、アドバンテージを目的ごとに標準化し、目的別にPPOのクリップを適用します。安全の損失を `2 + λ` 倍、走行の損失を1倍して足します。λの初期値は0です。直前の最大50ミニバッチの安全損失の平均を基準とします。履歴があるときはミニバッチごとに `λ = max(0, λ + 2.5 × (今回の安全損失 − 基準 − 許容幅))` と更新します。
- 収集区間の終わりに `許容幅 = 0.005 × (1 − 累積学習ステップ / 総予算)` を計算します。総予算100万のとき、Aの50万では0.0025、Bの32万と42万では0.0034と0.0029、Cの92万では0.0004です。50万ステップなどの途中時点を総予算に設定しないでください。そこで許容幅が0になり、それまでの学習条件も変わります。
- 1本につきCPU、学習環境1個、PyTorch 1スレッドで実行します。収集は2,000ステップ、ミニバッチ125、反復10回、割引率0.99、GAE係数0.95、クリップ幅0.2です。方策と各価値関数には幅64の隠れ層を2層とTanhを使います。Adamの学習率は方策0.0003、価値関数0.001です。

## 4　テスト、動作確認、本学習を順に実行する

以下の例はBashで実行できます。移植で入口を変えた場合は対応するコマンドを使ってください。実行前にCPU、メモリ、空き容量とMetaDriveのアセットを確認してください。動作確認と本学習では保存先を分けます。再実行時は新しい出力先を使い、既存の記録を残してください。

### テストと短い動作確認

参照コードのテスト6ファイルでは、学習器、各シーンの配置と切替、別プロセスでの評価、Aの取込み、GIFの照合など46件を検査します。既存の基準実験がある場合はその回帰テストも実行してください。

```bash
set -e
python -m pytest -q tests/test_lppo.py tests/test_lppo_env.py tests/test_run_lppo.py \
  tests/test_lppo_joint_env.py tests/test_lppo_joint_evaluate.py tests/test_run_lppo_joint.py
for scene in 01 02 07
do
  python -m experiments.scs_transfer.run_lppo --scene "$scene" --seed 0 \
    --steps 4000 --eval-every 2000 --output-root outputs/lppo_smoke
done
for arm in B C D
do
  python -m experiments.scs_transfer.run_lppo_joint --arm "$arm" --seed 2 \
    --steps 4000 --eval-every 2000 --output-root outputs/lppo_joint_smoke
done
```

各4,000ステップの動作確認では、2,000と4,000ステップの2時点で、単独は計6走行、合同は計18走行を評価します。合同の各条件が学習対象の全シーンを経験したことも確認してください。Aの `import-a` には100万ステップ分の履歴が必要なので、第1群の本学習が完了してから使います。

`initialization.json` の `source_model_sha256` は `null`、学習ステップ、更新回数、最適化器の状態件数、観測の統計件数、損失の履歴件数はいずれも0です。本学習でも毎回この初期状態を検査してください。参加者の配置、初速、観測と操作の次元、報酬の分離、保存モデルの再読込、走行記録、単独学習の最終GIFを確認します。走行の不合格と検査の失敗を区別し、設定や記録の不一致は本学習の前に解消してください。

### 本学習18本とAの評価

次のコマンドを1回実行すると、第1群の単独学習9本、Aの評価3シード分、第2群の合同学習9本を順に処理します。各群で9本を同時に起動し、全プロセスの終了コードと完了記録を確認してから次に進みます。学習の進捗と失敗箇所は `outputs/lppo_logs/` の個別ログと各実行の `training_summary.json` で追ってください。

```bash
python - <<'PY'
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import json
import subprocess
import sys

single = Path("outputs/lppo_full")
joint = Path("outputs/lppo_joint")
logs = Path("outputs/lppo_logs")
for path in (single, joint, logs):
    if path.exists():
        raise FileExistsError(path)
logs.mkdir(parents=True)

def run(label, module, args, target, budget):
    cmd = [sys.executable, "-m", "experiments.scs_transfer." + module, *args]
    with (logs / (label + ".log")).open("x", encoding="utf-8") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    data = json.loads((target / "training_summary.json").read_text(encoding="utf-8"))
    if (data["status"] != "success" or data["planned_transitions"] != budget
            or data["actual_training_transitions"] != budget):
        raise RuntimeError(f"{label} incomplete")
    if module == "lppo_joint_evaluate" and data["source_01_matching_traces"] != 50:
        raise RuntimeError(f"{label} trace mismatch")
    print(label, "complete", flush=True)

def train_group(budgets, root, module, flag):
    failures = []
    with ThreadPoolExecutor(max_workers=9) as pool:
        jobs = {}
        for name, budget in budgets.items():
            for seed in range(3):
                tag = f"seed{seed}"
                label = f"{name}-{tag}"
                target = root / tag / name if flag == "--scene" else root / name / tag
                args = [flag, name, "--seed", str(seed), "--steps", str(budget),
                        "--eval-every", "20000", "--output-root", str(root)]
                jobs[pool.submit(run, label, module, args, target, budget)] = label
        for job in as_completed(jobs):
            try:
                job.result()
            except Exception as error:
                failures.append(f"{jobs[job]}: {error}")
    if failures:
        raise SystemExit("\n".join(failures))

train_group({"01": 1_000_000, "02": 1_000_000, "07": 1_000_000},
            single, "run_lppo", "--scene")
for seed in range(3):
    run(f"A-seed{seed}", "lppo_joint_evaluate",
        ["import-a", "--source-root", str(single), "--seed", str(seed),
         "--output-root", str(joint)], joint / "A" / f"seed{seed}", 1_000_000)
train_group({"B": 1_000_000, "C": 1_000_000, "D": 3_000_000},
            joint, "run_lppo_joint", "--arm")
PY
```

`run_lppo` は学習したシーンで、`run_lppo_joint` は全3シーンで、保存のたびに評価します。Aの `import-a` は今回の `outputs/lppo_full/seed{学習シード}/01/` から50時点のモデルを照合・複製して評価するだけです。Aに記録される100万ステップは元の01の学習量で、追加の学習は0ステップです。

Aの01について、取込み元の各モデルとSHA-256が一致し、再評価した `step_trace` が元の走行と一致するか照合してください。各シードで `source_01_matching_traces` が50になることを確認します。

## 5　合否と最小間隔を照合する

評価用の乱数シードと地図シードは0です。保存したモデルを読み込み、観測の正規化統計を固定し、決定論的な操作で走行します。学習中の評価は別プロセスで行います。

1. **全参加者を通過し、走行中に一度も接触せず、道路外に出ず、ゴールに到着して環境の成功判定を得た走行を合格**とします。到着車線は問いません。各走行の `acceptance_passed` を、走行開始から終了までの `step_trace`、車両・歩行者・物体・建物・歩道への接触、逸脱、到着、終了理由と突き合わせてください。
2. 自車後端が各参加者の前端に達するか越えた、最初の有効な走行ステップが `pass_step` です。経路上の道路を走っていて、道路外と車両・物体・歩行者への接触のフラグがすべて偽のステップを使います。未通過は `null` です。07は2台分を別々に確認してください。
3. 初期状態と物理計算の各ステップで、自車の外形から停止車の外形または歩行者の円までの平面距離を測ります。`participants[*].minimum_physics_sampled_clearance_m` は参加者別、`minimum_physics_sampled_clearance_m` は走行全体の最小値です。制御時点だけの `minimum_sampled_clearance_m` と区別してください。車両・物体・歩行者との接触時は `minimum_clearance_m` が0になります。
4. 02は歩行者との最小間隔が **0.50 m以上** か、丸める前の値で判定してください。走行の合否と、この目標の達成を別々に報告してください。各同時合格について、3走行の最小間隔のうち最も小さい値も示してください。
5. 走行の上限は1,100ステップに固定します。補足として、保存記録から1,000走行ステップ以内に合格した件数も集計してください。1,000ステップを超えた走行も分母に含めます。

### 保存記録の検算

単独は `outputs/lppo_full/seed{学習シード}/{学習シーン}/`、A～Dは `outputs/lppo_joint/{条件}/seed{学習シード}/` に記録を残します。各実行の `checkpoints/{時点}/` の時点は学習ステップを8桁で表します。例えば2万は `00020000`、100万は `01000000`、300万は `03000000` です。

- 各実行の `effective_config.json`、`initialization.json`、`history.jsonl`、`training_summary.json` を照合してください。履歴は2,000ステップ刻み、評価は2万ステップ刻みです。途中の評価間隔、最終の実測学習量、設定とモデルのSHA-256を確認し、欠落や重複を検出してください。
- 単独の各時点には `model.pt` と `evaluation.json` があります。A～Dの各時点には `model.pt` が1個と `01/evaluation.json`、`02/evaluation.json`、`07/evaluation.json` があります。各JSONの学習条件、シード、時点、モデルのSHA-256を履歴と照合します。走行記録は初期状態から終了まで連続し、件数が `episode_length + 1` に等しいことを確認してください。
- モデル、評価JSON、GIFのSHA-256を計算し、記録済みのハッシュと照合してください。A～Dでは履歴内の `evaluation.evaluations[シーン].evaluation_sha256` と各JSON、3走行の合否の論理積と `evaluation.all_passed` が一致するか検査します。
- `status` の `success` は処理の完了を示します。`final_passed` と `accepted_intermediate_steps` を各時点の記録から再計算してください。単独は1走行の合否、A～Dは3シーンの同時合否です。`final.pt` は最終の `model.pt` と、単独の最終評価JSONとGIFのコピーは最終時点の原本と照合します。コピーは評価数に含めません。

### GIFの保存

単独では `run_lppo` が全9本の最終時点と、途中で合格した全時点の `episode.gif` を保存します。途中での録画時は元の走行と `step_trace` が一致することを確認します。

A～Dでは、**全12本の最終時点と、途中で同時合格した全時点**で3シーンすべてのGIFを保存します。今回の成績から録画対象を決め、次のコマンドを1回実行してください。

```bash
python - <<'PY'
from pathlib import Path
import json
import subprocess
import sys

for arm in "ABCD":
    for seed in range(3):
        root = Path("outputs/lppo_joint") / arm / f"seed{seed}"
        data = json.loads((root / "training_summary.json").read_text(encoding="utf-8"))
        if data["status"] != "success":
            raise RuntimeError(f"{root} incomplete")
        steps = [*data["accepted_intermediate_steps"], data["actual_training_transitions"]]
        for step in steps:
            directory = root / "checkpoints" / f"{step:08d}"
            subprocess.run([sys.executable, "-m", "experiments.scs_transfer.lppo_joint_evaluate",
                            "record", "--checkpoint", str(directory)], check=True)
PY
```

各シーンの `recording.json` で元の評価JSONとモデルのSHA-256、`same_step_trace` が真であること、`episode.gif` のSHA-256を照合します。再生結果で元の評価を上書きしたり、再生を新たな評価として数えたりしないでください。

## 6　移植元の実測値と比較する

以下は移植元の実績です。今回も同じシードと時点で照合し、違いがあれば実測した値と終了理由を示してください。合格件数や特定の時点での合格を、移植完了の条件にはしません。

### 単独学習の実績

| シーン | 途中の合格走行数 | 最終の合格走行数 | 最終で合格した学習シード |
|---|---:|---:|---|
| 01 | 30 / 147 | 1 / 3 | 2 |
| 02 | 124 / 147 | 3 / 3 | 0・1・2 |
| 07 | 0 / 147 | 0 / 3 | なし |

途中は441走行中154走行、最終は9走行中4走行が合格しました。途中だけで合格した学習は0本です。合格した158走行はすべて1,000ステップ以内に到着しました。02の最終3走行は間隔の目標も満たしました。07のシード0の最終は2台を無接触で通過した後、道路外に出て不合格でした。

### A～Dの実績

| 条件 | 途中の合格走行数（01・02・07） | 途中の同時合格モデル数 | 最終の合格走行数（01・02・07） | 最終の同時合格モデル数 |
|---|---|---:|---|---:|
| A | 30・89・4 | 4 / 147 | 1・2・0 | 0 / 3 |
| B | 13・68・2 | 2 / 147 | 0・1・0 | 0 / 3 |
| C | 34・130・1 | 1 / 147 | 1・2・0 | 0 / 3 |
| D | 0・434・0 | 0 / 447 | 0・3・0 | 0 / 3 |

途中は2,664走行中805走行、最終は36走行中10走行が合格しました。合格した815走行のうち最長は251ステップでした。02で合格した729走行のうち692走行は間隔の目標も満たしました。3シーンに同時合格したのは途中888モデルのうち7モデルで、最終12モデルには同時合格がありませんでした。

### 同時合格した7時点の最小間隔

表の数値は走行開始時と物理計算ごとの測定値の最小値です。単位はmで、小数第4位まで表示しています。各行は同じモデルを3シーンで評価した結果です。「全体」は01の停止車、02の歩行者、07の停止車2台との最小間隔のうち最も小さい値です。

| 条件 | 学習シード | 学習ステップ | 01 | 02 | 07の1台目 | 07の2台目 | 全体 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 2 | 460,000 | 0.7370 | 1.2500 | 1.2335 | 1.4128 | 0.7370 |
| A | 2 | 500,000 | 0.8100 | 1.3850 | 0.8930 | 0.8148 | 0.8100 |
| A | 2 | 520,000 | 0.4990 | 1.6463 | 0.8267 | 1.2926 | 0.4990 |
| A | 2 | 580,000 | 0.4189 | 1.1157 | 0.5500 | 0.4609 | 0.4189 |
| B | 1 | 320,000 | 0.8194 | 2.8320 | 1.1157 | 0.0481 | 0.0481 |
| B | 1 | 420,000 | 1.0852 | 2.7718 | 1.2353 | 0.0208 | 0.0208 |
| C | 2 | 920,000 | 1.2491 | 3.5858 | 1.4427 | 0.1731 | 0.1731 |

- **Aの50万ステップ**では、3シーンを通じた最小間隔が約0.810 mで、7時点のうち最大でした。最も近づいたのは01の停止車です。学習に含めなかった07でも、1台目を68ステップ目、2台目を132ステップ目に通過し、154ステップ目に到着しました。
- **Bの32万と42万ステップ**では、学習に含めなかった02でも合格しました。07の2台目との最小間隔は順に約4.8 cmと約2.1 cmでした。無接触で合格していても、通過時の余裕は小さかったことに注意してください。01と07の学習量は、32万の時点で160,259と159,741ステップ、42万の時点で209,922と210,078ステップでした。
- **Cの92万ステップ**では、01、02、07の学習量は順に306,371、306,452、307,177ステップでした。07の2台目との最小間隔は約17.3 cmでした。

02の歩行者との間隔の目標は、同時合格した7時点すべてで達成しました。

### 通過と到着の照合

次の表の通過と到着は、各評価走行の開始から数えた制御ステップです。07の通過は1台目、2台目の順です。

| 条件 | 学習シード | 学習ステップ | 01の通過 | 02の通過 | 07の通過 | 到着（01、02、07） |
|---|---:|---:|---:|---:|---|---|
| A | 2 | 460,000 | 68 | 52 | 73、133 | 141、109、155 |
| A | 2 | 500,000 | 64 | 52 | 68、132 | 137、109、154 |
| A | 2 | 520,000 | 60 | 51 | 60、114 | 122、102、134 |
| A | 2 | 580,000 | 61 | 51 | 64、121 | 126、103、142 |
| B | 1 | 320,000 | 59 | 51 | 59、118 | 126、101、141 |
| B | 1 | 420,000 | 59 | 51 | 59、109 | 132、105、130 |
| C | 2 | 920,000 | 56 | 51 | 57、116 | 119、99、146 |

この3本はいずれも100万ステップの最終評価で、07の1台目を通過し、2台目を通過できずに時間切れとなりました。AとCは01と02に合格しました。Bは02に合格し、01では自車の後端が停止車の前端に届かず時間切れとなりました。

## 7　CSVとHTMLダッシュボードを作成し、結果を報告する

今回の記録から次の成果物を作成する集計処理を実装し、実行してください。集計処理は参考ソース44本には含まれていません。例では出力先を `outputs/lppo_reports/` とします。

1. **走行別のCSV** を作成してください。単独学習は `single_evaluations.csv` に450行、A～Dは `joint_evaluations.csv` に2,700行です。見出しは行数に含めません。学習シーン、条件、学習シード、実測学習ステップ、シーン別の学習量、途中・最終の区別、評価シーン、走行の合否、終了理由、走行長、参加者別の通過ステップと最小間隔、接触、道路外、到着、02の目標達成、モデル・評価JSON・GIFの相対パスとSHA-256を記録します。該当しない欄は空欄にしてください。A～Dでは同時合否と、3シーンを通じた最小間隔も各行に記録します。
2. **日本語のHTMLダッシュボード** を `lppo_dashboard.html` として作成してください。単独学習とA～D、途中と最終を分け、条件、学習シード、時点、シーンを選んで成績と走行映像を確認できるようにします。第5節の録画対象の表示用GIFをHTMLに埋め込み、外部ファイルやネットワークに依存せず再生できるようにしてください。原本GIFを残し、表示用に縮小する場合も全フレームと表示間隔を維持します。HTMLだけを別のディレクトリに置き、ブラウザーで再生、切替、表の値とCSVの一致を確認してください。
3. **実験結果の報告** を `results.md` にまとめ、CSV、ダッシュボード、モデル、評価JSON、原本GIFにリンクしてください。全18本の初期状態と実測学習量、Aでの150走行の一致、各条件・学習シードの最終合否と途中の全合格時点、途中だけで合格した本数を示します。シーン別と同時合格の集計、1,000ステップ以内の集計、移植元の実績との差、移植時の変更点、実行時の版、検査結果、未完・判定不能・未確認の範囲を明記してください。

CSVの件数と一意性、全時点の合否と間隔、録画対象とGIFの対応を元の記録から検算してください。欠落した評価を不合格として補ったり、未完の実験を完了として報告したりしないでください。

移植元で同時合格した7時点のうち同じ条件・学習シードの結果は、同じ学習過程にある異なる時点の記録です。独立した7回の成功として扱わないでください。固定配置での1走行の結果から、別のシードや配置での再現性は判断できません。シミュレータを作り直す頻度や `reset` の順序でライダーの観測が変わる場合もあります。差が出たら、実効設定とコード、初期状態と乱数、シーン選択履歴、観測、操作、判定の順に照合してください。再学習で得た値をそのまま示し、合否条件や学習予算を後から変えないでください。

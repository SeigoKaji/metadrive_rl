# MetaDrive の実験記録と報告

- 実験の追加・計画・記録・索引更新には [experiment-management](skills/experiment-management/SKILL.md) を使う。学習・評価を依頼された場合も実行前後に記録する。導入先の実際の配置と既存の索引を優先し、[推奨配置](../docs/project-structure.md)は参考にする。[標準の手順](../docs/experiment-guide.md)では `docs/experiment-index.md` に1試行につき1行を使い、予定を残して同じ行に実績を追記する。
- Excel 報告書は `experiment-report`、日本語の執筆・推敲は `writing-technical-japanese`、再現用ファイルの選定・コピーは依頼された範囲で `experiment-delivery` を使う。ログや分析記録は納品物に含めない。
- 同じ `name` で実行すると既存の出力が更新される。計画・記録・報告・納品のために学習・評価を実行しない。元資料を移動・変更しない。外部に送信しない。
- スキルに示したパスは案件に合わせる。新規報告では `.report-work/` と `reports/` の両方で未使用の案件番号を選び、作業先を `.report-work/<番号>/`、報告先を `reports/<番号>_<題名>/` とする。既存案件は従来の作業先を使う。分析記録、報告用の `plan.json`、納品用の `delivery.json` は案件ごとに同じ作業先に置く。
- 別の PC では索引の相対パスから実ファイルを確認する。実行条件は手元の記録で確認する。標準の学習・評価 JSON では `config_source.sha256` とモデルの SHA-256 をそれぞれ照合する。資料の不足や版の不一致は明記し、同名の現行 TOML や別試行の値で補わない。

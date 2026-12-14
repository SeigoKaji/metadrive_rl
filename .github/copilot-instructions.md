# MetaDrive の実験記録と報告

- 実験の追加・計画・記録・索引更新には [experiment-management](skills/experiment-management/SKILL.md) を使う。学習・評価を依頼された場合も実行前後に記録する。[既存の配置](../docs/project-structure.md)を守り、[実験の手順](../docs/experiment-guide.md)に沿って索引（標準は `docs/experiment-index.md`）に計画と実績を分けて記す。
- Excel 報告書は `experiment-report`、日本語の執筆・推敲は `writing-technical-japanese`、再現用ファイルの選定・コピーは依頼された範囲で `experiment-delivery` を使う。ログや分析記録は納品物に含めない。
- 同じ `name` で実行すると既存の出力が更新される。計画・記録・報告・納品のために学習・評価を実行しない。元資料を移動・変更しない。外部に送信しない。
- スキルに示したパスは案件に合わせる。分析記録、報告用の `plan.json`、納品用の `delivery.json` は同じ `.report-work/<番号>/` に置く。報告書には未使用の `reports/<番号>_<題名>/` を使う。
- 別の PC では索引の相対パスから実ファイルを確認する。実行条件は手元の記録で確認する。標準の学習・評価 JSON では `config_source.sha256` とモデルの SHA-256 をそれぞれ照合する。資料の不足や版の不一致は明記し、同名の現行 TOML や別試行の値で補わない。

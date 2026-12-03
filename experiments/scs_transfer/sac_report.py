"""Build the offline SAC and PPO comparison for the four SXS conditions."""

from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import hashlib
import json
import math
from pathlib import Path
from urllib.parse import quote

from input_attribution.reporting import _write_text

from .compare_actions import CASE_METRICS, EXPECTED_SPACES, _gif_asset, _stage_gif
from .compare_weights import CONDITION_KEYS, _different_fields, _stop_caption, _trace
from .report import CSS, REASONS, escaped, fmt, local_path, paragraph, section, table
from .report_assets import PROJECT, evaluation_results, expected_cases, read_csv, read_json, write_csv


BASELINE = PROJECT / "outputs/scs_transfer_w0p6_continuous"
OUTPUT = PROJECT / "outputs/sac_sxs_a_w0p6"
PAGE = "a_sac_vs_ppo.html"
CSV = "a_sac_vs_ppo.csv"
MEDIA = "report/a_sac_vs_ppo_media/ppo"
CONDITIONS = {
    case: condition for case, condition in expected_cases().items()
    if condition["experiment_id"].startswith("A-")
}
MODES = (("ppo", "PPO", 606_208), ("sac", "SAC", 600_000))
SHARED_HYPERPARAMETERS = ("num_envs", "rl_seed", "learning_rate", "gamma", "batch_size", "device")
SETTING_LABELS = (
    ("num_envs", "並列環境数"),
    ("learning_rate", "学習率（一定）"),
    ("batch_size", "バッチサイズ"),
    ("gamma", "割引率"),
    ("learning_starts", "更新開始までの遷移数"),
    ("buffer_size", "リプレイバッファー容量"),
    ("train_freq", "更新頻度（並列環境のステップ数）"),
    ("gradient_steps", "1回あたりの勾配更新数"),
    ("n_steps", "Q値の目標に使うステップ数"),
    ("tau", "ターゲットQへの混合係数"),
    ("target_update_interval", "ターゲットQの更新間隔"),
    ("ent_coef", "エントロピー係数"),
    ("target_entropy_resolved", "目標エントロピー"),
)
PERIODS = ((0, 150_000), (150_000, 300_000), (300_000, 450_000), (450_000, 600_000))
EXTRA_CSS = """
body { max-width: 1160px; }
.condition-list { display: grid; gap: .6rem; }
.condition { border: 1px solid var(--line); border-radius: .5rem; background: white; padding: .65rem .85rem; }
.condition summary, .settings summary { cursor: pointer; font-weight: 650; color: var(--accent); }
.pair { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .7rem; margin-top: .65rem; }
.pair figure { display: flex; flex-direction: column; gap: .35rem; }
.pair figcaption { color: inherit; font-weight: 650; padding: 0; }
.pair img { background: #e9f0f2; }
.settings { margin: 1rem 0; }
.settings table { max-width: 46rem; }
.history { margin: 1.15rem 0; }
.history td { white-space: normal; }
.history td:first-child { white-space: nowrap; }
@media (max-width: 660px) { .pair { grid-template-columns: 1fr; } }
"""


def _environment(config: dict) -> dict:
    return {
        key: value for key, value in config["environment"].items() if key != "source"
    }


def _configuration_issues(ppo: dict, sac: dict) -> list[str]:
    issues = [f"environment.{key}" for key in _different_fields(_environment(ppo), _environment(sac))]
    for key in ("condition", "requested_total_timesteps", "versions"):
        issues.extend(_different_fields(ppo.get(key), sac.get(key), key))
    if (str(ppo.get("algorithm", "PPO")).lower() != "ppo"
            or str(sac.get("algorithm", "")).lower() != "sac"):
        return [*issues, "algorithm"]
    old, new = ppo["ppo"], sac["sac"]
    for key in SHARED_HYPERPARAMETERS:
        if key not in old or key not in new or old[key] != new[key]:
            issues.append(key)
    if old.get("vec_normalize") is not False or new.get("vec_normalize") is not False:
        issues.append("vec_normalize")
    if (old["net_arch"].get("pi") != [64, 64] or old["net_arch"].get("vf") != [64, 64]
            or new["net_arch"].get("pi") != [64, 64] or new["net_arch"].get("qf") != [64, 64]
            or "Tanh" not in old["policy_architecture"]
            or not str(new["activation_fn"]).endswith("Tanh")):
        issues.append("net_arch")
    for config in (ppo, sac):
        if (config["environment"]["action_space"] != EXPECTED_SPACES["Box"]
                or config["environment"]["lookahead"]["prediction_reward_weight"] != 0.6):
            issues.append("action_space/reward_weight")
    return issues


def _budget_matches(summary: dict, condition: dict, transitions: int) -> bool:
    seed = condition["map_seed"]
    speed = condition["training_initial_speed_kmh"]
    matching = {
        "status": "success",
        "smoke": False,
        "pretrained": False,
        "requested_total_timesteps": 600_000,
        "actual_stage_timesteps": transitions,
        "sxs_timesteps": transitions,
        "scs_timesteps": 0,
        "cumulative_timesteps": transitions,
        "map_name": "SXS",
        "map_seeds": [seed],
        "speed_kmh": speed,
        "source_model_sha256": None,
    }
    usage = summary.get("seed_usage", [])
    correct_use = {(row["worker"], row["env_seed"]) for row in usage} == {
        (rank, seed) for rank in range(4)
    } and all(row["steps"] == transitions // 4 for row in usage)
    return all(key in summary and summary[key] == value for key, value in matching.items()) and correct_use


def _same_evaluation(ppo: dict, sac: dict, condition: dict) -> bool:
    keys = set(CONDITION_KEYS) - {"sxs_timesteps"}
    return (
        all(key in ppo and key in sac and ppo[key] == sac[key] for key in keys)
        and all(result.get(key) == expected for result in (ppo, sac) for key, expected in condition.items())
        and all(result.get("status") == "success" and result.get("deterministic") is True
                and result.get("evaluation_seed") == 0 and result.get("evaluation_episodes") == 1
                and result.get("action_space_type") == "Box" and result.get("pretrained") is False
                and result.get("scs_timesteps") == 0 and result.get("pretraining_map_seeds") == []
                and result.get("vec_observation_normalization") is False
                and result.get("vec_reward_normalization") is False for result in (ppo, sac))
        and str(ppo.get("algorithm", "PPO")).lower() == "ppo"
        and str(sac.get("algorithm", "")).lower() == "sac"
        and len(ppo.get("initial_observation", [])) == 262
        and ppo["initial_observation"] == sac.get("initial_observation")
    )


def _metrics(result: dict, trace: list[dict] | None, step_count: int) -> dict:
    episode = result["episodes"][0]
    fields = {key: episode[key] for key in CASE_METRICS}
    fields.update(
        turn_entered=episode["turn_enter_speed_kmh"] is not None,
        stopped=bool(episode["stops"]),
        stopped_until_timeout=episode["stopped_until_timeout"],
        ended_out_of_road=episode["termination_reason"] == "out_of_road",
        stops=json.dumps(episode["stops"], ensure_ascii=False),
        training_transitions=step_count,
        model_sha256=result["model_sha256"],
    )
    if trace is not None:
        fields["maximum_route_progress_m"] = max(row["route_s_m"] for row in trace) - trace[0]["route_s_m"]
        fields["peak_speed_kmh"] = max(row["speed_kmh"] for row in trace)
    return fields


def _check_trace(result: dict, trace: list[dict] | None) -> bool:
    if not trace or len(trace) < 2:
        return False
    return (
        trace[0].get("requested_action") is None
        and trace[0]["time_s"] == 0.0
        and math.isclose(trace[0]["speed_kmh"], result["evaluation_initial_speed_kmh"], abs_tol=1e-4)
        and (trace[-1]["terminated"] or trace[-1]["truncated"])
        and all(
            row["action_id"] is None and row["requested_action"] == [row["steering"], row["accelerator"] - row["brake"]]
            and all(math.isfinite(value) and -1 <= value <= 1 for value in row["requested_action"])
            for row in trace[1:]
        )
    )


def _clip_url(path: Path, output: Path) -> str:
    relative = path.relative_to(output)
    if relative.parts[0] == "report":
        return quote(relative.relative_to("report").as_posix())
    return "../" + quote(relative.as_posix())


def _archive_ppo_clip(source: Path, destination: Path) -> None:
    metadata = destination.with_suffix(".json")
    try:
        previous = {} if metadata.is_symlink() else read_json(metadata)
    except ValueError:
        previous = {}
    recorded = _stage_gif(source, destination, previous)
    if recorded is not None and recorded != previous:
        _write_text(metadata, json.dumps(recorded, ensure_ascii=False) + "\n")


def _sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _replay_count(output: Path, results: dict) -> int:
    checks = {row["case_id"]: row for row in read_csv(output / "report/replay_check.csv")}
    count = 0
    for case in CONDITIONS:
        row, result = checks.get(case), results.get(case)
        if not row or not result or row.get("verification_status") != "complete" or row.get("replay_matches") != "True":
            continue
        path = output / "evaluation" / case / "result.json"
        trace = local_path(output, result.get("step_trace"))
        if (row.get("algorithm") == "SAC" and row.get("model_sha256") == result["model_sha256"]
                and trace is not None and row.get("reference_trace_sha256") == _sha256(trace)
                and row.get("reference_result_sha256") == _sha256(path)):
            count += 1
    return count


def _reason_label(reason: str) -> str:
    return "ゴール到達" if reason == "success" else REASONS.get(reason, reason)


def _reason_counts(reasons) -> str:
    counts = Counter(_reason_label(reason) for reason in reasons)
    return "・".join(f"{label}{count}件" for label, count in counts.most_common())


def _diagnostics_by_step(results: list[dict], case: str, condition: dict) -> dict[int, dict]:
    matching_keys = ("experiment_id", "map", "map_seed", "evaluation_initial_speed_kmh")
    return {
        result["sxs_timesteps"]: result
        for result in results
        if result["case_id"] == f"{case}-{result['sxs_timesteps']:08d}"
        and all(result.get(key) == condition[key] for key in matching_keys)
    }


def _period_cell(episodes: list[dict]) -> str:
    trials = len(episodes)
    if not trials:
        return "共通評価なし"
    entered = sum(entry["turn_enter_speed_kmh"] is not None for entry in episodes)
    passed = sum(entry["turn_pass"] for entry in episodes)
    stopped = sum(bool(entry["stops"]) for entry in episodes)
    ended = _reason_counts(entry["termination_reason"] for entry in episodes)
    return f"進入{entered}/{trials}・通過{passed}/{trials}<br>終了 {escaped(ended)}<br>持続停止{stopped}/{trials}"


def _diagnostic_summary(old: list[dict], new: list[dict], final: list[dict]) -> str:
    folds = []
    for row in final:
        case = row["case_id"]
        condition = {**CONDITIONS[case], "stage": "diagnostics"}
        before = _diagnostics_by_step(old, case, condition)
        after = _diagnostics_by_step(new, case, condition)
        matched = sorted(
            step for step in before.keys() & after.keys()
            if _same_evaluation(before[step], after[step], {**condition, "case_id": before[step]["case_id"]})
        )
        if not matched:
            continue
        runs = [
            {step: results[step]["episodes"][0] for step in matched}
            for results in (before, after)
        ]
        first = []
        for label, history in zip(("PPO", "SAC"), runs, strict=True):
            step = next((step for step, ep in history.items() if ep["turn_enter_speed_kmh"] is not None), None)
            if step is None:
                first.append(f"{label}は共通チェックポイントで進入0/{len(matched)}")
                continue
            ending = _reason_label(history[step]["termination_reason"])
            first.append(f"{label}の初進入は{step:,}遷移（終了は{ending}）")
        rows = []
        for lower, upper in PERIODS:
            period = [step for step in matched if lower < step <= upper]
            rows.append((f"{lower:,}超〜{upper:,}", *(_period_cell([history[step] for step in period]) for history in runs)))
        rows.append(("最終評価", *(_result_cell(row, mode) for mode, _, _ in MODES)))
        folds.append(
            f'<details class="history"><summary>{row["experiment_id"]}の学習経過（共通{len(matched)}地点）</summary>'
            + paragraph("、".join(first) + "でした。")
            + table(("学習遷移数", "PPO", "SAC"), rows)
            + "</details>"
        )
    if not folds:
        return ""
    note = paragraph("同じ条件・同じ遷移数で評価した途中方策を15万遷移ごとに集計しました。"
                     "各方式につき一つの学習の経過を表します。最終モデルの実遷移数は個別に記載しています。", note=True)
    return section("history", "学習途中の比較", note + "".join(folds))


def _result_cell(row: dict, mode: str) -> str:
    if not row[f"{mode}_available"]:
        return "評価待ち"
    episode = {key.removeprefix(f"{mode}_"): value for key, value in row.items() if key.startswith(f"{mode}_")}
    reason = episode["termination_reason"]
    flags = (
        "進入" if episode["turn_entered"] else "進入前まで",
        "通過" if episode["turn_pass"] else "未通過",
        "ゴール到達" if episode["success"] else "ゴール未到達",
    )
    outcome = "・".join(flags)
    terminal = _reason_label(reason)
    departure = "あり" if episode["lane_departure"] else "なし"
    lane_time = fmt(episode["time_in_target_lane_ratio"], metric="time_in_target_lane_ratio")
    progress = fmt(episode.get("maximum_route_progress_m"))
    stop = _stop_caption(episode["stops"])
    return (f"{outcome}<br><small>{escaped(terminal)}・{episode['episode_time_s']:.1f} 秒"
            f"<br>指定車線逸脱 {departure}（車線内 {lane_time}）"
            f"<br>持続停止 {escaped(stop)}<br>経路に沿った最大前進 {progress} m</small>")


def _comparison_summary(paired: list[dict]) -> str:
    if not paired:
        return paragraph("比較結果は評価後に表示します。")
    metrics = (("旋回進入", "turn_entered"), ("指定車線に沿った厳密成功", "strict_success"),
               ("持続停止あり", "stopped"))
    return table(("対応した最終評価", "PPO", "SAC"), (
        (label, *(f"{sum(row[f'{mode}_{key}'] for row in paired)}/{len(paired)}" for mode, _, _ in MODES))
        for label, key in metrics
    ))


def _figures(row: dict) -> str:
    figures = []
    for mode, label, _ in MODES:
        url = row.get(f"{mode}_gif")
        if url:
            alt = escaped(f"{row['experiment_id']} {label}の走行")
            figures.append(
                f'<figure><figcaption>{label}</figcaption><a href="{url}">'
                f'<img src="{url}" alt="{alt}" loading="lazy" decoding="async">原寸で開く</a></figure>'
            )
        else:
            figures.append(f"<figure><figcaption>{label}</figcaption><p>GIF生成待ち</p></figure>")
    return "".join(figures)


def _page(rows: list[dict], status: dict, settings: dict, diagnostic: str) -> str:
    paired = [row for row in rows if row.get("evaluation_inputs_match")]
    top = f"比較済み {len(paired)}/4 条件"
    ending = ""
    if len(paired) == len(CONDITIONS) and not status["issues"]:
        lines = []
        endings = []
        for mode, label, _ in MODES:
            turns = sum(row[f"{mode}_turn_pass"] for row in paired)
            goals = sum(row[f"{mode}_success"] for row in paired)
            lines.append(f"{label}は旋回通過{turns}/4・ゴール到達{goals}/4")
            counts = _reason_counts(row[f"{mode}_termination_reason"] for row in paired)
            endings.append(f"{label}は{counts}")
        top = "、".join(lines) + "でした。"
        ending = paragraph("走行の終了理由は、" + "、".join(endings) + "でした。")
        at_rest = [row for row in paired if row["evaluation_initial_speed_kmh"] == 0]
        moving = [row for row in paired if row["evaluation_initial_speed_kmh"] == 30]
        if (all(row["sac_stopped_until_timeout"] and not row["sac_turn_entered"] for row in paired)
                and all(row["sac_start_stop"] for row in at_rest)
                and all(row["sac_pre_turn_stop"] for row in moving)):
            distances = [row["sac_maximum_route_progress_m"] for row in moving]
            ending += paragraph(f"SACは初速0 km/hでは両シードとも発進位置に留まりました。初速30 km/hでも"
                                f"経路に沿って{min(distances):.2f}〜{max(distances):.2f} m進んだところで停止し、"
                                "交差点に着く前に時間切れになりました。")
    history_link = '<a href="#history">学習途中の比較</a>' if diagnostic else ""
    outcomes = []
    videos = []
    for row in rows:
        identifier = row["experiment_id"]
        label = f"{identifier}・シード{row['map_seed']}・初速{row['evaluation_initial_speed_kmh']} km/h"
        case_label = f'<a href="#{identifier}">{label}</a>'
        if row.get("distance_to_turn_m") is not None:
            case_label += f"<br><small>発進位置から旋回開始まで {row['distance_to_turn_m']:.1f} m</small>"
        outcomes.append((case_label, *(_result_cell(row, mode) for mode, _, _ in MODES)))
        videos.append(f'<details class="condition" id="{identifier}"><summary>{label}のGIF</summary>'
                      f'<div class="pair">{_figures(row)}</div></details>')
    details = table(("SACの設定", "実効値"), (
        (label, escaped(fmt(settings[key]))) for key, label in SETTING_LABELS if key in settings
    )) if settings else paragraph("実効設定の取得待ちです。")
    details += paragraph("PPOは4096ステップを4環境で集めて一括更新します。SACは過去の遷移をリプレイバッファーから"
                         "再抽出し、2つの行動価値推定器（Q）と方策を更新します。決定論的評価の出力は、"
                         "PPOが平均の範囲制限、SACが平均の tanh 変換です。", note=True)
    settings_block = f'<details class="settings"><summary>SACの学習設定</summary>{details}</details>'
    issue_text = "" if not status["issues"] else paragraph("要確認 " + "、".join(status["issues"]), note=True)
    audit = paragraph(f"実効設定 {status['matched_configs']}/4・道路形状 {status['matched_geometries']}/2が一致。"
                      f"SACは保存モデルからの再走行を {status['replayed_cases']}/4 条件で確認しました。", note=True)
    return f"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>交差点SXSでSACとPPOを比較</title><style>{CSS}{EXTRA_CSS}</style></head><body>
<header><h1>交差点SXSでSACとPPOを比較</h1>
<p>事前学習なしのA系列4条件。連続行動・先読み位置ペナルティ0.6で、交差点に進入・通過できるかを比べました。</p>
<nav><a href="#cases">条件別結果</a>{history_link}<a href="#videos">走行GIF</a><a href="{CSV}">比較CSV</a></nav></header>
<main><p class="summary">{top}</p>{ending}
{_comparison_summary(paired)}
{section("cases", "条件別の最終評価", table(("条件", "PPO", "SAC"), outcomes))}
<p class="note">学習は各方式・各条件で乱数シード0の1回、最終評価は同じ初期状態で決定論的に1走行です。実遷移数はPPO 606,208、SAC 600,000です。
持続停止は1 km/h未満が2秒以上続いた状態です。道路逸脱による終了は、途中の指定車線逸脱と別に集計します。
厳密成功は旋回を通過し、指定車線逸脱・発進後の停止を伴わずゴールに到達した走行です。</p>
{diagnostic}{audit}{issue_text}{settings_block}
{section("videos", "走行GIFを並べて見る", '<div class="condition-list">' + "".join(videos) + "</div>")}
</main></body></html>
"""


def build_comparison(baseline: Path, output: Path) -> dict:
    baseline, output = baseline.resolve(), output.resolve()
    if baseline == output or baseline in output.parents or output in baseline.parents:
        raise ValueError("The baseline and output must be separate experiment directories")
    report = output / "report"
    media = output / MEDIA
    if media.resolve() != media:
        raise ValueError(f"Comparison media must stay inside its output directory: {media}")
    report.mkdir(parents=True, exist_ok=True)
    with (report / ".sac_comparison.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _build_locked(baseline, output, media)


def _build_locked(baseline: Path, output: Path, media: Path) -> dict:
    old, old_diagnostics = evaluation_results(baseline)
    new, new_diagnostics = evaluation_results(output)
    issues = []
    rows = []
    settings = {}
    config_matches = budget_matches = geometry_matches = paired_count = media_count = trace_count = 0
    distances = {}
    for seed in (0, 1):
        relative = Path(f"geometry/SXS_{seed}.json")
        before, after = (read_json(root / relative) for root in (baseline, output))
        if before and after:
            if before == after:
                geometry_matches += 1
                distances[seed] = after["distance_to_turn_m"]
            else:
                issues.append(f"SXSシード{seed}の道路形状")
    for case, condition in CONDITIONS.items():
        model = condition["experiment_id"]
        ppo_config, sac_config = (read_json(root / model / "effective_config.json") for root in (baseline, output))
        if ppo_config and sac_config:
            differences = _configuration_issues(ppo_config, sac_config)
            config_matches += not differences
            issues.extend(f"{model} {key}" for key in differences)
            settings = settings or sac_config["sac"]
        row = {**condition, "distance_to_turn_m": distances.get(condition["map_seed"])}
        traces, budgets = [], []
        for (mode, _, transitions), root, result in zip(MODES, (baseline, output), (old.get(case), new.get(case)), strict=True):
            summary = read_json(root / model / "training_summary.json")
            budget_ok = _budget_matches(summary, condition, transitions)
            budgets.append(budget_ok)
            if summary.get("status") == "success" and not budget_ok:
                issues.append(f"{model} {mode.upper()}の学習遷移または使用シード")
            row[f"{mode}_available"] = result is not None
            if result is None:
                continue
            if not budget_ok or summary.get("model_sha256") != result.get("model_sha256") or result["sxs_timesteps"] != transitions:
                issues.append(f"{model} {mode.upper()}の評価元モデル")
            trace = _trace(root, result)
            trace_ok = _check_trace(result, trace)
            traces.append(trace_ok)
            if trace is not None and not trace_ok:
                issues.append(f"{model} {mode.upper()}の操作・初期状態ログ")
            row.update({f"{mode}_{key}": value for key, value in _metrics(result, trace, result["sxs_timesteps"]).items()})
            if gif := _gif_asset(root, result):
                if mode == "ppo":
                    media.mkdir(parents=True, exist_ok=True)
                    destination = media / f"{case}.gif"
                    _archive_ppo_clip(gif, destination)
                    gif = destination
                row[f"{mode}_gif"] = _clip_url(gif, output)
                media_count += 1
        budget_matches += all(budgets)
        trace_count += len(traces) == 2 and all(traces)
        if row["ppo_available"] and row["sac_available"]:
            matching = _same_evaluation(old[case], new[case], condition)
            row["evaluation_inputs_match"] = matching
            if not matching:
                issues.append(f"{model}の評価条件または初期観測")
            paired_count += matching
        rows.append(row)

    report = output / "report"
    status = {
        "paired_cases": paired_count, "matched_configs": config_matches, "matched_budgets": budget_matches,
        "matched_geometries": geometry_matches, "trace_pairs": trace_count, "gifs": media_count,
        "replayed_cases": _replay_count(output, new), "issues": issues,
        "html": str(report / PAGE), "csv": str(report / CSV),
    }
    write_csv(report / CSV, rows, ("case_id", "experiment_id", "map_seed", "evaluation_initial_speed_kmh"))
    _write_text(report / PAGE, _page(rows, status, settings, _diagnostic_summary(old_diagnostics, new_diagnostics, rows)))
    return status


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    status = build_comparison(args.baseline, args.output_root)
    print(json.dumps(status, ensure_ascii=False))
    if args.require_complete and (
        any(status[key] != len(CONDITIONS) for key in (
            "paired_cases", "matched_configs", "matched_budgets", "trace_pairs", "replayed_cases",
        ))
        or status["matched_geometries"] != 2 or status["gifs"] != 2 * len(CONDITIONS) or status["issues"]
    ):
        parser.exit(1, "The comparison requires four matched final cases, valid settings, traces, replays and GIF pairs.\n")


if __name__ == "__main__":
    main()

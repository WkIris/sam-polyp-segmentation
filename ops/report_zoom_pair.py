"""Write the validation report for paired prompt training and training-only crops."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from os.path import relpath
from pathlib import Path
from statistics import mean
from urllib.parse import quote
from zoneinfo import ZoneInfo

from ops.report_trials import metric_cell, percent, points, read_json
from ops.summarize_trials import MIN_CHANGE_PP, SEEDS, read_csv, row_key


ARM_NAMES = {
    "e3": "原 E3",
    "continued": "普通单框续训",
    "loose": "已归档松框训练",
    "pair_control": "双框监督对照",
    "pair_consistency": "双框背景一致性",
    "crop": "训练时局部放大",
}
STATUS_NAMES = {
    "passes": "达标",
    "confirmed": "达标",
    "below_gate": "未达标",
    "incomplete": "复验不完整",
    "not_applicable": "不适用",
    "not_run": "未运行",
    "not_screened": "未通过首轮",
    "failed": "运行失败",
}
MAIN_COLUMNS = ("rough_dice", "exact_dice", "rough_boundary_iou", "low_fill_rough_dice")
PRESSURE_COLUMNS = ("pressure_dice", "loose15_dice", "loose30_dice", "exact_dice", "jitter_dice", "large_loose30_recall")
REPORT_TITLE = "# SAM 息肉分割 · 双框训练与局部放大"


def _interval(values):
    return f"[{points(values[0])}, {points(values[1])}]" if values else "—"


def _score_table(scores):
    lines = ["| 方案 | 种子 | 贴合框 Dice | 粗框 Dice / IoU / 边界 IoU | 难例粗框 Dice | 15% / 30% 松框 Dice | 大目标 30% 松框召回 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm, label in ARM_NAMES.items():
        for seed in map(str, SEEDS):
            row = scores.get(arm, {}).get(seed)
            if not row:
                continue
            exact = percent(row.get("exact", {}).get("dice"))
            difficult = percent(row.get("low_fill_jitter", {}).get("dice"))
            wide = " / ".join(percent(row.get(condition, {}).get("dice")) for condition in ("loose15", "loose30"))
            recall = percent(row.get("large_loose30", {}).get("recall"))
            lines.append(f"| {label} | {seed} | {exact} | {metric_cell(row, 'jitter')} | {difficult} | {wide} | {recall} |")
    return lines if len(lines) > 2 else ["当前归档没有可读取的验证分数。"]


def _comparison_table(phases, branch):
    main = branch == "main"
    if main:
        header = "| 阶段与方案 | 对照 | 粗框 Dice | 贴合框 Dice | 粗框边界 IoU | 难例粗框 Dice | 粗框变化 95% 区间 | 阶段结论 |"
        columns = MAIN_COLUMNS
        interval_field = "rough_dice_bootstrap_95ci_pp"
    else:
        header = "| 阶段与方案 | 对照 | 松框平均 Dice | 15% 松框 Dice | 30% 松框 Dice | 贴合框 Dice | 粗框 Dice | 大目标 30% 松框召回 | 松框变化 95% 区间 | 阶段结论 |"
        columns = PRESSURE_COLUMNS
        interval_field = "pressure_dice_bootstrap_95ci_pp"
    lines = [header, "| --- | --- | " + " | ".join(["---:"] * (len(columns) + 1)) + " | --- |"]
    for phase, payload in phases:
        for arm in ("pair_consistency", "crop"):
            decision = payload.get("decision", {}).get(arm, {}).get(branch, {})
            status = decision.get("status")
            if not status or status == "not_applicable":
                continue
            if payload.get("phase") == "confirm" and len(decision.get("seeds", ())) != len(SEEDS):
                continue
            outcome = STATUS_NAMES.get(status, "待核对")
            if payload.get("phase") == "confirm" and decision.get("screen_status") == "below_gate":
                outcome = "首轮未达标"
            references = decision.get("against", {}) or {"": {}}
            for reference, measured in references.items():
                values = measured.get("mean_changes_pp", {})
                change = " | ".join(points(values.get(key)) for key in columns)
                interval = _interval(measured.get(interval_field))
                lines.append(f"| {phase} · {ARM_NAMES[arm]} | {ARM_NAMES.get(reference, reference) or '—'} | {change} | {interval} | {outcome} |")
    return lines if len(lines) > 2 else ["当前归档没有该类配对结果。"]


def _by_condition(rows, condition):
    indexed = {}
    for row in rows:
        if row["condition"] == condition:
            key = row_key(row)
            if key in indexed:
                raise ValueError(f"Duplicate {condition} prompt in the per-image scores: {key[0]}")
            indexed[key] = row
    return indexed


def select_failure_cases(control_rows, candidate_rows, condition):
    """Pick a strong over- and under-segmentation example using only the control."""
    control = _by_condition(control_rows, condition)
    candidate = _by_condition(candidate_rows, condition)
    if control.keys() != candidate.keys():
        raise ValueError(f"Failure examples must have the same {condition} prompts and coordinates.")
    examples = []
    for label, direction in (("多分", 1), ("漏分", -1)):
        ranks = []
        for key, row in control.items():
            fp, fn = int(row["fp_pixels"]), int(row["fn_pixels"])
            bias = direction * (fp - fn)
            if bias > 0:
                ranks.append((-(1 - float(row["dice"])) * bias / (fp + fn), key))
        if ranks:
            _, key = min(ranks)
            examples.append((label, control[key], candidate[key]))
    return examples


def _verified_rows(root, results, tree, arm):
    proof = results.get("receipts", {}).get(tree, {}).get(arm, {}).get("42")
    if not proof:
        return None
    relative = Path(proof["metrics"])
    if relative != Path(tree) / arm / "42" / "metrics.csv":
        raise ValueError(f"Invalid metric path in the evaluation receipt: {relative}")
    path = root / relative
    if not path.is_file():
        return None
    if sha256(path.read_bytes()).hexdigest() != proof["metrics_sha256"]:
        raise ValueError(f"Verified per-image metrics changed: {path}")
    return read_csv(path)


def _failure_table(root, result):
    lines = ["| 配对（种子 42） | 对照主要误差 | 图像 ID | Dice 对照 → 新方法 | 多分像素 对照 → 新方法 | 漏分像素 对照 → 新方法 |",
             "| --- | --- | --- | ---: | ---: | ---: |"]
    for tree, condition, control, candidate in (
        ("stress_scores", "loose30", "pair_control", "pair_consistency"),
        ("scores", "jitter", "continued", "crop"),
    ):
        left, right = (_verified_rows(root, result, tree, arm) for arm in (control, candidate))
        if left is None or right is None:
            continue
        for label, first, second in select_failure_cases(left, right, condition):
            name = f"{ARM_NAMES[candidate]}（{'外扩 30%' if condition == 'loose30' else '粗框'}）"
            dice = " → ".join(percent(float(row["dice"])) for row in (first, second))
            fp = " → ".join(f"{int(row['fp_pixels']):,}" for row in (first, second))
            fn = " → ".join(f"{int(row['fn_pixels']):,}" for row in (first, second))
            lines.append(f"| {name} | {label} | `{first['image_id']}` | {dice} | {fp} | {fn} |")
    if len(lines) == 2:
        return ["当前归档缺少可核对的同图同框逐图分数。"]
    return ["先按对照组的错误挑选例图，再读取新方法在同一张图和同一坐标下的结果。多分指把背景圈进来，漏分指遗漏标注中的息肉像素。", "", *lines]


def _training_table(root):
    lines = ["| 方法 | 种子 | 已记录轮数 | 每轮训练图 | 各轮实际双框或裁剪数 | 学习率 | 训练和轮次内验证（分钟） | 峰值显存（GiB） |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for path in sorted((root / "training").glob("*/*/history.csv")):
        history = read_csv(path)
        if not history:
            continue
        arm, seed = path.parent.parent.name, path.parent.name
        config = read_json(path.parent / "config.json")
        elapsed = sum(float(row["total_seconds"]) for row in history) / 60
        peaks = [float(row["peak_allocated_mib"]) for row in history if row.get("peak_allocated_mib", "") not in ("", "None")]
        peak = f"{max(peaks) / 1024:.2f}" if peaks else "—"
        rate = config.get("learning_rate")
        rate = f"{rate:g}" if rate is not None else "—"
        count = " / ".join(row.get("cropped_samples") or row.get("paired_samples") or "—" for row in history)
        lines.append(f"| {ARM_NAMES.get(arm, arm)} | {seed} | {len(history)} | {config.get('train_samples', '—')} | {count} | {rate} | {elapsed:.2f} | {peak} |")
    return lines if len(lines) > 2 else ["当前归档没有可读取的正式训练轮次日志。"]


def _verified_candidates(result, branch):
    return [
        ARM_NAMES[arm] for arm, outcomes in result.get("decision", {}).items()
        if arm in ARM_NAMES and outcomes.get(branch, {}).get("status") in {"passes", "confirmed"}
        and set(map(str, outcomes[branch].get("seeds", ()))) == set(map(str, SEEDS))
    ]


def _verdict(screen, final):
    main = _verified_candidates(final, "main")
    pressure = _verified_candidates(final, "pressure")
    lines = [f"**主模型候选通过三种子复验**。{'、'.join(main)}进入 B 的同协议评测。"] if main else ["**继续以原 E3 作为主模型。**"]
    if pressure:
        lines.append(f"{'、'.join(pressure)}通过三种子松框复验，可作为松框专项候选。")
    eligible = screen.get("eligible_arms", [])
    if eligible and not final:
        names = "、".join(ARM_NAMES.get(arm, arm) for arm in eligible)
        lines.append(f"{names}通过首轮筛选，三种子复验尚未完成。")
    elif not eligible:
        lines.append("首轮结果没有触发三种子追加训练。")
    elif final and not main and not pressure:
        lines.append("最终记录中没有达到三种子选模门槛的新方法。")
    return lines


def _archived_error_note(scores):
    first, second = scores.get("continued", {}), scores.get("loose", {})
    seeds = sorted(set(first) & set(second))
    required = (("loose30", "dice"), ("loose30", "precision"), ("loose30", "recall"), ("large_loose30", "recall"))
    if not seeds or not all(metric in arm[seed].get(group, {}) for arm in (first, second) for seed in seeds for group, metric in required):
        return []
    def average(arm, group, metric):
        return mean(arm[seed][group][metric] for seed in seeds)
    before, after = (average(arm, "loose30", "dice") for arm in (first, second))
    deltas = [points(100 * (average(second, group, metric) - average(first, group, metric))) for group, metric in required[1:]]
    return [f"已归档的松框训练与普通续训共有 {len(seeds)} 个种子可比。外扩 30% 时，Dice 从 {percent(before)} 变为 {percent(after)}，"
            f"预测中正确像素的比例变化 {deltas[0]}，实际息肉被圈出的比例变化 {deltas[1]}，大目标被圈出的比例变化 {deltas[2]} 个百分点。", ""]


def _file_link(path, output, label, *, image=False):
    if not path.is_file():
        raise FileNotFoundError(f"Missing linked report artifact: {path}")
    url = quote(Path(relpath(path.resolve(), output.parent.resolve())).as_posix(), safe="/")
    return f"{'!' if image else ''}[{label}]({url})"


def _diagnostics(root, output, *, evidence, panel):
    path = root / "zoom_pair_diagnostics.json"
    data = read_json(path)
    if not data:
        return [_file_link(panel, output, "验证图的人工标注与模型预测对照", image=True), ""] if panel else []
    subgroup = data["subgroup"]
    measured = data.get("seeds", {})
    lines = ["### 小目标复查", "",
             f"按贴合提示框投影到 SAM 图像网格后的短边低于 {subgroup['threshold_tokens']} 个格子，"
             f"在验证集划出 {subgroup['count']} 张小目标图。这里按同图粗框比较普通续训和训练时局部放大，供理解结果。", ""]
    if measured:
        lines += ["| 种子 | Dice 普通续训 → 局部放大 | 边界 IoU 普通续训 → 局部放大 | Dice / 边界 IoU 变化（百分点） |",
                  "| ---: | ---: | ---: | ---: |"]
        for seed, pair in measured.items():
            before, after = pair["continued"], pair["crop"]
            dice = f"{percent(before['dice'])} → {percent(after['dice'])}"
            boundary = f"{percent(before['boundary_iou'])} → {percent(after['boundary_iou'])}"
            changes = pair["changes_pp"]
            lines.append(f"| {seed} | {dice} | {boundary} | {points(changes['dice'])} / {points(changes['boundary_iou'])} |")
        lines += ["", f"小目标比较覆盖 {len(measured)} 个配对种子，作为报告里的探索性分析。", ""]
    else:
        lines += ["当前归档还没有小目标的同种子配对分数。", ""]
    if panel is None and data.get("panel"):
        name = Path(data["panel"]["file"])
        if name != Path(name.name):
            raise ValueError(f"Invalid diagnostic image filename: {name}")
        local_panel = output.parent / name
        source_panel = root / name
        if local_panel.is_file():
            panel = local_panel
        elif (evidence is None or source_panel.resolve().is_relative_to(output.parent.resolve())) and source_panel.is_file():
            panel = source_panel
    if panel is not None:
        lines += [_file_link(panel, output, "小目标的原图、人工标注与两组预测对照", image=True), ""]
    return lines


def _replay_instructions():
    return ["## 复跑训练", "",
            "在含 `sam_polyp/` 的代码目录执行。准备原版 SAM ViT-B 权重、固定划分的数据目录、固定验证提示表，以及同种子的 `cosine_neck` 起始权重。安装归档提供的 SAM 上游版本并使用带 CUDA 的 PyTorch 环境。三种方案各用新的输出目录。", "",
            "| 方案 | `$trial` |", "| --- | --- |",
            "| 双框监督对照 | `paired_boxes` |",
            "| 双框背景一致性 | `paired_background` |",
            "| 训练时局部放大 | `train_crop` |", "",
            "```powershell",
            "$seed = 42",
            "$trial = 'paired_background'",
            "$base = 'D:\\SAM项目\\sam_vit_b_01ec64.pth'",
            "$dataRoot = 'D:\\SAM项目\\固定数据'",
            "$valPrompts = 'D:\\SAM项目\\val_prompts.csv'",
            "$start = Join-Path 'D:\\SAM项目\\cosine_neck' \"$seed\\best.pt\"",
            "$run = Join-Path 'D:\\SAM项目\\重跑' \"$trial-$seed\"",
            "$trainArgs = @(",
            "    '--experiment', 'E3', '--device', 'cuda', '--precision', 'bf16',",
            "    '--trial', 'neck_norm', '--trial', $trial,",
            "    '--base', $base, '--data-root', $dataRoot, '--val-prompts', $valPrompts,",
            "    '--init-weights', $start, '--learning-rate', '1e-5', '--seed', $seed, '--epochs', 3,",
            "    '--mask-passes', 1, '--run', $run, '--audit'",
            ")",
            "python -B -m sam_polyp.train @trainArgs",
            "```", "",
            "按需替换路径和方案。种子可以取 `42`、`2026`、`3407`，每次配对使用对应文件夹里的同一份起始权重。在相同设置下恢复中断的这一组时，给同一命令追加 `--resume`。", ""]


def _evidence_links(root, output, evidence):
    entries = [(root / "screen.json", "首轮筛选记录"), (root / "final.json", "最终评定记录"),
               (root / "run_info.json", "运行记录"), (root / "exit.status", "退出状态"),
               (root / "zoom_pair_diagnostics.json", "小目标复查记录")]
    links = [_file_link(path, output, label) for path, label in entries if path.is_file()
             and (evidence is None or path.resolve().is_relative_to(output.parent.resolve()))]
    if evidence is not None:
        links.insert(0, _file_link(evidence, output, "下载实验与复现证据"))
    return " · ".join(links)


def _cap_exit_code(root):
    path = root / "exit.status"
    value = path.read_text(encoding="utf-8-sig").strip() if path.is_file() else ""
    return value if value in {"124", "137"} else None


def _run_details(root, training, cap_code):
    lines = ["## 设备与训练记录", ""]
    if training.get("gpu"):
        lines.append(f"GPU 记录为 `{training['gpu']}`。")
    if training.get("compute_limit_seconds") is not None:
        lines.append(f"云端计算限制为 {training['compute_limit_seconds'] / 60:g} 分钟。")
    if cap_code:
        lines.append(f"达到计算上限后，云端启动脚本结束本轮任务（退出码 {cap_code}）。报告使用截至结束时已核验的结果。")
    if training.get("elapsed_seconds") is not None:
        lines.append(f"本轮计时共 {training['elapsed_seconds'] / 60:.2f} 分钟。")
    if training.get("started"):
        try:
            stamp = datetime.fromisoformat(training["started"])
        except (TypeError, ValueError):
            lines.append(f"运行开始时间 `{training['started']}`。")
        else:
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=timezone.utc)
            local = stamp.astimezone(ZoneInfo("Asia/Shanghai"))
            lines.append(f"运行开始时间为北京时间 {local:%Y-%m-%d %H:%M:%S}。")
    return [*lines, "", *_training_table(root)]


def _write_report(output, lines):
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def build_report(run_root, output, *, evidence=None, panel=None):
    root, output = Path(run_root), Path(output)
    evidence = Path(evidence) if evidence is not None else None
    panel = Path(panel) if panel is not None else None
    screen = read_json(root / "screen.json")
    training = read_json(root / "run_info.json")
    cap_code = _cap_exit_code(root)
    if not screen:
        if cap_code:
            lines = [REPORT_TITLE, "", "首轮筛选尚未完成。本轮没有新增交给 B 的候选。", "",
                     *_run_details(root, training, cap_code), "", *_replay_instructions(),
                     _evidence_links(root, output, evidence)]
            return _write_report(output, lines)
        raise FileNotFoundError(f"Missing screening results: {root / 'screen.json'}")
    final = read_json(root / "final.json")
    result = final or screen
    validation = screen["validation"]
    phases = [("首轮", screen)] + ([("三种子复验", final)] if final else [])
    scores = {arm: dict(seeds) for arm, seeds in screen.get("scores", {}).items()}
    for arm, seeds in final.get("scores", {}).items():
        scores.setdefault(arm, {}).update(seeds)

    lines = [REPORT_TITLE, "", *_verdict(screen, final), "",
             f"固定验证集包含 {validation['images']} 张图、{validation['groups']} 个相似图像组。贴合框和粗框共 {validation['standard_rows']} 条，"
             f"外扩 15% 和 30% 的压力提示共 {validation['stress_rows']} 条。标注前景占贴合框不足 60% 的难例有 {validation['low_fill_images']} 张，"
             f"前景占整张图至少 30% 的大目标有 {validation['large_images']} 张。Dice、IoU 和边界 IoU 越高，预测越接近标注。", "",
             "## 训练对照", "",
             "- **双框监督对照**。25% 的训练样本同时使用贴合框和四边各随机外扩 10%–25% 的框。图像只编码一次，两个框的 Dice + BCE 损失平均。其他样本沿用原粗框。",
             "- **双框背景一致性**。同样的样本和提示框，再增加 0.25 倍背景惩罚。只在松框内的真实背景上，惩罚松框比贴合框更容易把背景当成息肉的像素。贴合框的预测在该项损失中作为固定参考。借鉴跨提示一致性的思路。 [CPC-SAM，MICCAI 2024](https://papers.miccai.org/miccai-2024/170-Paper0321.html)",
             "- **训练时局部放大**。50% 的训练样本尝试使用长宽为原图 60%–85% 的局部，必要时扩大以完整容纳标注、原训练框和四边各 10% 的上下文。裁剪长宽比例达到原图的 90% 时使用原图。正式推理仍用原图和单个提示框。借鉴局部视野的思路。 [FocalClick，CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Chen_FocalClick_Towards_Practical_Interactive_Image_Segmentation_CVPR_2022_paper.pdf)",
             "", "新方法使用各自种子对应的余弦加末端归一化权重起步，以 BF16、固定学习率 `1e-5` 续训，每组计划三轮，每轮 700 张训练图。所有表中验证均使用原图尺寸和 FP32。", "",
             "## 结果", "", *_score_table(scores), "", *_archived_error_note(scores),
             *_diagnostics(root, output, evidence=evidence, panel=panel),
             "## 首轮筛选与复验", "",
             f"主模型的粗框 Dice 至少比原 E3 高 {MIN_CHANGE_PP['rough_dice']:.2f} 个百分点，比同条件对照高 0.20 个百分点。"
             f"相对原 E3 的贴合框 Dice、粗框边界 IoU、难例粗框 Dice 最多分别降 {-MIN_CHANGE_PP['exact_dice']:.2f}、"
             f"{-MIN_CHANGE_PP['rough_boundary_iou']:.2f}、{-MIN_CHANGE_PP['low_fill_rough_dice']:.2f} 个百分点。"
             "三种子复验还检查至少两次提升、最差种子降幅至多 0.50 个百分点，以及两个配对区间的下限均大于零。", "",
             "表中为百分点。区间由相似图像组重抽样计算。", "", *_comparison_table(phases, "main"), "",
             "松框专项要求两档松框的平均 Dice 同时比双框对照和已归档松框训练至少高 0.50 个百分点。"
             "相对两个对照，贴合框和粗框 Dice 分别最多降 0.50 个百分点，大目标在外扩 30% 时的召回最多降 1.00 个百分点。"
             "三种子复验还要求相对两个对照的松框增益区间下限均大于零。", "",
             *_comparison_table(phases, "pressure"), "", "## 同图同框的错误案例", "", *_failure_table(root, result), "",
             *_run_details(root, training, cap_code)]
    failures = read_json(root / "failures.json")
    if failures:
        lines += ["", "### 运行异常", ""]
        lines.extend(f"- `{arm}` · {' '.join(str(reason).splitlines())}" for arm, reason in sorted(failures.items()))
    lines += ["", *_replay_instructions(), "## 交接", ""]
    if _verified_candidates(final, "main") or _verified_candidates(final, "pressure"):
        lines.append("B 先拿入选权重与原 E3 做同一份 COCO 验证集的 FP32 对照，复用同一提示清单。根据验证结果锁定模型和配置，再按课程约定评测正式息肉测试集。")
    else:
        lines.append("本轮没有新增交给 B 的候选。B 继续按原 E3 的交接记录完成同协议评测。本轮结果可作为报告的消融证据。正式息肉测试与通用性能由 B 按已锁定的模型、提示和评测设置验证。")
    lines += ["逐图坐标和分数见证据中的 `scores/` 和 `stress_scores/`。", "", _evidence_links(root, output, evidence)]
    return _write_report(output, lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--panel", type=Path)
    args = parser.parse_args()
    print(build_report(args.run_root, args.output, evidence=args.evidence, panel=args.panel))


if __name__ == "__main__":
    main()

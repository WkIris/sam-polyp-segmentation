"""Build a Chinese validation report and paired-mask figure for one-box refinement."""

import argparse
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw, ImageFont

from ops.report_trials import error_panel, metric_cell, percent, points, read_json, read_mask, score_folder, select_cases
from ops.summarize_refinement import MATCHED_MIN_PP
from ops.summarize_trials import BOOTSTRAP_REPLICATES, MIN_CHANGE_PP, SEEDS, read_csv, read_protocol, row_key
from sam_polyp.data import load_sample, overlay, read_prompts


NAMES = {
    "e3_once": "原 E3 单遍", "e3_refined": "原 E3 两遍",
    "combo_once": "余弦 + 颈部归一化单遍", "combo_refined": "余弦 + 颈部归一化两遍",
    "warm_control": "单遍续训后单遍推理", "warm_control_twice": "单遍续训后两遍推理",
    "warm_refined_once": "两遍续训后单遍推理", "warm_refined": "两遍续训后两遍推理",
}
FROZEN_ORDER = ("e3_once", "e3_refined", "combo_once", "combo_refined")
WARM_ORDER = ("warm_control", "warm_control_twice", "warm_refined_once", "warm_refined")
SAME_CHECKPOINT = {
    "e3_refined": "e3_once", "combo_refined": "combo_once", "warm_refined": "warm_refined_once",
}


def score_rows(scores, arms):
    lines = ["| 方案 | 种子 | 贴合框 Dice / IoU / 边界 IoU | 粗框 Dice / IoU / 边界 IoU | 难例粗框 Dice |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for arm in arms:
        for seed in SEEDS:
            row = scores.get(arm, {}).get(str(seed))
            if row:
                metrics = (metric_cell(row, "exact"), metric_cell(row, "jitter"), percent(row.get("low_fill_jitter_dice")))
                lines.append("| " + " | ".join((NAMES[arm], str(seed), *metrics)) + " |")
    return lines


def error_rows(scores):
    lines = ["| 方案 | 种子数 | 贴合框全部图 多圈 / 少圈 | 粗框全部图 多圈 / 少圈 | 粗框难例 多圈 / 少圈 |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for arm in (*FROZEN_ORDER, *WARM_ORDER):
        rows = list(scores.get(arm, {}).values())
        if not rows:
            continue
        values = []
        for condition in ("exact", "jitter", "low_fill_jitter"):
            quantities = []
            for metric in ("fp_over_gt", "fn_over_gt"):
                ratios = [row.get("normalized_errors", {}).get(condition, {}).get(metric) for row in rows]
                quantities.append(percent(mean(ratios)) if all(value is not None for value in ratios) else "—")
            values.append(" / ".join(quantities))
        lines.append("| " + " | ".join((NAMES[arm], str(len(rows)), *values)) + " |")
    return lines


def comparison_rows(phases):
    lines = ["| 阶段与方案 | 相对原 E3 粗框 Dice | 相对原 E3 贴合框 Dice | 相对原 E3 粗框边界 IoU | 相对原 E3 难例粗框 Dice | 配对对照 | 相对配对对照粗框 Dice | 分组 95% 区间¹ | 结果 |",
             "| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |"]
    for phase, details in phases:
        for arm, result in details.get("candidates", {}).items():
            changes = result.get("mean_changes_pp", {})
            relative = [points(changes.get(metric)) for metric in MIN_CHANGE_PP]
            interval = result.get("rough_dice_bootstrap_95ci_pp")
            interval_text = f"[{points(interval[0])}, {points(interval[1])}]" if interval else "—"
            matched = result.get("matched")
            status = "通过" if result.get("passes") else "未过全部门槛"
            lines.append("| " + " | ".join((f"{phase} · {NAMES[arm]}", *relative, NAMES.get(matched, "—"),
                         points(result.get("matched_rough_dice_mean_pp")), interval_text, status)) + " |")
    lines += ["", "¹ 所有变化和区间均以百分点表示。区间估计的是相对原 E3 单遍的粗框 Dice 变化。"]
    paired = [(phase, arm, result.get("matched_rough_dice_seed_changes_pp", {}))
              for phase, details in phases for arm, result in details.get("candidates", {}).items()]
    if any(gains for _, _, gains in paired):
        lines += ["", "| 阶段与方案 | 相对配对对照的粗框 Dice 变化 |", "| --- | --- |"]
        for phase, arm, gains in paired:
            cells = [f"{seed}：{points(gains[str(seed)])}" for seed in SEEDS if str(seed) in gains]
            if cells:
                lines.append(f"| {phase} · {NAMES[arm]} | {'，'.join(cells)} 个百分点 |")
    return lines


def timings(root):
    measured = []
    for arm in ("e3_once", "combo_once", "warm_control", "warm_refined_once"):
        for seed in SEEDS:
            timing = read_json(score_folder(root, arm, seed) / "timing.json").get("mean_ms", {})
            if timing:
                fields = ("encode_per_image", "pass1_per_prompt", "refine_increment_per_prompt")
                measured.append(f"| {NAMES[arm]} | {seed} | " + " | ".join(f"{timing[key]:.2f}" for key in fields) + " |")
    lines = []
    if measured:
        lines = ["推理统计的是实测平均值。图像编码每张只做一次，第一遍与第二遍增量耗时按每个框统计，图像文件读取、评分和写盘另计。", "",
                 "| 权重 | 种子 | 图像编码（毫秒/图） | 第一遍（毫秒/框） | 第二遍增量（毫秒/框） |",
                 "| --- | ---: | ---: | ---: | ---: |", *measured]
    training = []
    for arm in ("warm_control", "warm_refined"):
        for seed in SEEDS:
            path = root / "training" / arm / str(seed) / "history.csv"
            if path.is_file():
                duration = sum(float(row["total_seconds"]) for row in read_csv(path)) / 60
                training.append(f"| {NAMES[arm]} | {seed} | {duration:.2f} |")
    if training:
        if lines:
            lines.append("")
        lines += ["| 续训方案 | 种子 | 训练和轮次内验证（分钟） |", "| --- | ---: | ---: |", *training]
    return lines or ["当前归档未提供计时记录。"]


def draw_cases(root, data_root, output, candidate):
    control = SAME_CHECKPOINT[candidate]
    base_path, refined_path = (score_folder(root, arm, SEEDS[0]) for arm in (control, candidate))
    prompts_file, split = root / "val_prompts.csv", root / "val_groups.csv"
    if not all(p.is_file() for p in (prompts_file, split, base_path / "metrics.csv", refined_path / "metrics.csv")):
        return []
    protocol = read_protocol(prompts_file, split)
    base, refined = [{row_key(row): row for row in read_csv(path / "metrics.csv")}
                     for path in (base_path, refined_path)]
    if list(base) != protocol.keys or list(refined) != protocol.keys:
        raise ValueError("The two passes must use the same frozen prompts and order for the figure.")
    hard = {protocol.keys[index] for index in protocol.low_fill}
    cases = select_cases({key: row for key, row in base.items() if key in hard}, refined)
    if not cases:
        return []
    prompts = {(p.sample.image_id, p.sample.instance_id or "", p.condition, *p.box): p
               for p in read_prompts(prompts_file, data_root)}

    width, margin, gap, panel_height = 1480, 24, 12, 258
    panel_width = (width - 2 * margin - 3 * gap) // 4
    row_stride = panel_height + 67
    figure = Image.new("RGB", (width, 114 + len(cases) * row_stride), "#f2f5f5")
    draw = ImageDraw.Draw(figure)
    heading, regular = ImageFont.load_default(size=32), ImageFont.load_default(size=19)
    draw.text((margin, 16), "One box  /  Two passes", fill="#172833", font=heading)
    legend = (("#32c88c", "Overlap"), ("#f16e52", "Extra pixels"), ("#60a8ff", "Missed pixels"), ("#ffce45", "Shared box"))
    for index, (color, label) in enumerate(legend):
        left = margin + index * 190
        draw.rounded_rectangle((left, 61, left + 16, 77), fill=color, radius=3)
        draw.text((left + 24, 56), label, fill="#3b5260", font=regular)

    details = []
    for index, (direction, key) in enumerate(cases):
        prompt = prompts[key]
        image, truth = load_sample(prompt.sample)
        masks = (read_mask(base_path, base[key]), read_mask(refined_path, refined[key]))
        if any(mask.shape != truth.shape for mask in masks):
            raise ValueError(f"Prediction dimensions differ for {prompt.sample.image_id}")
        original = image.copy()
        ImageDraw.Draw(original).rectangle(prompt.box, outline="#ffce45", width=max(1, min(image.size) // 240))
        panels = [original, overlay(image, truth, prompt.box),
                  *(error_panel(image, mask, truth, prompt.box) for mask in masks)]
        y = 102 + index * row_stride
        draw.text((margin, y), f"{direction}  |  {prompt.sample.image_id}", fill="#172833", font=regular)
        for col, (label, panel) in enumerate(zip(("Image", "Human annotation", "Pass 1", "Pass 2"), panels)):
            x, top = margin + col * (panel_width + gap), y + 29
            draw.rounded_rectangle((x, top, x + panel_width, top + panel_height), fill="#18242c", radius=5)
            panel.thumbnail((panel_width, panel_height), Image.Resampling.LANCZOS)
            figure.paste(panel, (x + (panel_width - panel.width) // 2, top + (panel_height - panel.height) // 2))
            draw.text((x, top + panel_height + 7), label, fill="#263e4d", font=regular)
        label = "多圈" if direction == "Oversegmentation" else "少圈"
        details.append((label, prompt.sample.image_id, float(base[key]["dice"]), float(refined[key]["dice"])))
    figure.save(output / "failure_comparison.jpg", quality=94, subsampling=0)
    return details


def build_report(run_root, data_root, output):
    frozen = read_json(run_root / "screen.json")
    if not frozen:
        raise FileNotFoundError(f"Missing frozen phase summary: {run_root / 'screen.json'}")
    warm_screen = read_json(run_root / "warm_screen.json")
    warm_confirm = read_json(run_root / "warm_confirm.json")
    final = read_json(run_root / "confirm.json")
    phases = [("冻结权重", frozen)]
    if warm_screen:
        phases.append(("续训首轮", warm_screen))
    if warm_confirm:
        phases.append(("续训复验", warm_confirm))
    scores = (final or warm_confirm or warm_screen or frozen)["scores"]
    winner = final.get("winner")
    verdict = "**保留原 E3 单遍**作为息肉候选。" if winner == "e3_once" else (
        f"本轮验证候选为 **{NAMES[winner]}**。" if winner else "最终选择尚未汇总。"
    )
    lines = ["# 单框两遍掩码修正实验", "", verdict,
             f"固定验证集包含 {frozen['validation_images']} 张息肉图和 {frozen['groups']} 个相似图像组。两遍共用一个外部框和一份图像编码。第二遍接收第一遍低分辨率的原始分数。两遍预测均恢复到原尺寸，使用同一阈值进行 FP32 评测。",
             "正式息肉测试和通用图像评测由后续同协议对照确认。[SAM 原论文](https://arxiv.org/html/2304.02643#A1)",
             "", "## 现有权重的单遍与两遍", "", *score_rows(scores, FROZEN_ORDER)]
    if warm_screen or any(scores.get(arm) for arm in WARM_ORDER):
        lines += ["", "## 续训对照", "",
                  "两组从同种子余弦加颈部归一化权重继续，各训练 3 轮。学习率固定为 `1e-5`，每轮使用同样的 700 张训练图。单遍组使用第一遍损失，两遍组平均两遍损失。两组权重分别跑单遍和两遍推理。",
                  "", *score_rows(scores, WARM_ORDER)]
    else:
        lines += ["", "本轮归档记录了现有权重的推理对照。"]

    lines += ["", "## 选模与配对变化", "",
              f"相对原 E3 单遍，粗框 Dice 至少提高 {MIN_CHANGE_PP['rough_dice']:.2f} 个百分点。贴合框 Dice、粗框边界 IoU、难例粗框 Dice 最多分别下降 {-MIN_CHANGE_PP['exact_dice']:.2f}、{-MIN_CHANGE_PP['rough_boundary_iou']:.2f}、{-MIN_CHANGE_PP['low_fill_rough_dice']:.2f} 个百分点。",
              f"冻结权重的配对对照是同一权重的单遍。续训候选的配对对照是同初始权重、同步数的单遍续训加单遍推理。相对配对对照的粗框 Dice 还须至少提高 {MATCHED_MIN_PP:.2f} 个百分点。",
              f"三种子复验要求至少两次提升，最差一次最多降 0.50 个百分点，并且按相似图像组重抽样 {BOOTSTRAP_REPLICATES:,} 次所得 95% 区间下限大于零。续训首轮只检查种子 42，达标才追加种子 2026 和 3407。",
              "", *comparison_rows(phases), "", "## 多圈和少圈", "",
              f"难例是人工标注面积占贴合框不足 60% 的 {frozen['low_fill_images']} 张图。每张图分别计算多圈与少圈像素数占人工标注面积的比例。表中按图均值，再对实跑的种子取平均。",
              "", *error_rows(scores), "", "## 实测耗时", "", *timings(run_root)]
    environment = run_root / "environment.txt"
    if environment.is_file():
        lines += ["", "运行环境为 `" + " / ".join(environment.read_text(encoding="utf-8").splitlines()) + "`。"]
    failures = read_json(run_root / "failures.json")
    if failures:
        lines += ["", "运行异常", "", *[f"- `{arm}` · {' '.join(str(reason).splitlines())}" for arm, reason in sorted(failures.items())]]

    output.mkdir(parents=True, exist_ok=True)
    lines += ["", "## 同图同框的失败案例", ""]
    seed = str(SEEDS[0])
    available = [arm for arm, control in SAME_CHECKPOINT.items()
                 if seed in scores.get(arm, {}) and seed in scores.get(control, {})]
    illustrated = winner if winner in available else max(
        available, key=lambda arm: scores[arm][seed]["jitter"]["dice"] - scores[SAME_CHECKPOINT[arm]][seed]["jitter"]["dice"],
        default=None,
    )
    cases = draw_cases(run_root, data_root, output, illustrated) if illustrated else []
    if cases:
        role = "入选方案" if illustrated == winner else "种子 42 上同权重两遍相对单遍变化最大的已测方案，用于解释误差"
        lines += [f"图示为{NAMES[illustrated]}（{role}）。两列预测使用同一个种子 42 权重。示例按第一遍的错误方向和程度从难例中挑选。橙色代表多圈，蓝色代表少圈。", "",
                  "![原图、人工标注、第一遍和第二遍分割的同框对照](failure_comparison.jpg)", "",
                  "| 第一遍主要误差 | 图像 ID | 第一遍粗框 Dice | 第二遍粗框 Dice |", "| --- | --- | ---: | ---: |"]
        lines.extend(f"| {label} | `{image_id}` | {percent(first)} | {percent(second)} |"
                     for label, image_id, first, second in cases)
    else:
        lines.append("当前归档没有可绘制的配对掩码。")
    report = output / "report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(build_report(args.run_root, args.data_root, args.output))


if __name__ == "__main__":
    main()

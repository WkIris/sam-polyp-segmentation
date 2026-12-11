"""Build the local Chinese report and paired-mask figure for the six E3 trials."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ops.summarize_trials import ARM_CATEGORY, BOOTSTRAP_REPLICATES, MIN_CHANGE_PP, SEEDS, read_csv, row_key
from sam_polyp.data import load_sample, overlay, read_prompts


ARM_NAMES = {
    "baseline": "原 E3", "color_exchange": "颜色交换", "hard_background": "困难背景",
    "uncertain_points": "不确定点", "neck_norm": "颈部归一化", "hq_fusion": "浅深特征融合",
    "cosine": "余弦学习率", "combo": "两项组合",
}
STATUS = {
    "passes": "通过首轮门槛", "below_gate": "低于门槛", "failed": "失败",
    "confirmed": "通过复验", "incomplete": "复验不完整",
}
METHODS = {
    "color_exchange": ("训练时以 50% 概率借用另一张训练图的颜色统计，向其移动一半",
                       "SANet（MICCAI 2021）", "https://arxiv.org/html/2108.00882"),
    "hard_background": ("给框内最容易误分为息肉的背景像素增加惩罚",
                        "Focal Loss（ICCV 2017）", "https://arxiv.org/abs/1708.02002"),
    "uncertain_points": ("用 3,072 个不确定点和 1,024 个随机点计算 BCE，保留全图 Dice",
                         "PointRend（CVPR 2020）", "https://arxiv.org/abs/1912.08193"),
    "neck_norm": ("多训练编码器末端两个归一化层的 1,024 个参数",
                  "ASPS（MICCAI 2024）", "https://papers.miccai.org/miccai-2024/083-Paper4128.html"),
    "hq_fusion": ("融合早期轮廓和末端特征，给原掩码增加一张修正图",
                  "HQ-SAM（NeurIPS 2023）", "https://arxiv.org/abs/2306.01567"),
    "cosine": ("在五轮训练内把学习率从 1e-4 平滑降到 1e-5",
               "SGDR 的余弦退火（ICLR 2017）", "https://arxiv.org/abs/1608.03983"),
}
METRICS = ("dice", "iou", "boundary_iou")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}


def percent(value):
    return f"{100 * value:.2f}%" if value is not None else "—"


def points(value):
    return f"{value:+.2f}" if value is not None else "—"


def metric_cell(scores, condition):
    values = scores.get(condition, {})
    return " / ".join(percent(values.get(key)) for key in METRICS) if values else "—"


def score_folder(root, arm, seed):
    return root / "scores" / arm / str(seed)


def first_pass(root, screening):
    summaries = {"baseline": screening.get("baseline_seed42", {})}
    for arm in ARM_CATEGORY:
        selected = screening.get("screening", {}).get(arm, {})
        summaries[arm] = selected.get("scores", {})
    for arm in summaries:
        if not summaries[arm] and screening.get("screening", {}).get(arm, {}).get("status") != "failed":
            summaries[arm] = read_json(score_folder(root, arm, 42) / "summary.json")
    return summaries


def seed_table(root, result):
    confirmations = result.get("confirmation", {})
    if result.get("combo"):
        confirmations = {**confirmations, "combo": result["combo"]}
    baseline = {str(seed): read_json(score_folder(root, "baseline", seed) / "summary.json") for seed in SEEDS}
    if not confirmations and not all(baseline.values()):
        return ["没有三种子的完整配对结果。"]

    lines = ["| 方法 | 种子 42 | 种子 2026 | 种子 3407 | 粗框 Dice 均值 ± 标准差 | 相对 E3 变化（百分点） | 分组 95% 区间（百分点） | 复验 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for arm, detail in {"baseline": {"seed_scores": baseline}, **confirmations}.items():
        scores = detail.get("seed_scores") or {
            str(seed): read_json(score_folder(root, arm, seed) / "summary.json") for seed in SEEDS
        }
        values = [scores.get(str(seed), {}).get("jitter", {}).get("dice") for seed in SEEDS]
        center = f"{percent(mean(values))} ± {100 * stdev(values):.2f} 个百分点" if all(v is not None for v in values) else "—"
        interval = detail.get("rough_dice_bootstrap_95ci_pp")
        interval_text = f"[{points(interval[0])}, {points(interval[1])}]" if interval else "—"
        gain = detail.get("mean_changes_pp", {}).get("rough_dice")
        status = STATUS.get(detail.get("status"), "基线")
        cells = [ARM_NAMES[arm], *map(percent, values), center, points(gain), interval_text, status]
        lines.append("| " + " | ".join(cells) + " |")
    combo = result.get("combo", {}).get("against_best_single")
    if combo:
        best = ARM_NAMES[combo["arm"]]
        gain = points(combo["rough_dice_mean_change_pp"])
        lines += ["", f"组合比最好的单项（{best}）平均变化 {gain} 个百分点。"]
    return lines


def time_section(root, screening, confirmation):
    def history(path):
        return read_csv(path) if path.is_file() else []

    reference = history(root / "reference_history.csv")
    shortlist = screening.get("shortlist", [])
    planned = len(ARM_CATEGORY) + (2 * (1 + len(shortlist)) if shortlist else 0)
    if confirmation.get("combo_components"):
        planned += 3
    if reference:
        baseline_seconds = sum(float(row["total_seconds"]) for row in reference)
        estimate = f"按历史 E3 一组 {baseline_seconds / 60:.2f} 分钟估算，已触发阶段安排 {planned} 组新训练，约 {planned * baseline_seconds / 60:.1f} 分钟。"
    else:
        estimate = "下载内容中缺少历史 E3 计时，未计算同口径估算。"

    recorded = [(path, history(path)) for path in (root / "training").glob("*/*/history.csv")]
    recorded = [(path, rows) for path, rows in recorded if rows]
    lines = [estimate]
    if recorded:
        total = sum(float(row["total_seconds"]) for _, rows in recorded for row in rows)
        lines += [f"训练与轮次内验证实测 {total / 60:.2f} 分钟（{len(recorded)} 组有记录，合计 {sum(len(rows) for _, rows in recorded)} 轮）。",
                  "", "| 方法 | 种子 | 记录轮数 | 训练与轮次内验证（分钟） | 峰值显存（GiB） |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for path, rows in sorted(recorded):
            arm, seed = path.parent.parent.name, path.parent.name
            elapsed = sum(float(row["total_seconds"]) for row in rows) / 60
            peaks = [int(row["peak_allocated_mib"]) for row in rows if row.get("peak_allocated_mib") not in (None, "", "None")]
            peak = f"{max(peaks) / 1024:.2f}" if peaks else "—"
            lines.append(f"| {ARM_NAMES.get(arm, arm)} | {seed} | {len(rows)} | {elapsed:.2f} | {peak} |")
    else:
        lines.append("没有可读取的正式训练计时。")
    lines += ["", "计时取各轮日志中的记录，范围为训练与轮次内验证。试跑、最终 FP32 评测、排队、传输和账单按各自记录核对。种子 42 的原 E3 使用已有权重。"]
    return lines


def select_cases(baseline, candidate):
    """Pick on baseline errors alone so the figure does not select candidate wins."""
    cases = []
    for title, direction in (("Oversegmentation", 1), ("Undersegmentation", -1)):
        ranked = []
        for key, row in baseline.items():
            if key[2] != "jitter" or key not in candidate:
                continue
            fp, fn = int(row["fp_pixels"]), int(row["fn_pixels"])
            signed_bias = direction * (fp - fn)
            if signed_bias > 0:
                severity = (1 - float(row["dice"])) * signed_bias / (fp + fn)
                ranked.append((-severity, key))
        if ranked:
            cases.append((title, min(ranked)[1]))
    return cases


def read_mask(folder, row):
    relative = Path(row["mask_path"])
    if relative.anchor or ".." in relative.parts:
        raise ValueError(f"Invalid prediction path: {relative}")
    with Image.open(folder / relative) as source:
        mask = np.asarray(source.convert("L")) > 0
    digest = row.get("mask_sha256")
    if digest and hashlib.sha256(mask.tobytes()).hexdigest() != digest:
        raise ValueError(f"Prediction mask hash mismatch: {folder / relative}")
    return mask


def error_panel(image, mask, truth, box):
    result = overlay(image, mask & truth, box)
    for error, color in ((mask & ~truth, "#f16e52"), (~mask & truth, "#60a8ff")):
        alpha = Image.fromarray(np.where(error, 160, 0).astype(np.uint8))
        result = Image.composite(Image.new("RGB", image.size, color), result, alpha)
    ImageDraw.Draw(result).rectangle(box, outline="#ffce45", width=max(1, min(image.size) // 240))
    return result


def write_case_figure(root, data_root, output, comparator):
    folders = [score_folder(root, arm, 42) for arm in ("baseline", comparator)]
    if not (root / "val_prompts.csv").is_file() or not all((folder / "metrics.csv").is_file() for folder in folders):
        return []
    base, trial = [{row_key(row): row for row in read_csv(folder / "metrics.csv")} for folder in folders]
    if not base or not trial or not all("mask_path" in next(iter(rows.values())) for rows in (base, trial)):
        return []
    if base.keys() != trial.keys():
        raise ValueError("Cannot draw unpaired validation scores or different box prompts.")
    cases = select_cases(base, trial)
    if not cases:
        return []
    prompts = {(p.sample.image_id, p.sample.instance_id or "", p.condition, *p.box): p
               for p in read_prompts(root / "val_prompts.csv", data_root)}

    width, padding, gap, cell_height = 1516, 28, 14, 252
    cell_width = (width - 2 * padding - 3 * gap) // 4
    row_height = 318
    figure = Image.new("RGB", (width, 113 + len(cases) * row_height + 18), "#f3f5f6")
    draw = ImageDraw.Draw(figure)
    headline, body = ImageFont.load_default(size=32), ImageFont.load_default(size=19)
    draw.text((padding, 20), "E3  /  Fixed box comparisons", fill="#162633", font=headline)
    legend = (("#43c890", "Overlap with annotation"), ("#f16e52", "False positive"),
              ("#60a8ff", "Missed foreground"), ("#ffce45", "Same box prompt"))
    for idx, (color, label) in enumerate(legend):
        left = padding + idx * 262
        draw.rounded_rectangle((left, 66, left + 18, 84), radius=4, fill=color)
        draw.text((left + 26, 62), label, fill="#425967", font=body)

    rows = []
    for index, (label, key) in enumerate(cases):
        prompt = prompts[key]
        image, truth = load_sample(prompt.sample)
        predictions = [read_mask(folder, scores[key]) for folder, scores in zip(folders, (base, trial))]
        if any(mask.shape != truth.shape for mask in predictions):
            raise ValueError(f"Prediction shape mismatch for {prompt.sample.image_id}")
        original = image.copy()
        ImageDraw.Draw(original).rectangle(prompt.box, outline="#ffce45", width=max(1, min(image.size) // 240))
        panels = [original, overlay(image, truth, prompt.box)]
        panels.extend(error_panel(image, mask, truth, prompt.box) for mask in predictions)
        row_top = 111 + index * row_height
        draw.text((padding, row_top), f"{label}   |   {prompt.sample.image_id}", fill="#162633", font=body)
        for column, (title, panel) in enumerate(zip(("Image", "Annotation", "E3 baseline", comparator), panels)):
            left = padding + column * (cell_width + gap)
            top = row_top + 32
            draw.rounded_rectangle((left, top, left + cell_width, top + cell_height), radius=6, fill="#18242c")
            panel.thumbnail((cell_width, cell_height), Image.Resampling.LANCZOS)
            figure.paste(panel, (left + (cell_width - panel.width) // 2, top + (cell_height - panel.height) // 2))
            draw.text((left + 1, top + cell_height + 7), title, font=body, fill="#233846")
        rows.append((label, prompt.sample.image_id, base[key], trial[key]))
    figure.save(output / "failure_comparison.jpg", quality=94, subsampling=0)
    return rows


def build_report(run_root, data_root, output):
    output.mkdir(parents=True, exist_ok=True)
    screen = read_json(run_root / "screen.json")
    confirmation = read_json(run_root / "confirm.json")
    combo = read_json(run_root / "combo.json")
    result = combo or confirmation
    first = first_pass(run_root, screen)
    winner = result.get("winner", "baseline")
    validation = screen.get("validation", {})
    image_count = validation.get("images", first["baseline"].get("jitter", {}).get("count"))
    scope = f"Kvasir-SEG 的 {image_count} 张固定验证图" if image_count is not None else "Kvasir-SEG 固定验证集"
    verdict = (f"验证候选为 **{ARM_NAMES[winner]}**。" if winner != "baseline"
               else "**保留原 E3** 作为息肉候选。" if result else "原 E3 暂作对照，复验尚未汇总。")
    if confirmation.get("combo_components") and not combo:
        verdict += "组合复验待汇总。"
    lines = ["# E3 六项改进验证报告", "", verdict,
             f"本轮结论基于{scope}。正式测试集继续留待最终评测。通用能力等待同协议 COCO 评测。",
             "", "## 首轮结果", "",
             "每项从同一份 SAM ViT-B 起跑，使用相同的训练划分、框扰动和五轮训练。每组只替换一项设置。用训练验证粗框 Dice 选轮次，再以 FP32 复测同一批贴合框和粗框。",
             "", "| 方法 | 贴合框 Dice / IoU / 边界 IoU | 粗框 Dice / IoU / 边界 IoU | 粗框 Dice 变化（百分点） | 低填充粗框 Dice 变化（百分点） | 首轮结果 |",
             "| --- | ---: | ---: | ---: | ---: | --- |"]
    base_dice = first["baseline"].get("jitter", {}).get("dice")
    for arm, scores in first.items():
        selection = screen.get("screening", {}).get(arm, {})
        changes = selection.get("changes_pp", {})
        rough_dice = scores.get("jitter", {}).get("dice")
        change = changes.get("rough_dice")
        if change is None and rough_dice is not None and base_dice is not None:
            change = 100 * (rough_dice - base_dice)
        status = STATUS.get(selection.get("status"), "参照" if arm == "baseline" else "有结果" if scores else "无结果")
        cells = (ARM_NAMES[arm], metric_cell(scores, "exact"), metric_cell(scores, "jitter"), points(change),
                 points(changes.get("low_fill_rough_dice")), status)
        lines.append("| " + " | ".join(cells) + " |")

    gates = screen.get("minimum_changes_pp", MIN_CHANGE_PP)
    group_count = validation.get("groups")
    fill_count = validation.get("low_fill_images")
    extra = f"（{fill_count} 张）" if fill_count is not None else ""
    lines += ["", "## 选模与复验", "",
              f"首轮要求相对对应的 E3 粗框 Dice 至少 {points(gates['rough_dice'])} 个百分点，同时贴合框 Dice、粗框边界 IoU、低填充图粗框 Dice 分别至少 {points(gates['exact_dice'])}、{points(gates['rough_boundary_iou'])}、{points(gates['low_fill_rough_dice'])} 个百分点。低填充图的标注前景占贴合框面积小于 60%{extra}。",
              f"首轮最多保留两个达标项。复验使用种子 42、2026 和 3407 的同种子对照，均值达到相同门槛，至少两次提升，最差一次不低于 −0.50 个百分点。粗框 Dice 的配对区间按相似图像组重抽样 {screen.get('group_bootstrap_replicates', BOOTSTRAP_REPLICATES):,} 次，下限须大于零。",
              "只有两个不同类别的单项均通过复验才尝试组合。组合还须比最佳单项平均提高至少 0.20 个百分点，且至少两个种子占优。", ""]
    if group_count is not None:
        lines.extend([f"验证图来自 {group_count} 个相似图像组。", ""])
    if validation.get("prompts_sha256"):
        lines.extend([f"固定提示表 SHA-256 为 `{validation['prompts_sha256']}`。", ""])
    shortlist = screen.get("shortlist", [])
    if screen:
        lines.extend([f"进入复验的单项为 {'、'.join(ARM_NAMES[arm] for arm in shortlist) if shortlist else '无'}。", ""])
    lines.extend(seed_table(run_root, result))

    comparators = [arm for arm in ARM_CATEGORY if first[arm].get("jitter", {}).get("dice") is not None]
    comparator = winner if winner != "baseline" else max(
        comparators, key=lambda arm: first[arm]["jitter"]["dice"], default=None,
    )
    lines += ["", "## 同图同框的失败案例", ""]
    cases = write_case_figure(run_root, data_root, output, comparator) if comparator else []
    if cases:
        reason = "最终入选项" if winner != "baseline" else "首轮粗框 Dice 最高的已测候选，仅用于图示对照"
        lines += [f"图中比较原 E3 和{ARM_NAMES[comparator]}（{reason}），均使用种子 42。样例依据原 E3 的误差方向与程度挑选。橙色是多圈，蓝色是少圈，黄色是两组共用的提示框。", "",
                  "![原图、人工标注、原 E3 与候选掩码的同图同框比较](failure_comparison.jpg)", "",
                  "| 失败类型 | 图像 ID | 原 E3 粗框 Dice | 候选粗框 Dice |",
                  "| --- | --- | ---: | ---: |"]
        for label, image_id, reference, candidate in cases:
            case = "多圈背景" if label == "Oversegmentation" else "少圈前景"
            lines.append(f"| {case} | `{image_id}` | {percent(float(reference['dice']))} | {percent(float(candidate['dice']))} |")
    else:
        lines.append("现有下载资料未提供可生成同图同框图示的预测。")

    lines += ["", "## 耗时与运行记录", "", *time_section(run_root, screen, confirmation)]
    environment = run_root / "environment.txt"
    if environment.is_file():
        lines.extend(["", "云端环境记录为 `" + " / ".join(environment.read_text(encoding="utf-8").splitlines()) + "`。"])
    failures = read_json(run_root / "failures.json")
    for key in (result or screen).get("failed_runs", []):
        failures.setdefault(key, "运行记录中缺少具体错误信息。")
    if failures:
        lines += ["", "运行失败明细", ""]
        lines.extend(f"- `{key}` · {str(reason).replace(chr(10), ' ')}" for key, reason in sorted(failures.items()))
    elif (run_root / "failures.json").is_file() or result or screen:
        lines += ["", "本轮记录里没有失败的训练或评分任务。"]
    else:
        lines += ["", "运行失败明细尚未汇总。"]

    lines += ["", "## 方法与出处", "", "每项为适配到现有框提示任务的单因素改动。", "",
              "| 方法 | 这次做的改动 | 论文 |", "| --- | --- | --- |"]
    for arm, (description, citation, url) in METHODS.items():
        lines.append(f"| {ARM_NAMES[arm]} | {description} | [{citation}]({url}) |")
    path = output / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(build_report(args.run_root, args.data_root, args.output))


if __name__ == "__main__":
    main()

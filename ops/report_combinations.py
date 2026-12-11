"""Summarize the E3 combination runs and draw paired low-fill failure examples."""

import argparse
from pathlib import Path
from statistics import mean, stdev

from PIL import Image, ImageDraw, ImageFont

from ops.report_trials import (
    ARM_NAMES, STATUS, error_panel, metric_cell, percent, points, read_json,
    read_mask, score_folder, select_cases,
)
from ops.summarize_trials import (
    BOOTSTRAP_REPLICATES, COMBO_MIN_CHANGE_PP, MIN_CHANGE_PP, SEEDS,
    read_csv, read_protocol, row_key,
)
from sam_polyp.data import load_sample, overlay, read_prompts


REFERENCES = ("baseline", "cosine", "neck_norm")
CANDIDATES = ("cosine_neck", "low_fill", "cosine_low_fill")
NAMES = ARM_NAMES | {
    "cosine_neck": "余弦 + 颈部归一化", "low_fill": "低填充加权",
    "cosine_low_fill": "余弦 + 低填充加权",
}


def arm_scores(screen):
    refs = screen.get("references_seed42", {})
    return {
        "baseline": screen["baseline_seed42"],
        "cosine": refs.get("cosine", {}),
        "neck_norm": refs.get("neck_norm", {}),
        **{arm: screen.get("screening", {}).get(arm, {}).get("scores", {}) for arm in CANDIDATES},
    }


def score_table(screen, scores):
    lines = ["| 方法 | 贴合框 Dice / IoU / 边界 IoU | 粗框 Dice / IoU / 边界 IoU | 粗框 Dice 变化（百分点） | 首轮结果 |",
             "| --- | ---: | ---: | ---: | --- |"]
    base = scores["baseline"]["jitter"]["dice"]
    for arm, result in scores.items():
        rough = result.get("jitter", {}).get("dice")
        row = screen.get("screening", {}).get(arm, {})
        gain = row.get("changes_pp", {}).get("rough_dice")
        if gain is None and rough is not None:
            gain = 100 * (rough - base)
        if arm in REFERENCES:
            status = STATUS.get(result.get("status"), "已有结果" if result else "无结果")
        else:
            status = {**STATUS, "missing_constituent": "缺少组成单项成绩"}.get(row.get("status"), "无结果")
        lines.append(f"| {NAMES[arm]} | {metric_cell(result, 'exact')} | {metric_cell(result, 'jitter')} | {points(gain)} | {status} |")
    return lines


def difficult_table(scores):
    lines = ["| 方法 | 难例粗框 Dice | 贴合框多圈 / 少圈 | 粗框多圈 / 少圈 |",
             "| --- | ---: | ---: | ---: |"]
    for arm, result in scores.items():
        errors = result.get("normalized_errors", {})
        values = [percent(result.get("low_fill_jitter_dice"))]
        for condition in ("low_fill_exact", "low_fill_jitter"):
            ratios = errors.get(condition, {})
            values.append(" / ".join(percent(ratios.get(key)) for key in ("fp_over_gt", "fn_over_gt")))
        lines.append("| " + " | ".join((NAMES[arm], *values)) + " |")
    return lines


def selection_section(screen, confirm, run_root, reference_root):
    gates = screen.get("minimum_changes_pp", MIN_CHANGE_PP)
    lines = [f"首轮要求相对原 E3 的粗框 Dice 至少提高 {gates['rough_dice']:.2f} 个百分点。贴合框 Dice、粗框边界 IoU、难例粗框 Dice 最多分别下降 {-gates['exact_dice']:.2f}、{-gates['rough_boundary_iou']:.2f}、{-gates['low_fill_rough_dice']:.2f} 个百分点。",
             f"两项组合还须在种子 42 的粗框 Dice 上比组成它的较强单项高至少 {COMBO_MIN_CHANGE_PP:.2f} 个百分点。",
             "首轮最多保留一个新方案。复验用三种子的同种子 E3 对照，四项平均变化达到同一门槛。至少两个种子提升，最差一个不低于 −0.50 个百分点，分组抽样的 95% 区间下限大于零。组合对组成单项的检验限于首轮种子 42。",
             ""]
    for arm in ("cosine_neck", "cosine_low_fill"):
        against = screen.get("screening", {}).get(arm, {}).get("against_best_constituent")
        if against:
            lines.append(f"- {NAMES[arm]}首轮相对{NAMES[against['arm']]}的粗框 Dice 变化为 {points(against['rough_dice_change_pp'])} 个百分点。")
    shortlist = screen.get("shortlist", [])
    if not shortlist:
        return [*lines, "", "首轮没有达到复验标准的新方案。"]
    arm = shortlist[0]
    detail = confirm.get("confirmation", {}).get(arm, {})
    lines.extend(["", f"首轮进入复验的方案为 **{NAMES[arm]}**。"])
    if not detail:
        return [*lines, "三种子复验尚未汇总。"]
    interval = detail.get("rough_dice_bootstrap_95ci_pp")
    if interval is None:
        missing = "、".join(map(str, detail.get("failed_pair_seeds", [])))
        suffix = f"。缺少完整配对的种子为 {missing}" if missing else ""
        return [*lines, f"复验状态为{STATUS.get(detail.get('status'), '不完整')}{suffix}。"]

    baseline = []
    for seed in SEEDS:
        value = (detail.get("baseline_seed_scores", {}).get(str(seed))
                 or read_json(score_folder(run_root, "baseline", seed) / "summary.json")
                 or read_json(score_folder(reference_root, "baseline", seed) / "summary.json"))
        baseline.append(value.get("jitter", {}).get("dice"))
    per_seed = detail.get("seed_scores", {})
    candidate = [per_seed.get(str(seed), {}).get("jitter", {}).get("dice") for seed in SEEDS]
    paired = detail.get("seed_changes_pp", {})
    gains = [paired.get(str(seed), {}).get("rough_dice") for seed in SEEDS]
    lines += ["", "| 粗框 Dice | 种子 42 | 种子 2026 | 种子 3407 |", "| --- | ---: | ---: | ---: |"]
    for name, values, format_value in (("原 E3", baseline, percent), (NAMES[arm], candidate, percent),
                                        ("变化（百分点）", gains, points)):
        lines.append("| " + " | ".join((name, *map(format_value, values))) + " |")
    variation = f"粗框 Dice 均值 {percent(mean(candidate))}，样本标准差 {100 * stdev(candidate):.2f} 个百分点。" if all(v is not None for v in candidate) else ""
    gain = detail["mean_changes_pp"]["rough_dice"]
    resamples = screen.get("group_bootstrap_replicates", BOOTSTRAP_REPLICATES)
    lines.extend(["", f"{variation}三种子平均配对变化 {points(gain)} 个百分点，按相似图像组抽样 {resamples:,} 次得到的 95% 区间为 [{points(interval[0])}, {points(interval[1])}] 个百分点。复验状态为{STATUS.get(detail.get('status'), '未知')}。"])
    return lines


def duration_section(root, reference_root, screen):
    recorded = [(path, read_csv(path)) for path in sorted((root / "training").glob("*/*/history.csv"))]
    recorded = [(path, rows) for path, rows in recorded if rows]
    ref_path = reference_root / "reference_history.csv"
    lines = []
    if ref_path.is_file():
        historic = sum(float(row["total_seconds"]) for row in read_csv(ref_path)) / 60
        planned = len(CANDIDATES)
        if screen.get("shortlist"):
            planned += 2 * (len(SEEDS) - 1)
        lines += [f"按历史 E3 一组 {historic:.2f} 分钟估算，本轮安排的 {planned} 组新训练约需 {historic * planned:.1f} 分钟。首轮三组参照复用已有权重。", ""]
    if not recorded:
        return [*lines, "未找到可读取的新训练计时。"]
    minutes = [sum(float(row["total_seconds"]) for row in rows) / 60 for _, rows in recorded]
    lines += [f"本轮训练与轮次内验证共记录 {sum(minutes):.2f} 分钟。计时范围为正式记录轮次，试跑、最终 FP32 评分和文件传输另计。", "",
              "| 方案 | 种子 | 已记录轮数 | 分钟 | 峰值显存（GiB） |", "| --- | ---: | ---: | ---: | ---: |"]
    for (path, rows), duration in zip(recorded, minutes):
        arm, seed = path.parent.parent.name, path.parent.name
        memory = [int(r["peak_allocated_mib"]) for r in rows if r.get("peak_allocated_mib") not in (None, "", "None")]
        peak = f"{max(memory) / 1024:.2f}" if memory else "—"
        lines.append(f"| {NAMES.get(arm, arm)} | {seed} | {len(rows)} | {duration:.2f} | {peak} |")
    return lines


def render_failure_comparison(root, reference_root, data_root, output, candidate):
    base = score_folder(reference_root, "baseline", 42)
    new = score_folder(root, candidate, 42)
    manifest = root / "val_prompts.csv"
    groups = root / "val_groups.csv"
    if not groups.is_file():
        groups = reference_root / "val_groups.csv"
    if not all(path.is_file() for path in (manifest, groups, base / "metrics.csv", new / "metrics.csv")):
        return []
    protocol = read_protocol(manifest, groups)
    low_fill = {protocol.keys[index] for index in protocol.low_fill}
    base_rows = {row_key(row): row for row in read_csv(base / "metrics.csv")}
    new_rows = {row_key(row): row for row in read_csv(new / "metrics.csv")}
    if list(base_rows) != protocol.keys or list(new_rows) != protocol.keys:
        raise ValueError("The archived scores use different image IDs or boxes than the frozen prompts.")
    cases = select_cases({key: row for key, row in base_rows.items() if key in low_fill}, new_rows)
    if not cases:
        return []
    prompts = {(p.sample.image_id, p.sample.instance_id or "", p.condition, *p.box): p
               for p in read_prompts(manifest, data_root)}

    width, margin, gap, tile_height = 1496, 24, 12, 264
    tile_width = (width - 2 * margin - 3 * gap) // 4
    row_height = tile_height + 68
    figure = Image.new("RGB", (width, 112 + len(cases) * row_height), "#f1f4f5")
    draw = ImageDraw.Draw(figure)
    heading, regular = ImageFont.load_default(size=33), ImageFont.load_default(size=19)
    draw.text((margin, 16), "Low-fill polyp cases", fill="#172630", font=heading)
    for index, (color, label) in enumerate((("#32c88c", "Overlap"), ("#f16e52", "Extra pixels"),
                                            ("#60a8ff", "Missed pixels"), ("#ffce45", "Shared box"))):
        left = margin + index * 194
        draw.rounded_rectangle((left, 63, left + 16, 79), fill=color, radius=3)
        draw.text((left + 24, 59), label, fill="#344a58", font=regular)
    details = []
    for index, (label, key) in enumerate(cases):
        prompt = prompts[key]
        image, truth = load_sample(prompt.sample)
        predictions = (read_mask(base, base_rows[key]), read_mask(new, new_rows[key]))
        if any(prediction.shape != truth.shape for prediction in predictions):
            raise ValueError(f"Prediction dimensions differ for {prompt.sample.image_id}")
        original = image.copy()
        ImageDraw.Draw(original).rectangle(prompt.box, outline="#ffce45", width=max(1, min(image.size) // 240))
        panels = [original, overlay(image, truth, prompt.box),
                  *(error_panel(image, pred, truth, prompt.box) for pred in predictions)]
        y = 103 + index * row_height
        draw.text((margin, y), f"{label}  |  {prompt.sample.image_id}", fill="#172630", font=regular)
        labels = ("Image", "Human annotation", "E3 baseline", candidate.replace("_", " "))
        for column, (title, panel) in enumerate(zip(labels, panels)):
            x, top = margin + column * (tile_width + gap), y + 29
            draw.rounded_rectangle((x, top, x + tile_width, top + tile_height), fill="#18242c", radius=5)
            panel.thumbnail((tile_width, tile_height), Image.Resampling.LANCZOS)
            figure.paste(panel, (x + (tile_width - panel.width) // 2, top + (tile_height - panel.height) // 2))
            draw.text((x, top + tile_height + 7), title, fill="#263c49", font=regular)
        details.append(("多圈" if label == "Oversegmentation" else "少圈", prompt.sample.image_id,
                        float(base_rows[key]["dice"]), float(new_rows[key]["dice"])))
    figure.save(output / "failure_comparison.jpg", quality=94, subsampling=0)
    return details


def build_report(run_root, reference_root, data_root, output):
    screen = read_json(run_root / "screen.json")
    if not screen:
        raise FileNotFoundError(f"Missing screening record at {run_root / 'screen.json'}")
    confirm = read_json(run_root / "confirm.json")
    scores = arm_scores(screen)
    winner = confirm.get("winner")
    validation = screen["validation"]
    verdict = ("**保留原 E3** 作为息肉候选。" if winner == "baseline" else
               f"验证候选为 **{NAMES[winner]}**。" if winner else "复验结论尚未汇总。")
    lines = ["# E3 组合与难例加权实验", "", verdict,
             f"使用 Kvasir-SEG 的 {validation['images']} 张固定验证图，来自 {validation['groups']} 个相似图像组。正式测试和通用分割评测由后续同协议对照确认。",
             "", "## 六组固定验证结果", "",
             "前三组沿用前一轮已校验的评测记录。新方案从同一版 SAM ViT-B 开始，以原有的 700 张训练图各跑五轮。六组均使用种子 42 权重、相同的框和原图尺寸，按同一规则做 FP32 评测。", "",
             *score_table(screen, scores), "", "## 难例表现", "",
             f"难例是人工标注面积占贴合框不足 60% 的 {validation['low_fill_images']} 张固定图片。先把每张图的多圈和少圈像素数各除以该图人工标注面积，再对这些比例取平均。比例越小越好。", "",
             *difficult_table(scores), "", "## 选模", "", *selection_section(screen, confirm, run_root, reference_root)]
    if validation.get("prompts_sha256"):
        lines += ["", f"固定提示表 SHA-256 为 `{validation['prompts_sha256']}`。"]

    observed = [arm for arm in CANDIDATES if scores[arm].get("jitter", {}).get("dice") is not None]
    candidate = winner if winner in CANDIDATES else max(observed, key=lambda arm: scores[arm]["jitter"]["dice"], default=None)
    output.mkdir(parents=True, exist_ok=True)
    cases = render_failure_comparison(run_root, reference_root, data_root, output, candidate) if candidate else []
    lines += ["", "## 同图同框的失败案例", ""]
    if cases:
        role = "复验入选方案" if candidate == winner else "首轮粗框 Dice 最高的新方案，仅作案例对照"
        lines += [f"原 E3 与{NAMES[candidate]}（{role}）使用相同粗框和种子 42 权重。示例按 E3 的错误方向和严重程度从难例中选出。橙色标出多圈，蓝色标出少圈。", "",
                  "![原图、人工标注、原 E3 和新方案的同图同框对照](failure_comparison.jpg)", "",
                  "| 主要错误 | 图像 ID | 原 E3 粗框 Dice | 新方案粗框 Dice |", "| --- | --- | ---: | ---: |"]
        lines.extend(f"| {label} | `{image_id}` | {percent(base)} | {percent(new)} |" for label, image_id, base, new in cases)
    else:
        lines.append("目前的归档未提供可绘制的配对掩码。")

    lines += ["", "## 耗时与运行记录", "", *duration_section(run_root, reference_root, screen)]
    failures = read_json(run_root / "failures.json")
    for failed in (confirm or screen).get("failed_runs", []):
        failures.setdefault(failed, "具体原因见运行日志。")
    if failures:
        lines.extend(["", *[f"- `{arm}` · {' '.join(str(reason).splitlines())}" for arm, reason in sorted(failures.items())]])
    lines += ["", "## 本轮改动与出处", "",
              "- 低填充加权是本组改动。训练时只用训练集标注识别低填充图，给予 1.5 倍相对权重，并把全训练集平均权重归一为 1。每张训练图每轮仍出现一次。",
              "- 余弦方案把学习率从 `1e-4` 平滑降至 `1e-5`。两种组合分别把它与颈部归一化或低填充加权一起训练。[SGDR 原论文](https://arxiv.org/abs/1608.03983)",
              "- 颈部归一化多训练编码器末端两个归一化层的 1,024 个参数。[ASPS 原论文](https://papers.miccai.org/miccai-2024/083-Paper4128.html)"]
    report = output / "report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--reference-root", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(build_report(args.run_root, args.reference_root, args.data_root, args.output))


if __name__ == "__main__":
    main()

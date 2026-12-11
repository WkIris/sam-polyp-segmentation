"""Write the Chinese continuation and wider-box validation report."""

import argparse
import json
from pathlib import Path
from statistics import mean

from ops.run_trials import rows


LABELS = {
    "e3": "原 E3",
    "combo": "余弦 + 末端归一化",
    "continued": "组合版单遍续训",
    "e3_continued": "原 E3 等预算续训",
    "loose": "松框训练",
}
SEED_COLUMNS = ("42", "2026", "3407")


def read_scores(root, tree, metric):
    results = {}
    for path in sorted((root / tree).glob("*/*/summary.json")):
        arm, seed = path.parent.parent.name, path.parent.name
        summary = json.loads(path.read_text(encoding="utf-8"))
        results.setdefault(arm, {})[seed] = {label: value[metric] * 100 for label, value in summary.items()}
    return results


def dice(value):
    return "—" if value is None else f"{value:.2f}%"


def matched_mean(scores, arm, control, condition):
    first, second = scores[arm], scores[control]
    return mean(first[seed][condition] - second[seed][condition] for seed in first.keys() & second.keys())


def build_report(root, output):
    first = json.loads((root / "screen.json").read_text(encoding="utf-8"))
    last = json.loads((root / "confirm.json").read_text(encoding="utf-8"))
    results = read_scores(root, "scores", "dice")
    boundary = read_scores(root, "scores", "boundary_iou")
    pressure = read_scores(root, "stress_scores", "dice")
    lines = ["# E3 单遍续训与松框训练对照", "",
             "固定使用 150 张 Kvasir-SEG 验证图，保留原有正式测试划分。三份已有候选供 B 先做同协议验证，表中继续跟踪新的训练结果。",
             "", "## 息肉分割主表", "",
             "| 方法 | 种子 42 粗框 Dice | 种子 2026 | 种子 3407 | 配对比原 E3（百分点） |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for arm in LABELS:
        scores = results.get(arm)
        if scores:
            cells = [dice(scores.get(seed, {}).get("jitter")) for seed in SEED_COLUMNS]
            difference = matched_mean(results, arm, "e3", "jitter")
            lines.append(f"| {LABELS[arm]} | {' | '.join(cells)} | {difference:+.2f} |")
    by_seed = {seed: results["continued"][seed]["jitter"] - results["e3"][seed]["jitter"] for seed in SEED_COLUMNS}
    lines += ["", (f"组合版单遍续训比自己的起点平均变化 {matched_mean(results, 'continued', 'combo', 'jitter'):+.2f} 个百分点，"
                    f"相对原 E3 的粗框边界 IoU 平均变化 {matched_mean(boundary, 'continued', 'e3', 'jitter'):+.2f} 个百分点。"),
              "单遍续训相对原 E3 的各种子变化为 " + "、".join(f"{value:+.2f}" for value in by_seed.values()) + " 个百分点。"]
    continued = last["canonical"]["continued_vs_e3"]
    interval = continued.get("rough_dice_bootstrap_95ci_pp")
    if interval:
        lines.append(f"按相似图像组抽样的配对 95% 区间为 [{interval[0]:+.2f}, {interval[1]:+.2f}] 个百分点。")
    lines.extend([f"单遍续训{'通过' if first['continue_to_control'] else '未通过'}原有三种子选模门槛。", ""])
    if "e3_continued" in results:
        lines += [f"两组续训使用同样的三轮预算，组合起点的续训比原 E3 起点的续训平均变化 "
                  f"{matched_mean(results, 'continued', 'e3_continued', 'jitter'):+.2f} 个百分点。", ""]
    lines += ["## 松框压力测试", "",
              "从同一个组合版权重起步，每轮 700 张图，固定学习率 `1e-5` 续训三轮。普通续训使用现有扰动框。松框训练有 25% 的训练样例将框的四边分别随机外扩 10%–25%。压力测试的两套框各固定外扩 15% 和 30%。",
              "", "| 种子 | 普通续训 15% / 30% Dice | 松框训练 15% / 30% Dice | 两套平均变化（百分点） |",
              "| ---: | ---: | ---: | ---: |"]
    for seed in SEED_COLUMNS:
        ordinary = pressure["continued"].get(seed)
        loose = pressure["loose"].get(seed)
        if ordinary and loose:
            geometry = ("loose15", "loose30")
            values = [" / ".join(dice(control[name]) for name in geometry) for control in (ordinary, loose)]
            delta = mean(loose[name] - ordinary[name] for name in geometry)
            lines.append(f"| {seed} | {' | '.join(values)} | {delta:+.2f} |")
    lines += ["", (f"种子 42 上，松框训练相对普通续训的原贴合框 Dice 变化为 "
                    f"{results['loose']['42']['exact'] - results['continued']['42']['exact']:+.2f}，"
                    f"原粗框 Dice 变化为 {results['loose']['42']['jitter'] - results['continued']['42']['jitter']:+.2f} 个百分点。"),
              f"{'已按门槛追加两个种子。' if first['continue_loose'] else '首轮未通过压力测试门槛，因此未触发追加种子。'}", "",
              "压力测试要求两套模拟松框平均提高至少 1.00 个百分点，同时原贴合框和粗框 Dice 各最多下降 0.50 个百分点。", ""]
    if "confirmation" in last["stress"]:
        change = last["stress"]["confirmation"]["mean_changes_pp"]
        classification = last["stress"]["classification"]
        descriptions = {"all_conditions": "通过松框复查和原 E3 选模门槛，列入 B 的正式候选池。",
                        "pressure_only": "通过松框复查，可作为专项候选交给 B。原 E3 仍作主模型。",
                        "below_gate": "未通过三种子松框复查。首轮结果作为对照保留。"}
        lines += [f"三种子平均变化为外扩 15% 时 {change['loose15_dice']:+.2f}、外扩 30% 时 "
                  f"{change['loose30_dice']:+.2f}，两档合计平均 {change['pressure_dice']:+.2f} 个百分点。",
                  f"原贴合框和粗框的平均变化分别为 {change['exact_dice']:+.2f} 和 "
                  f"{change['jitter_dice']:+.2f} 个百分点。{descriptions[classification]}", ""]
    lines += ["## 运行与交接", ""]
    histories = [file for file in (root / "training").glob("*/*/history.csv") if not (file.parent / "reused.json").exists()]
    training_minutes = sum(float(row["total_seconds"]) for path in histories for row in rows(path)) / 60
    lines += [f"本轮新训练 {len(histories)} 组，正式训练和轮次内验证合计 {training_minutes:.2f} 分钟。种子 42 的普通续训复用上一轮已核验的权重和成绩。",
              "B 用同一份 COCO 验证图、标注和提示表比较候选，再共同锁定正式测试权重。 [已有候选记录](SAM_候选记录与B验证_20261130.md)", "",
              "本文的松框训练借鉴了针对息肉的提示扰动实验。 [PP-SAM 原论文](https://openaccess.thecvf.com/content/CVPR2024W/DEF-AI-MIA/html/Rahman_PP-SAM_Perturbed_Prompts_for_Robust_Adaption_of_Segment_Anything_Model_CVPRW_2024_paper.html)"]
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build_report(args.run_root, args.output)


if __name__ == "__main__":
    main()

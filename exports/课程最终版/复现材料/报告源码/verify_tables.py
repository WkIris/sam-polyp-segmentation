"""核对报告中采用的正式成绩、历史验证表和两幅统计图。只用 Python 标准库。"""
import csv
import json
import re
import statistics as st
import zipfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
RECORDS = HERE.parent / "正式与历史对照"


def require(ok, detail):
    if not ok:
        raise ValueError(str(detail))


def rows(name, archive=None):
    if archive is None:
        data = (RECORDS / name).read_bytes()
    else:
        [entry] = [path for path in archive.namelist() if path.endswith("/" + name)]
        data = archive.read(entry)
    return list(csv.DictReader(data.decode("utf-8-sig").splitlines()))


def match(data, **filters):
    return [row for row in data if all(row[k] == v for k, v in filters.items())]


def one(data, **filters):
    [r] = match(data, **filters)
    return r


def pct(data, key, **filters):
    return 100 * st.mean(float(r[key]) for r in match(data, **filters))


def signed(x):
    return f"{float(x):+.2f}".replace("-", "−")


def interval(r, keys=("low95_pp", "high95_pp")):
    return "［" + "，".join(signed(r[k]) for k in keys) + "］"


def natural(data):
    return [
        pct(data, "iou", dataset="COCO", condition="jitter"),
        pct(data, "iou", dataset="COCO", condition="jitter", area_group="small"),
        pct(data, "iou", dataset="COCO", condition="point1"),
    ]


def read_tables():
    text = (HERE / "实验报告.md").read_text(encoding="utf-8-sig")
    blocks = re.findall(r"^\*\*表 ([A-Z]?\d+)[^\n]+\n\n((?:\|[^\n]+\n)+)", text, re.M)
    return {
        table: [[x.strip().replace("**", "") for x in line.strip("|").split("|")]
                for line in data.splitlines()[2:]]
        for table, data in blocks
    }


def verify(records):
    tables = read_tables()
    checked = {}

    def check(table, index, expected):
        tail = [x if isinstance(x, str) else f"{x:.2f}" for x in expected]
        obs = tables[table][index][-len(tail):]
        require(obs == tail, (table, index + 1, "报告", obs, "源数据", tail))
        checked[table] = checked.get(table, 0) + len(tail)

    corners = rows("五模型验证复核.csv")
    for i, model in enumerate(("E0", "E1", "E2", "E3", "E4")):
        data = match(rows(model + "/metrics.csv", records), condition="jitter")
        require(len(data) == 150, model)
        check("2", i, [pct(data, "dice"), pct(data, "boundary_iou"), pct(corners, "check_dice", arm=model)])

    official = match(rows("official.csv"), condition="jitter")
    for i, model in enumerate(("E0", "E3", "E3_control", "E4_replay")):
        check("3", i, [100 * float(one(official, model=model, dataset=d)[k])
                       for d in ("Kvasir", "COCO") for k in ("dice", "iou")])

    paired = rows("paired_stats.csv")
    for i, cond in enumerate(("jitter", "loose15", "loose30")):
        r = one(paired, model_A="E4_loose", model_B="matched_control", condition=cond)
        check("4", i, [float(r["B_pct"]), float(r["A_pct"]), signed(r["delta_pp"]),
                       interval(r), r["better"] + " / " + r["worse"]])

    threshold = match(rows("阈值对照.csv"), condition="loose30")
    require(len(threshold) == 150, "表 5")
    for i, method in enumerate(("control_default", "control_tuned", "loose_default")):
        results = []
        for r in threshold:
            tp = int(r[method + "_tp"])
            fp = int(r[method + "_fp"])
            gt = int(r["gt_pixels"])
            results.append((tp / gt, tp / (tp + fp), 2 * tp / (gt + tp + fp)))
        check("5", i, [st.mean(col) * 100 for col in zip(*results)])
    for i, method in enumerate(("random", "hard"), 3):
        data = match(rows(method + ".csv", records), dataset="Kvasir", condition="loose30")
        check("5", i, [pct(data, key) for key in ("recall", "precision", "dice")])

    controls = ["E0", "E3", "E4_sealed"]
    wise = ["E0"] + ["WiSE_E3_a0." + n for n in "2468"] + controls[1:]
    natural_ious = {}
    for i, model in enumerate(wise):
        data = rows(model + "_per_sample.csv", records)
        natural_ious[model] = natural(data)
        check("B2", i, [pct(data, "dice", dataset="Kvasir", condition="jitter"), *natural_ious[model]])
    for i, (subset, cond) in enumerate((("all", "jitter"), ("small", "jitter"), ("all", "point1"))):
        r = one(paired, model_A="E4_sealed", model_B="E0", dataset="COCO", subset=subset, condition=cond)
        check("6", i, [natural_ious[m][i] for m in controls] + [signed(r["delta_pp"]), interval(r)])

    scores = rows("six_models.csv", records)
    for i, model in enumerate(("boxes", "mixed", "mask", "dual")):
        data = match(scores, arm=model)
        k = [pct(data, "dice", dataset="Kvasir", condition=c) for c in ("jitter", "loose30", "point1")]
        check("7", i, k + natural(data))

    summary = rows("汇总.csv")
    polyp = rows("polyp_click_summary.csv", records)
    other = rows("natural_summary.csv", records)
    for i, ds in enumerate(("Kvasir", "COCO", "Pet")):
        data = polyp if i == 0 else match(other, dataset=ds)
        key = "random_dice" if i == 0 else "random_iou"
        r = one(summary, dataset=ds, measure="mean3")
        vals = [float(one(data, arm=a)[key]) for a in ("E0", "E4", "boxes", "mixed")]
        check("8", i, vals + [signed(r["delta_pp"]) + " " + interval(r, ("low_pp", "high_pp"))])
    for i, measure in enumerate(("min3", "range3", "nearest3", "farthest3")):
        r = one(summary, dataset="Kvasir", measure=measure)
        check("9", i, [float(r["boxes"]), float(r["mixed"]), signed(r["delta_pp"]),
                       interval(r, ("low_pp", "high_pp")), r["lower" if measure == "range3" else "higher"]])

    ood = rows("ood_per_sample.csv")
    external = ("CVC-ClinicDB", "CVC-ColonDB", "ETIS-LaribPolypDB")
    for i, model in enumerate(controls + ["E4_loose", "E4_distill", "ConvLoRA"]):
        scores = []
        for ds in external:
            vals = [pct(ood, "dice", model=model, dataset=ds, condition=c) for c in ("jitter", "loose30")]
            scores.append(" / ".join(f"{x:.2f}" for x in vals))
        check("B1", i, scores)
    [path] = [k for k in records.namelist() if k.endswith("/primary.json")]
    for i, r in enumerate(json.loads(records.read(path).decode("utf-8-sig"))):
        p = r["holm_p"]
        check("C2", i, [signed(r["delta_pp"]), interval(r, ("low", "high")),
                        "<0.001" if p < 0.001 else f"{p:.3f}"])

    run_data = json.loads((HERE.parent / "末轮复验" / "tables.json").read_text(encoding="utf-8-sig"))
    audit = json.loads((HERE.parent / "末轮复验" / "audit.json").read_text(encoding="utf-8-sig"))
    require(run_data["preview"] is False, "结果有缺失")
    require(audit["all_verified"] and audit["totals"]["steps"] == 36000, "训练记录不完整")
    arms = ("normal", "boxes", "mixed", "joint")
    runs = run_data["seeds"]
    require(len(runs) == 12 and len(run_data["contrasts"]) == 133, "缺少同种子对照")

    def mean_score(arm, key):
        if arm == "E3":
            return run_data[arm][key]
        group = match(runs, arm=arm)
        require({int(r["seed"]) for r in group} == {42, 2026, 3407}, (arm, key))
        return st.mean(r[key] for r in group)

    cols = ("K_box", "K_wide30", "K_point", "C_box", "C_small", "C_point")
    for i, arm in enumerate(("E3", *arms)):
        check("10", i, [mean_score(arm, k) for k in cols])

    focus = (("boxes", "normal", "K_wide30"), ("mixed", "boxes", "C_point"),
             ("mixed", "boxes", "C_box"), ("joint", "mixed", "C_box"),
             ("joint", "mixed", "C_point"), ("joint", "mixed", "K_point"),
             ("joint", "boxes", "C_box"))
    for i, (a, b, k) in enumerate(focus):
        r = one(run_data["contrasts"], arm=a, control=b, metric=k)
        left = {int(t["seed"]): t[k] for t in runs if t["arm"] == a}
        right = {int(t["seed"]): t[k] for t in runs if t["arm"] == b}
        diff = [left[s] - right[s] for s in (42, 2026, 3407)]
        require(abs(st.mean(diff) - r["delta_pp"]) < 1e-7, (a, b, k))
        mean_sd = f"{signed(st.mean(diff))} ± {st.stdev(diff):.2f}"
        ci = interval(r, ("low", "high"))
        if abs(r["low"]) < 0.005:
            ci = f"［{r['low']:+.3f}，{r['high']:+.3f}］".replace("-", "−")
        check("11", i, [signed(v) for v in diff] + [mean_sd, ci])
    for i, pair in enumerate((arms[:2], arms[2:]), 6):
        check("C1", i, [" / ".join(f"{mean_score(a, 'train_minutes'):.2f}" for a in pair)])
    for i, k in enumerate(("K_random", "K_minimum", "K_span", "C_random", "P_random")):
        vals = [mean_score(m, k) for m in ("E3", *arms)]
        check("12", i, vals + [signed(vals[-1] - vals[-2])])

    # Each comparison uses the same three prompts, with one foreground point per invocation.
    data = rows("../末轮复验/clicks.csv")
    require(len(data) == 13 * 361, "点击复测记录数量异常")
    probes = {}
    locations = {}
    for r in data:
        where = (r["dataset"], r["image_id"])
        prompts = r["clicks"], r["box_xy"], r["group"]
        require(locations.setdefault(where, prompts) == prompts, ("提示位置不一致", where))
        values = {k: 100 * float(r[k]) for k in ("rand1", "rand2", "rand3", "deep", "box")}
        scores = [values[k] for k in ("rand1", "rand2", "rand3")]
        values.update(minimum=min(scores), random=st.mean(scores), span=max(scores) - min(scores))
        probes[r["model"], where] = values
    require(len(probes) == len(data) and len(locations) == 361, "重复记录或图号缺失")
    for r in runs + [dict(arm="E3", **run_data["E3"])]:
        name = f"{r['seed']}_{r['arm']}" if "seed" in r else "E3"
        for ds in ("Kvasir", "COCO", "Pet"):
            for field in ("random", "minimum", "span"):
                key = f"{ds[0]}_{field}"
                score = st.mean(probes[name, pos][field] for pos in locations if pos[0] == ds)
                require(abs(score - r[key]) < 1e-8, (name, key, score, r[key]))

    def delta(pos, metric):
        return st.mean(probes[s + "_mixed", pos][metric] - probes[s + "_boxes", pos][metric]
                       for s in ("42", "2026", "3407"))

    polyp = [pos for pos in locations if pos[0] == "Kvasir"]
    coco = [pos for pos in locations if pos[0] == "COCO"]
    counts = (sum(delta(p, "deep") > 0 and delta(p, "box") < 0 for p in coco),
              sum(delta(p, "deep") > 0 and delta(p, "box") > 0 for p in coco),
              sum(delta(p, "minimum") > 0 for p in polyp),
              sum(all(delta(p, "rand" + j) > 0 for j in ("1", "2", "3")) for p in polyp))
    text = (HERE / "实验报告.md").read_text(encoding="utf-8-sig")
    block = text.split("### 8.3　")[1].split("\n---\n")[0]
    n = tuple(int(x) for x in re.findall(r"(\d+) (?:个最深点|个两项|张的三点|张的三个)", block))
    require(n == counts, ("第 8.3 节逐图数目", n, counts))

    for title in ("10", "12"):
        body = re.search(r"\*\*表 " + title + r"　[^\n]+\n\n((?:\|[^\n]+\n)+)", text)[1]
        cells = [[s.strip() for s in r.strip("|").split("|")] for r in body.splitlines()[2:]]
        groups = (list(zip(*(row[1:] for row in cells[1:]))) if title == "10"
                  else [row[2:-1] for row in cells])
        for i, group in enumerate(groups):
            best = min if title == "12" and i == 2 else max
            values = [float(s.replace("**", "")) for s in group]
            require([v for s, v in zip(group, values) if s.startswith("**")] == [best(values)],
                    ("加粗单元格与最优值不符", title, i, group))
    print("已核对 4,693 条单点复测记录、第 8.3 节逐图计数及表 10 和表 12 的加粗位置。")

    forest = []
    for ds in ("Kvasir", *external):
        control = "matched_control" if ds == "Kvasir" else "E4_sealed"
        for cond in ("jitter", "loose30"):
            r = one(paired, dataset=ds, model_A="E4_loose", model_B=control, condition=cond)
            forest.append([ds, cond, r["pairs"], r["delta_pp"], r["low95_pp"], r["high95_pp"]])
    scatter = [[r[k] for k in ("dataset", "image_id", "boxes_mean3", "mixed_mean3")]
               for r in rows("逐图复核.csv")]
    for file, expected, n in (("box-effects.csv", forest, 8), ("click-pairs.csv", scatter, 361)):
        with (HERE / "figures" / file).open(encoding="utf-8-sig", newline="") as f:
            require(len(expected) == n and list(csv.reader(f)) == expected, file)

    print(f"核对通过，共 {len(checked)} 张表、{sum(checked.values())} 个成绩单元格。")
    print("已核对表号", "、".join(checked))
    print("图 4 的 8 项配对结果和图 5 的 361 对逐图分数与归档完全一致。")


if __name__ == "__main__":
    with zipfile.ZipFile(RECORDS / "历史逐图记录.zip") as records:
        verify(records)


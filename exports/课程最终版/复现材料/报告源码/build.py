"""将实验报告.md 与 paper.typ 编译为论文风格 PDF，并自动校验公式序号与引文一致性。"""
from pathlib import Path
import json
import re
import typst

HERE = Path(__file__).resolve().parent
PAPER = HERE / "实验报告.md"
TARGET = HERE.parents[1] / "实验报告.pdf"

# Column proportions, row padding and font size (pt).
WIDTHS = {
    "1":  ([1.80, .63, .63, 1., 1., 1.88], 3.45, 9.25),
    "2":  ([1.95, 1.06, .88, 1., 1., 1.16], 3.4, 9.3),
    "3":  ([2.18, 1., 1., 1., 1.], 3.4, 9.3),
    "4":  ([1.35, .75, .75, 1.20, 1.48, 1.0], 3.4, 9.3),
    "5":  ([2.90, 1., 1., 1.], 3.4, 9.3),
    "6":  ([1.45, 1.03, 1., .92, .79, 1.6], 3.4, 9.2),
    "7":  ([1.90, .90, .90, 1., 1.03, 1., 1.18], 3.4, 9.15),
    "8":  ([1.55, 1., .86, .78, .95, 2.37], 3.4, 9.25),
    "9":  ([1.92, .82, 1.02, .80, 1.62, .90], 3.4, 9.25),
    "10": ([1.60, .95, .95, 1.03, 1.03, 1.03, 1.18], 2.55, 9.15),
    "11": ([2.65, .71, .68, .71, 1.42, 1.53], 2.55, 9.15),
    "12": ([1.30, .98, .98, .98, .98, 1.15, 1.45], 2.55, 9.15),
    "A1": ([1.85, 3.70, .62, .84], 2.95, 9.15),
    "A2": ([1.2, 1.25, 1.25, 1.25, 1.56], 3., 9.25),
    "B1": ([1.20, 1.20, 1.20, 1.20], 3., 9.25),
    "B2": ([1.56, 1.10, 1.10, 1.10, 1.10], 3., 9.25),
    "C1": ([1.66, 1.32, .76, .84, 1.53], 3., 9.15),
    "C2": ([1.36, 1.36, .68, 1.44, .91], 3., 9.15),
}
table_count = 0
cited = []
refs = []
equations = []


def literal(txt):
    return json.dumps(txt, ensure_ascii=False)


def inline(s):
    chunks = []
    marker = re.compile(r"\*\*(.+?)\*\*|\[(\d+(?:,\s*\d+)*)\]|\$([^$\n]+)\$|`([^`\n]+)`")
    pos = 0
    for m in marker.finditer(s):
        if m.start() > pos:
            chunks.append(literal(s[pos:m.start()]))
        if m[4]:
            chunks.append("raw(" + literal(m[4]) + ")")
        elif m[3]:
            chunks.append("[$" + m[3] + "$]")
        elif m[1]:
            chunks.append("strong(" + literal(m[1]) + ")")
        else:
            nums = [int(t.strip()) for t in m[2].split(",")]
            cited.extend(nums)
            chunks.append('"[" + ' + ' + "," + '.join(f'link(<ref{n}>, "{n}")' for n in nums) + ' + "]"')
        pos = m.end()
    if pos < len(s):
        chunks.append(literal(s[pos:]))
    return " + ".join(chunks) or '""'


def render_table(caption, block):
    global table_count
    table_count += 1
    m = re.match(r"表 ([A-Z]?\d+)", caption)
    tid = m.group(1) if m else str(table_count)
    data = [[cell.strip() for cell in row.strip().strip("|").split("|")] for row in block.splitlines()]
    rule = data.pop(1)
    n = len(rule)
    if not all(len(row) == n for row in data):
        raise ValueError(f"表格列数不同: {caption}")
    widths, gap, sz = WIDTHS.get(tid, ([1.6] + [1] * (n - 1), 3.1, 9.1))
    if len(widths) != n:
        raise ValueError(f"列宽数不匹配: {caption} ({len(widths)} vs {n})")
    cols = "(" + ",".join(f"{v}fr" for v in widths) + ")"
    aligns = "(" + ",".join(
        "center" if x.startswith(":") and x.endswith(":") else ("right" if x.endswith(":") else "left")
        for x in rule
    ) + ")"
    cells = ",\n".join(", ".join(inline(x) for x in row) for row in data)
    return f"#tbl({inline(caption)}, {cols}, {aligns}, (\n{cells}), row-gap:{gap}pt, sz:{sz}pt)"


def format_section(text):
    blocks = text.strip().split("\n\n")
    result = []
    i = 0
    while i < len(blocks):
        b = blocks[i].strip()
        i += 1
        if not b:
            continue
        if b.startswith("# "):
            result.append(f"#title-block({literal(b[2:])}, {literal(blocks[i].removeprefix('* '))})")
            i += 1
        elif b.startswith("> "):
            result.append(f"#abstract({inline(b[2:])}, {literal(blocks[i].removeprefix('关键词　'))})")
            i += 1
        elif b.startswith(("## ", "### ")):
            level, body = b.split(" ", 1)
            result.append(f"#heading(level:{len(level)-1}, {literal(body)})")
        elif b.startswith("**表 "):
            result.append(render_table(b[2:-2], blocks[i]))
            i += 1
        elif b.startswith("!["):
            tag = re.search(r"<!--\s*([a-z]+)\s*-->", b)[1]
            cap = blocks[i]
            if not cap.startswith("图 "):
                raise ValueError(f"图片缺少题注: {tag}")
            result.append(f"#art({tag}, {inline(cap)})")
            i += 1
        elif b.startswith("$$"):
            n = int(re.search(r"\\tag\{(\d+)\}", b)[1])
            equations.append(n)
            result.append("$ " + b[2:b.index(r"\tag")].strip() + " $")
        elif b.startswith("注　"):
            result.append(f"#cap({inline(b)}, footer:true)")
        elif b.startswith("[") and "](https://" in b:
            m = re.fullmatch(r"\[(\d+)\] \[(.+)\]\((https://.+)\)", b)
            if not m:
                raise ValueError(f"引文格式错误: {b}")
            n, body, url = m.groups()
            refs.append((int(n), body, url))
            result.append(f'#reference("[{n}]",{literal(url)},{literal(body)}) <ref{n}>')
        elif b.startswith(("|", "<!--")):
            raise ValueError(f"未配对的图表或注释: {b[:60]}")
        else:
            result.append("#(" + inline(b) + ")")
    return "\n\n".join(result)


def main():
    parts = PAPER.read_text(encoding="utf-8-sig").strip().replace("\r", "").split("\n\n---\n\n")
    body = "\n#pagebreak()\n".join(format_section(t) for t in parts)
    if list(range(1, len(equations) + 1)) != equations:
        raise ValueError(f"公式序号不连续: {equations}")
    serials = [r[0] for r in refs]
    if (sorted(set(cited)) != serials or serials != list(range(1, len(refs) + 1))
            or len(set(x[2] for x in refs)) != len(refs)):
        raise ValueError(f"引文漏配、编号不连续或链接重复。正文 {sorted(set(cited))}，文末 {serials}")
    if list(dict.fromkeys(cited)) != serials:
        raise ValueError("首次引用顺序与书目不一致")
    bib = (HERE / "references.bib").read_text(encoding="utf-8")
    if re.findall(r"url = \{(.*?)\}", bib) != [r[2] for r in refs]:
        raise ValueError("书目链接与 Markdown 不一致")
    tags = re.findall(r"^图 (\d+)　", PAPER.read_text(encoding="utf8"), re.M)
    if [int(t) for t in tags] != list(range(1, len(tags) + 1)):
        raise ValueError("图号不连续")
    output = '#import "paper.typ": *\n#show: article\n' + body + "\n"
    src = HERE / "实验报告.typ"
    src.write_text(output, encoding="utf-8")
    pdf, warnings = typst.compile_with_warnings(str(src))
    if warnings:
        raise ValueError(str(warnings))
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_bytes(pdf)
    print(f"OK: {len(parts)} page-groups, {len(refs)} refs, {len(cited)} citations, {table_count} tables, {len(equations)} equations -> {TARGET}")


if __name__ == "__main__":
    main()

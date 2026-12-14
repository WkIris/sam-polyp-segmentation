// Academic paper layout for build.py (streamlined Chinese CV paper style).
#let song = ("Times New Roman", "SimSun")
#let hei = ("Times New Roman", "SimHei")
#let black-text = rgb("#000000")
#let accent-rule = rgb("#114F4B")

#let article(body) = {
  set document(title: "面向息肉分割的 SAM 微调与通用能力保留")
  set page(
    paper: "a4",
    margin: (top: 18mm, bottom: 18mm, left: 20mm, right: 20mm),
    header-ascent: 3mm,
    footer-descent: 5mm,
    header: context {
      if counter(page).get().first() > 1 {
        set par(first-line-indent: 0pt)
        set text(size: 9pt, font: song, fill: rgb("#333333"))
        [计算机视觉课程项目报告 #h(1fr) 面向息肉分割的 SAM 微调与通用能力保留]
        v(2.5pt)
        line(length: 100%, stroke: .5pt + accent-rule)
      }
    },
    footer: context align(center, text(size: 9.8pt, font: "Times New Roman", counter(page).display("1")))
  )
  set text(
    font: song, lang: "zh", region: "CN", size: 11.4pt, fill: black-text,
    hyphenate: false, cjk-latin-spacing: auto
  )
  set par(leading: .87em, spacing: .86em, justify: true, first-line-indent: (amount: 2em, all: true))
  set math.equation(numbering: "(1)")
  show math.equation: set text(size: 11pt, font: "New Computer Modern Math")
  show math.equation.where(block: true): set block(above: .85em, below: .85em)
  show raw.where(block: false): set text(font: ("Consolas", "SimSun"), size: 9.2pt, fill: rgb("#1E293B"))
  show heading: set text(font: hei, fill: accent-rule)
  show heading.where(level: 1): set text(size: 15pt)
  show heading.where(level: 2): set text(size: 12.5pt)
  show heading.where(level: 1): set block(above: 1.02em, below: .70em, sticky: true)
  show heading.where(level: 2): set block(above: 1.05em, below: .60em, sticky: true)
  show link: set text(fill: black-text)
  body
}

#let title-block(title, subtitle) = {
  set par(first-line-indent: 0pt, justify: false)
  align(center, text(size: 21.5pt, font: hei, weight: "bold", title))
  v(4pt)
  align(center, text(size: 10pt, fill: rgb("#4A5568"), subtitle))
  v(6pt)
}

#let abstract(body, keywords) = {
  set par(justify: true, leading: .81em, first-line-indent: 0pt)
  set text(size: 10.4pt)
  block(
    fill: rgb("#f3f8f7"),
    stroke: (top: .75pt + accent-rule, bottom: .75pt + accent-rule),
    inset: (x: 12pt, y: 10pt),
    width: 100%,
    [
      #text(font: hei, weight: "bold")[摘　要]　#body
      #v(5pt)
      #text(font: hei, weight: "bold")[关键词]　#keywords
    ]
  )
  v(4pt)
}

#let cap(body, footer: false) = {
  set par(leading: .67em, spacing: 0pt, justify: true, first-line-indent: 0pt)
  set text(size: if footer { 8.8pt } else { 9.8pt }, fill: if footer { rgb("#333333") } else { black-text })
  body
}

#let tbl(caption, cols, aligns, items, row-gap: 3.0pt, sz: 9.2pt) = block(above: 11pt, below: 11pt, breakable: false)[
  #set par(justify: false, first-line-indent: 0pt, leading: .55em)
  #align(center, text(font: hei, size: 10.2pt, caption))
  #v(2pt)
  #set text(size: sz + .55pt)
  #table(
    columns: cols, fill: (x, y) => if y == 0 { rgb("#EFF5F4") }, stroke: none, align: aligns,
    inset: (x: 4.1pt, y: row-gap + 1.05pt),
    table.hline(stroke: .95pt + accent-rule),
    ..items.slice(0, cols.len()).map(v => text(font: hei, v)),
    table.hline(stroke: .45pt + rgb("#4A5568")),
    ..items.slice(cols.len()),
    table.hline(stroke: .9pt + accent-rule)
  )
]

#let art(body, caption) = block(above: 11pt, below: 11pt, breakable: false)[
  #set par(first-line-indent: 0pt, justify: false)
  #align(center, body)
  #v(3pt)
  #cap(caption)
]

#let panel(file, dw, sw, sh, x, y, w, h) = {
  let factor = dw / w
  box(width: dw, height: h * factor, clip: true,
    place(top + left, dx: -x * factor, dy: -y * factor,
      image("figures/" + file, width: sw * factor, height: sh * factor, fit: "stretch")))
}

#let lbl(t) = align(center, text(font: song, size: 9.4pt, t))

#let polyp = {
  let width = 117pt
  grid(columns: (width,) * 4, gutter: 3pt,
    ..("good.png", "fp.png").map(f => range(4).map(i =>
      panel(f, width, 1320, 374, 20 + 325 * i, 91, 305, 234))).flatten(),
    ..("（a）输入与提示框", "（b）人工标注", "（c）原版 SAM", "（d）监督回放 E4").map(lbl))
}

#let streetcar = {
  let width = 117pt
  grid(columns: (width,) * 4, gutter: 3pt,
    ..range(4).map(i => panel("train.png", width, 2176, 438, i * 548, 0, 532, 374)),
    ..("（a）人工标注", "（b）原版 SAM", "（c）专项微调 E3", "（d）监督回放 E4").map(lbl))
}

#let margins = {
  let width = 117pt
  grid(columns: (width,) * 4, gutter: 3pt,
    ..("large_gain.png", "large_loss_pair.png").map(f => range(4).map(i =>
      panel(f, width, 1320, 374, 20 + 325 * i, 91, 305, 234))).flatten(),
    ..("（a）原图与外接框", "（b）外扩框与标注", "（c）常规回放", "（d）松框回放").map(lbl))
}

#let banana = {
  let w = 86pt
  grid(columns: (w,) * 4, gutter: 4pt,
    box(width: w, height: w)[
      #place(top + left, image("figures/banana.jpg", width: w))
      #place(top + left, dx: w * 217.5 / 612 - 2.8pt, dy: w * 334.5 / 612 - 2.8pt,
        circle(radius: 2.8pt, fill: white, stroke: 1pt + black))
    ],
    ..("truth.png", "E0_point1.png", "Loose_point1.png").map(f => image("figures/" + f, width: w)),
    ..("（a）输入与点击", "（b）人工标注", "（c）原版 85.29%", "（d）误派后 38.86%").map(lbl))
}

#let reference(no, url, body) = {
  set par(first-line-indent: 0pt, leading: .58em, justify: false)
  set text(size: 9.9pt, lang: "en", font: song)
  block(above: 5pt, below: 0pt, breakable: false,
    grid(columns: (22pt, 1fr), [#no], link(url, body)))
}

#import "graphs.typ": *

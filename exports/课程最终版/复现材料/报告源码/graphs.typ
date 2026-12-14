// All plots use retained validation scores. Coordinates are Typst lengths.
#let ff = ("Times New Roman", "SimSun")
#let fg = rgb("#164741")
#let gray = rgb("#506270")
#let warm = rgb("#a44b26")
#let tt(s, sz: 9pt, c: black, b: false) = text(font: ff, size: sz, weight: if b {"bold"} else {"regular"}, fill: c, s)
#let loc(x, y, body) = place(left+top, dx:x, dy:y,body)
#let label(x,y,w,s,sz:8.6pt,c:gray,b:false,al:center) = loc(x,y,box(width:w,align(al,tt(s,sz:sz,c:c,b:b))))
#let seg(x1,y1,x2,y2,st) = loc(0pt,0pt,line(start:(x1,y1), end:(x2,y2), stroke:st))
#let mark(x, y, r, color, solid:true) = loc(x - r,y - r,circle(radius:r,stroke:.85pt+color,fill:if solid{color}else{white}))
#let view-names = ("Kvasir", "ClinicDB", "ColonDB", "ETIS")
#let forest = {
  let data = csv("figures/box-effects.csv")
  let x(v) = (148 + v*44)*1pt
  box(width:465pt, height:152pt, {
    label(0pt,1pt,76pt,"验证数据",b:true,c:fg,al:left)
    label(77pt,1pt,218pt,"松框训练相对对照的 Dice 变化（百分点）",b:true,c:fg)
    label(322pt,1pt,143pt,"均值差 ［95% 配对区间］",b:true,c:fg)
    for tick in range(-1,5) {
      seg(x(tick),17pt,x(tick),120pt,if tick==0{.85pt+gray}else{.45pt+rgb("#cdd9d7")})
      label(x(tick)-11pt,124pt,22pt,str(tick).replace("-","−"),sz:8.3pt)
    }
    for (j,row) in data.enumerate() {
      let val = float(row.at(3))
      let lo = float(row.at(4))
      let hi = float(row.at(5))
      let y = 23pt + 13pt*j
      let dark = calc.odd(j)
      let c = if dark{fg}else{warm}
      if not dark {
        label(0pt,y+3pt,77pt,view-names.at(calc.floor(j/2))+"  ("+row.at(2)+")",c:black,al:left,sz:9pt)
      }
      seg(x(lo), y, x(hi), y, 1pt+c)
      for bound in (lo,hi) {seg(x(bound), y - 2.5pt, x(bound), y+2.5pt,.85pt+c)}
      mark(x(val),y,2.2pt,c,solid:dark)
      let sn(n) = {
        let a=str(calc.round(calc.abs(n), digits:2)).split(".")
        (if n < 0 {"−"} else {"+"}) + a.at(0) + "." + (a.at(1,default:"")+"00").slice(0,2)
      }
      label(330pt,y - 3.1pt,129pt,sn(val)+" ［"+sn(lo)+"，"+sn(hi)+"］",sz:8.9pt,c:c)
    }
    mark(164pt,143pt,2.3pt,warm,solid:false)
    label(170pt,140pt,54pt,"常规粗框",c:warm,al:left)
    mark(238pt,143pt,2.3pt,fg)
    label(244pt,140pt,90pt,"每边外扩 30%",c:fg,al:left)
  })
}
#let scatter = {
  let data=csv("figures/click-pairs.csv")
  let w = 112pt
  let sets=("Kvasir","COCO","Pet")
  let names=("息肉 Dice","COCO IoU","宠物 IoU")
  box(width:462pt, height:158pt, {
    for (j,s) in sets.enumerate() {
      let rows = data.filter(row=>row.first()==s)
      let n = rows.filter(row=>float(row.at(3)) > float(row.at(2))).len()
      let x0 = 23pt + j*156pt
      let y0 = 128pt
      label(x0 - 8pt,0pt,w+16pt,names.at(j)+"     "+str(n)+"/"+str(rows.len())+" 提高",sz:9pt,c:fg,b:true)
      for v in (0,50,100) {
        let x=x0+v/100*w
        let y=y0 - v/100*w
        let st=if v==0{.7pt+gray}else{.4pt+rgb("#cdd9d7")}
        seg(x,y0 - w,x,y0,st)
        seg(x0,y,x0+w,y,st)
        label(x - 11pt,y0+4pt,22pt,str(v),sz:8pt)
        label(x0 - 21pt,y - 2.6pt,17pt,str(v),sz:8pt,al:right)
      }
      seg(x0,y0,x0+w,y0 - w,(thickness:.65pt,dash:"dashed",paint:gray))
      for row in rows {
        let a=float(row.at(2))
        let b=float(row.at(3))
        let color = if b > a {rgb("#117369b5")} else {rgb("#be542dbd")}
        loc(x0+a*w - 1.58pt,y0 - b*w - 1.58pt,circle(radius:1.58pt,fill:color,stroke:.15pt+white))
      }
    }
    label(0pt,147pt,462pt,"横轴　纯框组（%）　　　　纵轴　框点混合组（%）",sz:8.8pt,c:gray)
  })
}
#let click = {
  let w=113pt
  let h=w*531/620
  grid(columns:(w,)*4, gutter:3pt,
    box(width:w,height:h,{
      loc(0pt,0pt,image("figures/click_images.jpg",width:w))
      loc(w*356.5/620 - 2.8pt,w*202.5/620 - 2.8pt,circle(radius:2.8pt,stroke:.8pt+black,fill:rgb("#ffdd33")))
    }),
    ..("truth", "boxes1", "mixed1").map(file=>image("figures/click_"+file+".png",width:w)),
    ..("（a）输入与单点","（b）人工标注","（c）纯框组 65.00%","（d）混合组 81.11%").map(s=>align(center,tt(s,sz:8.8pt))))
}

"""Static web page of encounters: one screenshot per encounter, repeat vehicles first."""

from __future__ import annotations

import html
import itertools
import logging
from datetime import datetime
from pathlib import Path

from .overlay import haversine_m

log = logging.getLogger(__name__)

DIFF_PLACE_M = 300  # encounters further apart than this count as "different places"

CSS = """
:root{--bg:#f6f7f9;--card:#fff;--ink:#1d2430;--mute:#6b7380;--line:#e3e6ea;--acc:#0b6bcb;--hot:#c2410c;--ok:#15803d}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,-apple-system,"Segoe UI","Noto Sans SC",sans-serif;background:var(--bg);color:var(--ink)}
header{padding:20px 28px 12px;background:var(--card);border-bottom:1px solid var(--line);position:sticky;top:0;z-index:5}
h1{font-size:20px;margin:0 0 4px}h2{font-size:17px;margin:28px 0 4px}.sub{color:var(--mute);margin:0 0 12px}
.stats{display:flex;gap:22px;flex-wrap:wrap;color:var(--mute)}.stats b{color:var(--ink);font-size:16px;margin-right:3px}
.bar{display:flex;gap:16px;align-items:center;margin-top:12px;flex-wrap:wrap}
.bar input[type=search]{padding:7px 10px;border:1px solid var(--line);border-radius:7px;width:220px;font:inherit;text-transform:uppercase}
main{padding:0 28px 60px;max-width:1500px}
.veh{background:var(--card);border:1px solid var(--line);border-radius:10px;margin:14px 0;padding:14px 16px}
.vh{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap}
.plate{font:700 20px/1 ui-monospace,Consolas,monospace;letter-spacing:1px;background:#fff8d6;border:2px solid #2b2b2b;border-radius:5px;padding:4px 8px}
.tag{font-size:12px;padding:2px 8px;border-radius:20px;background:#eef1f5;color:#394150}
.tag.hot{background:#fde8dc;color:var(--hot);font-weight:600}.tag.warn{background:#fff4d1;color:#8a5a00}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px;margin-top:12px}
.enc{border:1px solid var(--line);border-radius:8px;overflow:hidden;background:#fafbfc}
.enc img{display:block;width:100%;aspect-ratio:16/9;object-fit:cover;background:#dde1e6;cursor:zoom-in}
.enc img.crop{object-fit:contain;background:#222}
.meta{padding:8px 10px;font-size:13px}.meta .t{font-weight:600}.meta .m{color:var(--mute)}
a{color:var(--acc);text-decoration:none}a:hover{text-decoration:underline}
details{margin-top:28px}summary{cursor:pointer;font-weight:600;font-size:16px}
table{border-collapse:collapse;width:100%;background:var(--card);margin-top:10px;font-size:13px}
th,td{border-bottom:1px solid var(--line);padding:5px 8px;text-align:left;vertical-align:middle}
th{position:sticky;top:0;background:#eef1f5}td img{height:54px;border-radius:4px;cursor:zoom-in}
.mono{font-family:ui-monospace,Consolas,monospace;font-weight:600}
#lb{position:fixed;inset:0;background:rgba(0,0,0,.85);display:none;align-items:center;justify-content:center;z-index:20;cursor:zoom-out}
#lb img{max-width:96vw;max-height:94vh}.hide{display:none!important}
"""

JS = """
const q=document.getElementById('q'),only=document.getElementById('only');
function f(){const v=q.value.trim().toUpperCase();
 document.querySelectorAll('[data-plate]').forEach(el=>{
  const p=el.dataset.plate, sim=el.dataset.sim||'';
  el.classList.toggle('hide', v && !p.includes(v) && !sim.includes(v));});
 document.getElementById('multi').classList.toggle('hide', only.checked);}
q.addEventListener('input',f);only.addEventListener('change',f);
const lb=document.getElementById('lb'),li=lb.querySelector('img');
document.addEventListener('click',e=>{const t=e.target;
 if(t.tagName==='IMG'&&t.dataset.full){li.src=t.dataset.full;lb.style.display='flex';}
 else if(t===lb||t===li){lb.style.display='none';}});
document.addEventListener('keydown',e=>{if(e.key==='Escape')lb.style.display='none'});
"""


def _e(x) -> str:
    return html.escape("" if x is None else str(x))


def _img(e: dict, lazy: bool = True) -> str:
    src = e.get("shot") or e.get("crop")
    if not src:
        return '<img alt="no image">'
    cls = "" if e.get("shot") else ' class="crop"'
    src = _e(src)
    return f'<img{cls} src="{src}" data-full="{src}"{" loading=lazy" if lazy else ""} alt="">'


def _maps(lat, lon, label=None) -> str:
    if lat is None:
        return '<span class="m">无GPS</span>'
    return (f'<a href="https://maps.google.com/?q={lat:.6f},{lon:.6f}" target="_blank">'
            f'{_e(label) or f"{lat:.5f},{lon:.5f}"}</a>')


def _vt(e: dict) -> str:
    f0 = e["sightings"][0]
    t = f0["vt_start"] or 0
    return f'{_e(Path(f0["video"]).name)} @ {int(t // 60)}:{int(t % 60):02d}'


def _max_dist(es: list[dict]) -> float:
    pts = [(e["lat"], e["lon"]) for e in es if e["lat"] is not None]
    return max((haversine_m(*a, *b) for a, b in itertools.combinations(pts, 2)), default=0.0)


def _enc_tile(e: dict) -> str:
    return (f'<div class="enc">{_img(e)}<div class="meta">'
            f'<div class="t">{_e(e["local"])}</div>'
            f'<div>{_e(e["place"]) or "—"} · {_maps(e["lat"], e["lon"])}</div>'
            f'<div class="m">{_vt(e)} · 置信度 {e["conf"]:.2f} · {e["reads"]} 帧</div>'
            f'</div></div>')


def write_html(out_dir: Path, encounters: list[dict], by_plate: dict[str, list[dict]],
               similar: dict[str, list[str]], stats: dict, n_videos: int) -> Path:
    days_all = sorted({(e["local"] or "")[:10] for e in encounters if e["local"]})
    span = f"{days_all[0]} ~ {days_all[-1]}" if days_all else "—"

    vehicles = []
    for p, es in by_plate.items():
        if len(es) < 2:
            continue
        days = {(e["local"] or "")[:10] for e in es if e["local"]}
        dist = _max_dist(es)
        vehicles.append((p, es, len(days), len({e["place"] for e in es if e["place"]}), dist))
    # Most interesting first: different days AND different places, then by count.
    vehicles.sort(key=lambda v: (not (v[2] >= 2 and v[4] >= DIFF_PLACE_M), v[2] < 2, -len(v[1]), -v[4], v[0]))
    n_diff = sum(1 for v in vehicles if v[2] >= 2 and v[4] >= DIFF_PLACE_M)
    n_multiday = sum(1 for v in vehicles if v[2] >= 2)

    cards = []
    for p, es, nd, npl, dist in vehicles:
        tags = [f'<span class="tag">{len(es)} 次相遇</span>', f'<span class="tag">{nd} 天</span>',
                f'<span class="tag">{npl} 个地点</span>']
        if nd >= 2 and dist >= DIFF_PLACE_M:
            tags.insert(0, f'<span class="tag hot">不同日子·不同地点 · 最远 {dist / 1000:.1f} km</span>')
        elif nd >= 2:
            tags.insert(0, '<span class="tag">不同日子·同一地点</span>')
        else:
            tags.insert(0, '<span class="tag">同一天</span>')
        sim = similar.get(p, [])
        if sim:
            tags.append(f'<span class="tag warn">疑似同一车牌（OCR易混）：{_e(" ".join(sim))}</span>')
        tiles = "".join(_enc_tile(e) for e in sorted(es, key=lambda e: e["epoch"] or 0))
        cards.append(f'<section class="veh" data-plate="{_e(p)}" data-sim="{_e(" ".join(sim))}">'
                     f'<div class="vh"><span class="plate">{_e(p)}</span>{"".join(tags)}</div>'
                     f'<div class="grid">{tiles}</div></section>')

    rows = []
    for e in sorted(encounters, key=lambda e: (e["epoch"] or 0, e["plate"])):
        n = len(by_plate[e["plate"]])
        rows.append(
            f'<tr data-plate="{_e(e["plate"])}" data-sim="{_e(" ".join(similar.get(e["plate"], [])))}">'
            f'<td>{_img(e)}</td><td class="mono">{_e(e["plate"])}</td><td>{_e(e["local"])}</td>'
            f'<td>{_e(e["place"])}</td><td>{_maps(e["lat"], e["lon"])}</td><td>{_vt(e)}</td>'
            f'<td>{e["conf"]:.2f}</td><td>{e["reads"]}</td><td>{n if n > 1 else ""}</td></tr>')

    page = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>行车记录仪 · 车辆相遇报告</title><style>{CSS}</style></head><body>
<header><h1>车辆相遇报告</h1>
<p class="sub">{_e(span)} · 生成于 {datetime.now():%Y-%m-%d %H:%M}</p>
<div class="stats"><span><b>{n_videos}</b>段视频</span><span><b>{stats["encounters"]}</b>次相遇</span>
<span><b>{stats["plates"]}</b>个车牌</span><span><b>{len(vehicles)}</b>辆遇到≥2次</span>
<span><b>{n_multiday}</b>辆在不同日子遇到</span><span><b style="color:var(--hot)">{n_diff}</b>辆在不同日子+不同地点遇到</span></div>
<div class="bar"><input id="q" type="search" placeholder="搜索车牌…" autocomplete="off">
<label><input id="only" type="checkbox"> 只看重复遇到的车辆</label></div></header>
<main>
<h2>重复遇到的车辆（{len(vehicles)}）</h2>
<p class="sub">每张图是该次相遇中车牌最清楚的一帧，右上角是放大的车牌。点击图片可放大查看。排在前面的是在不同日子、相距 {DIFF_PLACE_M} 米以上的不同地点遇到的车。</p>
{"".join(cards) or '<p class="sub">还没有重复遇到的车辆。</p>'}
<details id="multi"><summary>全部相遇（{stats["encounters"]}）</summary>
<table><thead><tr><th>截图</th><th>车牌</th><th>时间</th><th>地点</th><th>坐标</th><th>视频</th><th>置信度</th><th>帧数</th><th>共遇到</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table></details>
</main><div id="lb"><img alt=""></div><script>{JS}</script></body></html>"""
    path = out_dir / "encounters.html"
    from .report import open_for_write
    path, fh = open_for_write(path, encoding="utf-8")
    with fh as f:
        f.write(page)
    log.info("Web report: %s", path)
    return path

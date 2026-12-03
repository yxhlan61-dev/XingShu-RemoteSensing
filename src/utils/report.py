"""Persist one run and render its local, offline results page."""
import csv
from html import escape
import json
import os
from pathlib import Path
from urllib.parse import quote


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def relative_image(run, root, path):
    # 将相对项目根目录的图像路径转换成相对报告页面的 URL，并编码空格等字符。
    relative = os.path.relpath(root / path, run).replace(os.sep, "/")
    return quote(relative, safe="/")


def render(run, root, rows, metrics):
    def esc(value):
        # 样本名、生成描述和参考句都要转义，浏览器才能按普通文本显示。
        return escape(str(value))

    table = "".join(f"<tr><th>{esc(key)}</th><td>{esc(value)}</td></tr>"
                    for key, value in metrics.items() if not isinstance(value, dict))
    cards = []
    for row in rows:
        refs = "".join(f"<li>{esc(ref)}</li>" for ref in row["references"])
        pair = "".join(
            f'<figure><img loading="lazy" src="{relative_image(run, root, row[key])}" '
            f'alt="{label}"><figcaption>{label}</figcaption></figure>'
            for key, label in (("before", "变化前"), ("after", "变化后"))
        )
        cards.append(
            f'<article><h2>{esc(row["sample_id"])}</h2><div class="pair">{pair}</div>'
            f'<p><strong>模型描述</strong> {esc(row["caption"] or "—")}</p>'
            f'<h3>参考描述</h3><ul>{refs}</ul>'
            f'<p>{esc(row["status"])} · {esc(row["latency_ms"])} ms · '
            f'{esc(row["generated_tokens"])} tokens</p>'
            f'<p>{esc(row["error"] or "")}</p></article>'
        )
    output = f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>星枢智算 / {esc(run.name)}</title>
<style>
body {{font: 16px/1.6 system-ui,sans-serif; color:#152622; background:#f1f5f2;
       margin:2rem auto; padding:0 1rem; max-width:980px}}
h1 {{line-height:1.2}} article, table {{background:white; border:1px solid #c6d5cb;
       border-radius:8px; margin:1rem 0; padding:1rem; width:100%; box-sizing:border-box}}
th,td {{text-align:left; vertical-align:top; padding:.2rem .6rem; overflow-wrap:anywhere}}
th {{width:53%}} .pair {{display:grid; grid-template-columns:repeat(2,minmax(0,256px)); gap:1rem}}
figure {{margin:0}} img {{display:block; width:100%; height:auto; background:#e1eae4}}
</style>
<main><h1>星枢智算 · PromptCC 实验结果</h1><p>{esc(run.name)}</p>
<table>{table}</table>
{"".join(cards) if cards else "<p>本次运行没有生成逐样本结果。</p>"}</main></html>
"""
    (run / "index.html").write_text(output, encoding="utf-8")


def finish(run: Path, root: Path, rows, metrics):
    write_json(run / "metrics.json", metrics)
    # CSV 使用 UTF-8 BOM 方便表格软件打开，嵌套指标在单元格中以 JSON 保存。
    with (run / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        names = list(metrics)
        raw = {key: json.dumps(value, ensure_ascii=False) if isinstance(value, dict) else value
               for key, value in metrics.items()}
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        writer.writerow(raw)
    lines = ["# PromptCC 正常推理实验", "", f"实验编号 `{run.name}`", "",
             "文本指标基于成功生成样本和全部五条参考描述。执行成功率仅表示推理流程成功。",
             "语义正确率与地物类别正确率待定义并验证。", ""]
    lines.extend(f"- **{key}**  {value}" for key, value in metrics.items())
    (run / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    render(run, root, rows, metrics)

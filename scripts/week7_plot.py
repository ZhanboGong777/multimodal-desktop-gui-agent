"""Create Chinese Week 7 evidence PNGs and app/viewport metrics (no GUI).

Use --input audited.jsonl, --runs-csv runs.csv, or --summary summary.json with
its sibling runs.csv. Pillow renders 1536 px at 240 dpi: 6.4 inches in DOCX.
Zero denominators remain missing; no model/runtime dependencies are imported.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import week7_summarize as reducer
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin
from PIL import __version__ as pillow_version

WIDTH, DPI = 1536, 240
DIFFICULTY_LABELS = {"easy": "简单", "medium": "中等", "hard": "困难"}
APP_LABELS = {"inventory": "库存管理", "travel": "行程规划", "board": "任务看板", "catalogue": "展品目录"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_input(args):
    summary = None
    sources = []
    if args.input:
        raw, runs, _ = reducer.load_runs(args.input)
        sources.append(
            {"path": str(args.input.resolve()), "sha256": hashlib.sha256(raw).hexdigest()}
        )
    else:
        csv_path = args.runs_csv
        if args.summary:
            summary = json.loads(args.summary.read_text(encoding="utf-8-sig"))
            csv_path = args.summary.with_name("runs.csv")
            sources.append({"path": str(args.summary.resolve()), "sha256": digest(args.summary)})
        runs, seen = [], set()
        with csv_path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not set(reducer.RUN_FIELDS).issubset(reader.fieldnames or ()):
                raise ValueError("runs.csv lacks required flat run fields")
            for row in reader:
                try:
                    for field in ("width", "height", "attempted_actions", "action_errors"):
                        row[field] = int(row[field])
                    row["elapsed_seconds"] = float(row["elapsed_seconds"])
                    row["error_category"] = row["error_category"] or None
                    row = reducer._validate_row(row)
                    identity = (row["task_id"], row["width"], row["height"])
                    if identity in seen:
                        raise ValueError("duplicate task_id + resolution")
                    seen.add(identity)
                except (ValueError, TypeError, OverflowError) as exc:
                    raise ValueError(f"CSV line {reader.line_num}: {exc}") from exc
                runs.append(row)
        sources.append({"path": str(csv_path.resolve()), "sha256": digest(csv_path)})
        if summary is not None and summary.get("global") != reducer.metrics(runs):
            raise ValueError("summary.json global metrics do not match sibling runs.csv")
    return runs, sources, summary


def matrix(runs, field):
    viewports = sorted({(row["width"], row["height"]) for row in runs})
    values = sorted({row[field] for row in runs})
    if field == "difficulty":
        rank = {value: index for index, value in enumerate(("easy", "medium", "hard"))}
        values.sort(key=lambda value: (rank.get(value, 3), value))
    return [
        {
            field: value,
            "width": width,
            "height": height,
            **reducer.metrics(
                [
                    row
                    for row in runs
                    if row[field] == value and (row["width"], row["height"]) == (width, height)
                ]
            ),
        }
        for value in values
        for width, height in viewports
    ]


def find_font(explicit):
    candidates = (
        [explicit]
        if explicit
        else [
            Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/msyh.ttc",
            Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/simhei.ttf",
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        ]
    )
    for path in candidates:
        if path and path.is_file():
            ImageFont.truetype(str(path), 30)
            return path
    raise ValueError("a Chinese font is required; supply --font PATH (Microsoft YaHei or Noto CJK)")


def clipped(draw, text, font, width):
    if draw.textlength(text, font=font) <= width:
        return text
    while text and draw.textlength(text + "…", font=font) > width:
        text = text[:-1]
    return text + "…"


def axis_maximum(values):
    maximum = max((value for value in values if value is not None), default=0)
    if maximum <= 0:
        return 1.0
    power = 10 ** math.floor(math.log10(maximum))
    for factor in (1, 2, 5, 10):
        candidate = factor * power
        if math.isfinite(candidate) and candidate >= maximum:
            return candidate
    return maximum


def number(value):
    return f"{value:.2f}" if value < 10000 else f"{value:.2e}"


def draw_chart(path, title, groups, field, panels, font_path, footer):
    row_height = 76
    panel_height = 130 + max(1, len(groups)) * row_height
    height = 120 + len(panels) * panel_height + 130
    image = Image.new("RGB", (WIDTH, height), "#ffffff")
    draw = ImageDraw.Draw(image)
    fonts = {size: ImageFont.truetype(str(font_path), size) for size in (28, 30, 32, 36, 46)}
    draw.text((54, 28), title, font=fonts[46], fill="#16304a")
    left, plot_width = 408, 770
    for panel_index, panel in enumerate(panels):
        top = 120 + panel_index * panel_height
        draw.text((54, top), panel["title"], font=fonts[36], fill="#16304a")
        values = [group[panel["metric"]] for group in groups]
        maximum = 1.0 if panel.get("percentage") else axis_maximum(values)
        first_y = top + 74
        for tick in range(5):
            x = left + tick * plot_width / 4
            draw.line(
                (x, first_y - 6, x, first_y + max(1, len(groups)) * row_height - 10),
                fill="#e1e6eb",
                width=2,
            )
            value = maximum * tick / 4
            label = f"{value * 100:.0f}%" if panel.get("percentage") else number(value)
            draw.text(
                (x, first_y + max(1, len(groups)) * row_height),
                label,
                font=fonts[28],
                fill="#596775",
                anchor="mt",
            )
        if not groups:
            draw.text((left, first_y + 10), "无运行记录", font=fonts[32], fill="#596775")
        for index, group in enumerate(groups):
            y = first_y + index * row_height
            label = str(group[field])
            labels = DIFFICULTY_LABELS if field == "difficulty" else APP_LABELS
            label = labels.get(label, label)
            draw.text(
                (54, y), clipped(draw, label, fonts[32], left - 78), font=fonts[32], fill="#263c50"
            )
            draw.text(
                (54, y + 37),
                f"{group['width']} × {group['height']}",
                font=fonts[28],
                fill="#596775",
            )
            value = group[panel["metric"]]
            if value is not None:
                end = left + plot_width * min(1, max(0, value / maximum))
                if end > left:
                    draw.rounded_rectangle(
                        (left, y + 17, end, y + 43), radius=6, fill=panel["colour"]
                    )
                text = panel["label"](group, value)
            else:
                draw.line((left + 4, y + 30, left + 26, y + 30), fill="#8b949e", width=4)
                text = panel["missing"](group)
            draw.text((left + plot_width + 22, y + 9), text, font=fonts[30], fill="#263c50")
    y = height - 102
    for line in footer:
        draw.text((54, y), line, font=fonts[28], fill="#596775")
        y += 42
    metadata = PngImagePlugin.PngInfo()
    metadata.add_itxt("Title", title)
    metadata.add_text("Software", "week7_plot.py / Pillow")
    image.save(path, format="PNG", dpi=(DPI, DPI), pnginfo=metadata)
    return {
        "file": path.name,
        "sha256": digest(path),
        "width_px": WIDTH,
        "height_px": height,
        "dpi": DPI,
        "nominal_width_inches": WIDTH / DPI,
    }


def write_matrix(path, groups, field):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(field, "width", "height", *reducer.METRIC_FIELDS),
            lineterminator="\n",
        )
        writer.writeheader()
        for group in groups:
            writer.writerow(
                {
                    **group,
                    "error_category_counts": json.dumps(
                        group["error_category_counts"], ensure_ascii=False, separators=(",", ":")
                    ),
                }
            )


def plot(args):
    runs, sources, source_summary = load_input(args)
    font_path = find_font(args.font)
    apps, difficulties = matrix(runs, "app"), matrix(runs, "difficulty")
    args.output_directory.mkdir(parents=True, exist_ok=False)
    charts = [
        draw_chart(
            args.output_directory / "outcomes_by_app_viewport.png",
            "各应用与视口的成功率和执行器错误率",
            apps,
            "app",
            [
                {
                    "title": "任务成功率",
                    "metric": "success_rate",
                    "percentage": True,
                    "colour": "#278264",
                    "label": lambda row, value: (
                        f"{value:.1%}  {row['success_runs']}/{row['attempted_runs']}"
                    ),
                    "missing": lambda _row: "无运行记录",
                },
                {
                    "title": "执行器错误率",
                    "metric": "action_error_rate",
                    "percentage": True,
                    "colour": "#b44946",
                    "label": lambda row, value: (
                        f"{value:.1%}  {row['action_errors']}/{row['attempted_actions']}"
                    ),
                    "missing": lambda _row: "无执行器调用",
                },
            ],
            font_path,
            [
                "任务成功率按通过次数除以全部尝试次数计算。",
                "执行器错误率按失败调用次数除以全部执行器调用次数计算。",
            ],
        ),
        draw_chart(
            args.output_directory / "elapsed_by_difficulty_viewport.png",
            "各难度与视口的平均执行时间",
            difficulties,
            "difficulty",
            [
                {
                    "title": "全部运行平均耗时（秒）",
                    "metric": "mean_elapsed_seconds",
                    "colour": "#3676a9",
                    "label": lambda row, value: f"{number(value)} 秒  n={row['attempted_runs']}",
                    "missing": lambda _row: "无运行记录",
                },
                {
                    "title": "仅成功运行平均耗时（秒）",
                    "metric": "mean_success_elapsed_seconds",
                    "colour": "#a76e29",
                    "label": lambda row, value: (
                        f"{number(value)} 秒  n={row['success_time_count']}"
                    ),
                    "missing": lambda _row: "无通过样本",
                },
            ],
            font_path,
            [
                "上图纳入全部尝试，下图只统计通过的尝试。",
                "n 为对应分组的样本数。",
            ],
        ),
    ]
    for filename, groups, field in (
        ("app_viewport_metrics.csv", apps, "app"),
        ("difficulty_viewport_metrics.csv", difficulties, "difficulty"),
    ):
        write_matrix(args.output_directory / filename, groups, field)
    if any(digest(source["path"]) != source["sha256"] for source in sources):
        raise ValueError("input changed during plotting; outputs must not be used")
    manifest = {
        "schema_version": "week7.evaluation.plots.v1",
        "sources": sources,
        "raw_input_sha256_from_summary": source_summary.get("raw_input", {}).get("sha256")
        if source_summary
        else None,
        "renderer": {
            "library": "Pillow",
            "version": pillow_version,
            "font": str(font_path),
            "font_sha256": digest(font_path),
            "script_sha256": digest(__file__),
        },
        "global_metrics": reducer.metrics(runs),
        "charts": charts,
        "csv_encoding": "UTF-8 without BOM; null scalars are empty fields",
        "csv_null_input": "Empty error_category fields in runs.csv are interpreted as null; use JSONL to distinguish literal empty strings",
        "matrix_semantics": "Cartesian app/difficulty × observed viewports; no-run cells have zero counts and null rates/means",
        "matrices": {
            name: digest(args.output_directory / name)
            for name in ("app_viewport_metrics.csv", "difficulty_viewport_metrics.csv")
        },
    }
    (args.output_directory / "plot_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="audited run JSONL")
    source.add_argument("--runs-csv", type=Path, help="flat reducer runs.csv")
    source.add_argument("--summary", type=Path, help="summary.json with sibling runs.csv")
    parser.add_argument("--output-directory", type=Path, required=True, help="new output directory")
    parser.add_argument("--font", type=Path, help="Chinese TTF/TTC font")
    args = parser.parse_args(argv)
    try:
        result = plot(args)
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        print(f"Week 7 plotting failed: {exc}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "charts": [chart["file"] for chart in result["charts"]],
                "manifest": str((args.output_directory / "plot_manifest.json").resolve()),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

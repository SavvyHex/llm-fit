"""Turn a results store into a single self-contained static HTML leaderboard.

No external assets, no JavaScript. One section per hardware class, sorted so the
biggest model that still clears the usable-speed threshold comes first.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from html import escape
from typing import Iterable, Optional

DEFAULT_MIN_TG = 5.0

CLASS_LABELS = {
    "laptop-8gb": "8GB laptop",
    "laptop-16gb": "16GB laptop",
    "laptop-32gb": "32GB laptop",
    "desktop-16gb": "16GB desktop",
    "desktop-32gb": "32GB desktop",
    "server-64gb": "64GB server",
    "raspberry-pi-5-8gb": "Raspberry Pi 5 (8GB)",
    "raspberry-pi-5-4gb": "Raspberry Pi 5 (4GB)",
    "raspberry-pi-4-8gb": "Raspberry Pi 4 (8GB)",
}


@dataclass
class Row:
    model_name: str
    params_b: Optional[float]
    quant: str
    context_len: int
    pp_tok_s: Optional[float]
    tg_tok_s: Optional[float]
    ram_peak_gb: Optional[float]
    threads: Optional[int]
    usable: bool


@dataclass
class ClassBlock:
    hardware_class: str
    label: str
    spec: str
    rows: list[Row]
    synthetic: bool

    @property
    def largest_usable(self) -> Optional[Row]:
        for row in self.rows:
            if row.usable:
                return row
        return None


def _spec_line(runs: Iterable[dict]) -> str:
    first = next(iter(runs), None)
    if not first:
        return ""
    bits = []
    if first.get("device_model"):
        bits.append(str(first["device_model"]))
    if first.get("cpu_model"):
        bits.append(str(first["cpu_model"]))
    cores = first.get("physical_cores")
    if cores:
        bits.append(f"{cores} cores")
    ram = first.get("total_ram_gb")
    if ram:
        bits.append(f"{ram:g} GB RAM")
    if first.get("gpu"):
        bits.append(str(first["gpu"]))
    return " · ".join(bits)


def aggregate(runs: Iterable[dict], min_tg: float = DEFAULT_MIN_TG) -> list[ClassBlock]:
    """Group runs by hardware class, one row per model+quant at its best context."""
    by_class: dict[str, list[dict]] = {}
    for run in runs:
        by_class.setdefault(run["hardware_class"], []).append(run)

    blocks: list[ClassBlock] = []
    for hw_class, group in by_class.items():
        best: dict[tuple[str, str], dict] = {}
        for run in group:
            key = (run["model_name"], run["quant"])
            current = best.get(key)
            if current is None or (run.get("tg_tok_s") or 0) > (current.get("tg_tok_s") or 0):
                best[key] = run

        rows = []
        for run in best.values():
            tg = run.get("tg_tok_s")
            rows.append(
                Row(
                    model_name=run["model_name"],
                    params_b=run.get("params_b"),
                    quant=run["quant"],
                    context_len=run["context_len"],
                    pp_tok_s=run.get("pp_tok_s"),
                    tg_tok_s=tg,
                    ram_peak_gb=run.get("ram_peak_gb"),
                    threads=run.get("threads"),
                    usable=bool(tg is not None and tg >= min_tg),
                )
            )
        rows.sort(key=lambda r: (not r.usable, -(r.params_b or 0), -(r.tg_tok_s or 0)))

        blocks.append(
            ClassBlock(
                hardware_class=hw_class,
                label=CLASS_LABELS.get(hw_class, hw_class.replace("-", " ")),
                spec=_spec_line(group),
                rows=rows,
                synthetic=any(run.get("synthetic") for run in group),
            )
        )

    blocks.sort(key=lambda b: (b.hardware_class.startswith("raspberry"), b.hardware_class))
    return blocks


def _fmt(value: Optional[float], digits: int = 1, suffix: str = "") -> str:
    if value is None:
        return "—"
    return f"{value:,.{digits}f}{suffix}"


def _params(value: Optional[float]) -> str:
    if value is None:
        return "—"
    return f"{value:g}B"


CSS = """
:root {
  --ink: #16181d;
  --muted: #5d6470;
  --line: #e3e6ec;
  --bg: #f6f7f9;
  --card: #ffffff;
  --good: #0f7b4f;
  --good-bg: #e7f5ee;
  --slow: #8a5a00;
  --slow-bg: #fdf3e0;
  --accent: #2f5bd6;
}
* { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font: 15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}
.wrap { max-width: 1080px; margin: 0 auto; padding: 40px 24px 72px; }
header.top { margin-bottom: 32px; }
.eyebrow {
  font-size: 12px; letter-spacing: .12em; text-transform: uppercase;
  color: var(--accent); font-weight: 650; margin: 0 0 10px;
}
h1 { font-size: 30px; line-height: 1.2; margin: 0 0 10px; letter-spacing: -0.02em; }
.lede { margin: 0; color: var(--muted); max-width: 68ch; }
.meta { margin-top: 16px; color: var(--muted); font-size: 13px; display: flex; gap: 18px; flex-wrap: wrap; }
.meta b { color: var(--ink); font-weight: 600; }
.banner {
  margin: 0 0 28px; padding: 14px 16px; border-radius: 10px;
  background: var(--slow-bg); border: 1px solid #f0d9a8; color: #5c4300; font-size: 14px;
}
.banner strong { display: block; margin-bottom: 2px; color: #4a3600; }
section.class {
  background: var(--card); border: 1px solid var(--line); border-radius: 14px;
  padding: 22px 22px 6px; margin-bottom: 22px;
}
.class-head { display: flex; align-items: baseline; gap: 12px; flex-wrap: wrap; margin-bottom: 4px; }
.class-head h2 { font-size: 19px; margin: 0; letter-spacing: -0.01em; }
.tag {
  font-size: 11px; letter-spacing: .08em; text-transform: uppercase;
  color: var(--muted); border: 1px solid var(--line); border-radius: 999px; padding: 2px 9px;
}
.spec { margin: 0 0 6px; color: var(--muted); font-size: 13px; }
.headline { margin: 14px 0 18px; font-size: 14px; color: var(--ink); }
.headline span.pick { font-weight: 650; }
.headline span.num { font-variant-numeric: tabular-nums; color: var(--good); font-weight: 650; }
.headline span.none { color: var(--slow); font-weight: 600; }
table { width: 100%; border-collapse: collapse; }
thead th {
  text-align: left; font-size: 11px; letter-spacing: .07em; text-transform: uppercase;
  color: var(--muted); font-weight: 600; padding: 0 12px 8px; border-bottom: 1px solid var(--line);
  white-space: nowrap;
}
thead th.num, tbody td.num { text-align: right; font-variant-numeric: tabular-nums; }
tbody td {
  padding: 11px 12px; border-bottom: 1px solid var(--line); vertical-align: middle; font-size: 14px;
}
tbody tr:last-child td { border-bottom: 0; }
tbody tr.pick-row td { background: #f7fbf9; }
tbody tr.pick-row td:first-child { box-shadow: inset 3px 0 0 var(--good); }
td.model { font-weight: 560; }
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 13px; }
.badge {
  display: inline-block; font-size: 11px; font-weight: 650; letter-spacing: .04em;
  padding: 3px 9px; border-radius: 999px; white-space: nowrap;
}
.badge.ok { color: var(--good); background: var(--good-bg); }
.badge.slow { color: var(--slow); background: var(--slow-bg); }
footer.notes { color: var(--muted); font-size: 13px; margin-top: 30px; }
footer.notes h3 { font-size: 13px; text-transform: uppercase; letter-spacing: .08em; color: var(--muted); margin: 0 0 8px; }
footer.notes ul { margin: 0; padding-left: 18px; }
footer.notes li { margin-bottom: 6px; }
@media (max-width: 720px) {
  .wrap { padding: 26px 14px 48px; }
  h1 { font-size: 24px; }
  section.class { padding: 16px 14px 4px; border-radius: 12px; }
  thead { display: none; }
  tbody tr { display: block; padding: 12px 0; border-bottom: 1px solid var(--line); }
  tbody tr:last-child { border-bottom: 0; }
  tbody td { display: flex; justify-content: space-between; gap: 14px; padding: 3px 0; border: 0; font-size: 13.5px; }
  tbody td::before {
    content: attr(data-label); color: var(--muted); font-size: 12px;
    letter-spacing: .04em; text-transform: uppercase; flex: 0 0 auto;
  }
  tbody td.model { display: block; font-size: 15px; padding-bottom: 6px; }
  tbody td.model::before { display: none; }
  tbody tr.pick-row { background: #f7fbf9; margin: 0 -8px; padding: 12px 8px; border-radius: 8px; }
  tbody tr.pick-row td:first-child { box-shadow: none; }
}
"""


def render_html(
    runs: Iterable[dict],
    min_tg: float = DEFAULT_MIN_TG,
    generated_at: Optional[str] = None,
    title: str = "llm-fit leaderboard",
) -> str:
    """Render the whole page as one string. Caller writes it to disk."""
    runs = list(runs)
    blocks = aggregate(runs, min_tg=min_tg)
    generated_at = generated_at or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    any_synthetic = any(run.get("synthetic") for run in runs)

    parts: list[str] = []
    parts.append("<!DOCTYPE html>")
    parts.append('<html lang="en"><head><meta charset="utf-8">')
    parts.append('<meta name="viewport" content="width=device-width, initial-scale=1">')
    parts.append(f"<title>{escape(title)}</title>")
    parts.append(f"<style>{CSS}</style></head><body><div class=\"wrap\">")

    parts.append('<header class="top">')
    parts.append('<p class="eyebrow">llm-fit</p>')
    parts.append("<h1>What can these machines actually run?</h1>")
    parts.append(
        '<p class="lede">Measured local-LLM throughput per hardware class. Every number below '
        "comes from llama.cpp on the machine named in the row, not from a spec sheet.</p>"
    )
    parts.append('<div class="meta">')
    parts.append(f"<span><b>{len(runs)}</b> runs</span>")
    parts.append(f"<span><b>{len(blocks)}</b> hardware classes</span>")
    parts.append(f"<span>usable speed <b>&ge; {min_tg:g} tok/s</b> generation</span>")
    parts.append(f"<span>generated <b>{escape(generated_at)}</b></span>")
    parts.append("</div></header>")

    if any_synthetic:
        parts.append(
            '<div class="banner"><strong>Synthetic data.</strong>'
            "This page was produced by <code>--dry-run</code>. The numbers are generated to "
            "exercise the pipeline and are not measurements of any machine. Run "
            "<code>llm-fit bench</code> with real models to replace them.</div>"
        )

    if not blocks:
        parts.append("<p>No runs in the store yet.</p>")

    for block in blocks:
        pick = block.largest_usable
        parts.append('<section class="class">')
        parts.append('<div class="class-head">')
        parts.append(f"<h2>{escape(block.label)}</h2>")
        parts.append(f'<span class="tag mono">{escape(block.hardware_class)}</span>')
        if block.synthetic:
            parts.append('<span class="tag">synthetic</span>')
        parts.append("</div>")
        if block.spec:
            parts.append(f'<p class="spec">{escape(block.spec)}</p>')

        if pick:
            parts.append(
                '<p class="headline">Largest model at a usable speed: '
                f'<span class="pick">{escape(pick.model_name)}</span> '
                f'<span class="mono">{escape(pick.quant)}</span> at '
                f'<span class="num">{_fmt(pick.tg_tok_s)} tok/s</span> generation, '
                f'{pick.context_len:,} token context.</p>'
            )
        else:
            parts.append(
                '<p class="headline"><span class="none">No measured run clears '
                f"{min_tg:g} tok/s</span> on this machine.</p>"
            )

        parts.append("<table><thead><tr>")
        for head, css in (
            ("Model", ""), ("Params", "num"), ("Quant", ""), ("Context", "num"),
            ("Prompt tok/s", "num"), ("Gen tok/s", "num"), ("Peak RAM", "num"), ("Verdict", ""),
        ):
            parts.append(f'<th class="{css}">{head}</th>')
        parts.append("</tr></thead><tbody>")

        for row in block.rows:
            classes = "pick-row" if row is pick else ""
            parts.append(f'<tr class="{classes}">')
            parts.append(
                f'<td class="model" data-label="Model">{escape(row.model_name)}</td>'
            )
            parts.append(f'<td class="num" data-label="Params">{_params(row.params_b)}</td>')
            parts.append(f'<td data-label="Quant"><span class="mono">{escape(row.quant)}</span></td>')
            parts.append(f'<td class="num" data-label="Context">{row.context_len:,}</td>')
            parts.append(f'<td class="num" data-label="Prompt tok/s">{_fmt(row.pp_tok_s)}</td>')
            parts.append(f'<td class="num" data-label="Gen tok/s">{_fmt(row.tg_tok_s)}</td>')
            parts.append(f'<td class="num" data-label="Peak RAM">{_fmt(row.ram_peak_gb, 2, " GB")}</td>')
            if row.usable:
                parts.append('<td data-label="Verdict"><span class="badge ok">usable</span></td>')
            else:
                parts.append('<td data-label="Verdict"><span class="badge slow">too slow</span></td>')
            parts.append("</tr>")
        parts.append("</tbody></table></section>")

    parts.append('<footer class="notes"><h3>How to read this</h3><ul>')
    parts.append(
        "<li>Generation speed is what decides usability. Below about "
        f"{min_tg:g} tok/s a model reads slower than most people read, and long answers stop "
        "being worth waiting for.</li>"
    )
    parts.append(
        "<li>Each model appears once, at the context length where it ran fastest. Context length "
        "is shown so you can see what was actually loaded.</li>"
    )
    parts.append(
        "<li>Peak RAM is the resident set of the llama.cpp process during the run, sampled every "
        "200&nbsp;ms. It is not total system memory and it does not include the OS page cache.</li>"
    )
    parts.append(
        "<li>Results are only comparable within one llama.cpp build. A different version, backend "
        "or thread count moves these numbers.</li>"
    )
    parts.append(
        "<li>Laptops throttle. A long run on a thin chassis measures the cooler as much as the CPU.</li>"
    )
    parts.append("</ul></footer>")
    parts.append("</div></body></html>")
    return "\n".join(parts)

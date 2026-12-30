#!/usr/bin/env python3
"""Read CSV logs from benchmarks/logs/ and generate benchmarks/plots/index.html."""

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = ROOT / "benchmarks" / "logs"
OUT_FILE = ROOT / "benchmarks" / "plots" / "index.html"

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>MyTorch Logs</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
  <style>
    body {
      font-family: system-ui, sans-serif;
      max-width: 1200px;
      margin: 30px auto;
      padding: 0 20px;
      background: #121212;
      color: #e5e5e5;
    }
    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 20px;
    }
    .selectors {
      display: flex;
      gap: 12px;
      align-items: center;
    }
    select {
      font-size: 0.95rem;
      padding: 6px 12px;
      background: #1e1e1e;
      color: #e5e5e5;
      border: 1px solid #333;
      border-radius: 4px;
    }
    .charts {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 20px;
    }
    .box {
      background: #1e1e1e;
      border: 1px solid #333;
      border-radius: 6px;
      padding: 16px;
    }
  </style>
</head>
<body>
  <header>
    <h2>MyTorch Training Logs</h2>
    <div class="selectors">
      <label>Run A: <select id="runA"></select></label>
      <label>Compare: <select id="runB"><option value="">None</option></select></label>
    </div>
  </header>

  <div class="charts">
    <div class="box"><canvas id="lossChart"></canvas></div>
    <div class="box"><canvas id="accChart"></canvas></div>
  </div>

  <script>
    const RUNS = __DATA__;
    Chart.defaults.color = "#a3a3a3";
    Chart.defaults.borderColor = "#2a2a2a";

    const selectA = document.getElementById("runA");
    const selectB = document.getElementById("runB");

    Object.keys(RUNS).reverse().forEach(name => {
      selectA.add(new Option(name, name));
      selectB.add(new Option(name, name));
    });

    function createChart(id, title) {
      return new Chart(document.getElementById(id), {
        type: "line",
        data: {},
        options: {
          plugins: {
            title: { display: true, text: title, color: "#e5e5e5" }
          }
        }
      });
    }

    const lossChart = createChart("lossChart", "Loss per Epoch");
    const accChart = createChart("accChart", "Accuracy (%) per Epoch");

    function line(label, rows, key, color, dashed) {
      return {
        label: label,
        data: rows.map(r => r[key]),
        borderColor: color,
        borderDash: dashed ? [6, 4] : [],
        tension: 0.1
      };
    }

    function buildLossSets(name, dashed) {
      if (!name) return [];
      const rows = RUNS[name];
      const tag = selectB.value ? ` (${name})` : "";
      return [
        line("Train Loss" + tag, rows, "train_loss", "#3b82f6", dashed),
        line("Test Loss"  + tag, rows, "test_loss",  "#ef4444", dashed),
        line("Val Loss"   + tag, rows, "val_loss",   "#22c55e", dashed)
      ];
    }

    function buildAccSets(name, dashed) {
      if (!name) return [];
      const rows = RUNS[name];
      const tag = selectB.value ? ` (${name})` : "";
      return [
        line("Full + Color"  + tag, rows, "acc_full_color",    "#3b82f6", dashed),
        line("Full"          + tag, rows, "acc_full",          "#f59e0b", dashed),
        line("Check/Nothing" + tag, rows, "acc_check_nothing", "#22c55e", dashed)
      ];
    }

    function render() {
      const a = selectA.value;
      const b = selectB.value;
      const maxLen = Math.max(RUNS[a].length, b ? RUNS[b].length : 0);
      const epochs = Array.from({ length: maxLen }, (_, i) => i + 1);

      lossChart.data = {
        labels: epochs,
        datasets: [...buildLossSets(a, false), ...buildLossSets(b, true)]
      };
      lossChart.update();

      accChart.data = {
        labels: epochs,
        datasets: [...buildAccSets(a, false), ...buildAccSets(b, true)]
      };
      accChart.update();
    }

    selectA.onchange = render;
    selectB.onchange = render;
    render();
  </script>
</body>
</html>
"""


def natural_sort_key(path: Path):
    return [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", path.stem)]


def load_logs() -> dict:
    runs = {}
    for path in sorted(LOGS_DIR.glob("*.csv"), key=natural_sort_key):
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        if rows:
            runs[path.stem] = [
                {k: float(v) if k != "epoch" else int(v) for k, v in r.items() if v}
                for r in rows
            ]
    return runs


def main():
    runs = load_logs()
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    html = HTML_TEMPLATE.replace("__DATA__", json.dumps(runs))
    OUT_FILE.write_text(html)
    print(f"Generated {OUT_FILE} ({len(runs)} runs)")


if __name__ == "__main__":
    main()

"""On-demand report and analysis export utilities (JSON, CSV, Markdown, HTML)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Sequence

import pandas as pd


class ReportExporter:
    """Serializes NewsBot 2.0 analysis payloads into shareable report formats."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def to_json(self, payload: Any, filename: str = "newsbot_report.json") -> Path:
        """Write structured JSON report with UTF-8 encoding."""
        target = self.output_dir / filename
        target.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return target

    def to_csv(self, records: Sequence[Dict[str, Any]], filename: str = "newsbot_batch.csv") -> Path:
        """Flatten batch analysis records into CSV."""
        target = self.output_dir / filename
        pd.DataFrame(list(records)).to_csv(target, index=False, encoding="utf-8")
        return target

    def to_markdown(
        self, title: str, insights: Sequence[str], records: Sequence[Dict[str, Any]], filename: str = "newsbot_briefing.md"
    ) -> Path:
        """Generate a readable Markdown intelligence briefing."""
        target = self.output_dir / filename
        lines = [
            f"# {title}",
            "",
            f"_Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}_",
            "",
            "## Key Insights",
            "",
            *[f"- {ins}" for ins in insights],
            "",
            "## Article Highlights",
            "",
        ]
        for idx, rec in enumerate(records[:20], start=1):
            cat = rec.get("classification", {}).get("category", rec.get("category", "unknown"))
            sent = rec.get("sentiment", {}).get("label", rec.get("sentiment_label", "neutral"))
            summary = rec.get("summary", {}).get("summary", rec.get("text", "")[:180])
            lines.append(f"### {idx}. [{str(cat).title()} | {sent}]")
            lines.append(str(summary))
            lines.append("")
        target.write_text("\n".join(lines), encoding="utf-8")
        return target

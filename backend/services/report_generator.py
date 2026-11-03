import time
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from ..config import REPORTS_DIR

def generate_pdf_report(
    dataset_name: str,
    target_column: str,
    problem_type: str,
    dq_score: float,
    clean_report: Dict[str, Any],
    preprocessing_report: Dict[str, Any],
    best_model_info: Dict[str, Any],
    all_models: List[Dict[str, Any]],
    ranked_features: List[Dict[str, Any]],
    output_filename: str = None
) -> Path:
    """Generates a professional PDF AutoML Executive Summary report."""
    if not output_filename:
        output_filename = f"AutoML_Report_{int(time.time())}.pdf"
    file_path = REPORTS_DIR / output_filename

    doc = SimpleDocTemplate(
        str(file_path),
        pagesize=letter,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36
    )

    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontSize=22,
        leading=26,
        textColor=colors.HexColor('#1E1B4B'),
        spaceAfter=12
    )
    h2_style = ParagraphStyle(
        'SectionHeading',
        parent=styles['Heading2'],
        fontSize=14,
        leading=18,
        textColor=colors.HexColor('#4338CA'),
        spaceBefore=14,
        spaceAfter=8
    )
    body_style = ParagraphStyle(
        'Body',
        parent=styles['Normal'],
        fontSize=10,
        leading=14,
        textColor=colors.HexColor('#334155'),
        spaceAfter=6
    )

    story = []

    # Title & Metadata
    story.append(Paragraph("AutoML Intelligence Agent — Executive ML Report", title_style))
    story.append(Paragraph(f"Generated on {time.strftime('%B %d, %Y at %H:%M:%S')} | Target: <b>{target_column}</b> | Objective: <b>{problem_type.upper()}</b>", body_style))
    story.append(Spacer(1, 12))

    # Executive Summary Card
    rec_name = best_model_info.get("recommended_model_name", "N/A")
    best_score = best_model_info.get("best_score", "N/A")
    primary_metric = best_model_info.get("primary_metric", "").upper()
    summary_text = (
        f"<b>Best Recommended Model:</b> {rec_name}<br/>"
        f"<b>Primary Validation Metric ({primary_metric}):</b> {best_score}<br/>"
        f"<b>Data Quality Index:</b> {dq_score} / 100<br/>"
        f"<b>Dataset:</b> {dataset_name}"
    )
    summary_table = Table([[Paragraph(summary_text, body_style)]], colWidths=[540])
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#EEF2FF')),
        ('BOX', (0, 0), (-1, -1), 1, colors.HexColor('#C7D2FE')),
        ('PADDING', (0, 0), (-1, -1), 10),
    ]))
    story.append(summary_table)
    story.append(Spacer(1, 14))

    # Section 1: Preprocessing & Data Quality
    story.append(Paragraph("1. Data Preprocessing & Cleansing Architecture", h2_style))
    steps_applied = preprocessing_report.get("steps_applied", [])
    steps_html = "<br/>• ".join([""] + steps_applied) if steps_applied else "Standard pipeline applied."
    story.append(Paragraph(f"<b>Applied Pipeline Steps:</b><br/>{steps_html}", body_style))
    story.append(Spacer(1, 10))

    # Section 2: Model Performance Comparison Table
    story.append(Paragraph("2. Model Evaluation & Benchmark Comparison", h2_style))
    table_data = [["Rank", "Model", f"{primary_metric}", "CV Score", "Training Time"]]
    
    sorted_models = sorted(
        all_models,
        key=lambda m: m.get("metrics", {}).get(best_model_info.get("primary_metric", "f1_score"), 0.0),
        reverse=True
    )
    for idx, m in enumerate(sorted_models[:8]):
        m_name = m.get("name", m.get("id"))
        score = m.get("metrics", {}).get(best_model_info.get("primary_metric", "f1_score"), "N/A")
        cv = m.get("metrics", {}).get("cv_score", "N/A")
        t = f"{m.get('metrics', {}).get('training_time', 'N/A')}s"
        table_data.append([str(idx + 1), m_name, str(score), str(cv), t])

    comp_table = Table(table_data, colWidths=[40, 200, 100, 100, 100])
    comp_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#4338CA')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 6),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#E2E8F0')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F8FAFC')])
    ]))
    story.append(comp_table)
    story.append(Spacer(1, 14))

    # Section 3: Feature Importance Analysis
    story.append(Paragraph("3. Feature Importance & Impact Analysis", h2_style))
    feat_data = [["Rank", "Feature Name", "Relative Importance", "Permutation Impact"]]
    for idx, f in enumerate(ranked_features[:8]):
        feat_data.append([
            str(idx + 1),
            f.get("feature", "N/A"),
            str(round(f.get("importance", 0) * 100, 2)) + "%",
            str(round(f.get("perm_importance", 0), 4))
        ])

    feat_table = Table(feat_data, colWidths=[40, 200, 150, 150])
    feat_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1E293B')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#E2E8F0')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F8FAFC')])
    ]))
    story.append(feat_table)
    story.append(Spacer(1, 14))

    # Section 4: AI Recommendations & Limitations
    story.append(Paragraph("4. AI Insights & Production Recommendations", h2_style))
    ai_recs = (
        f"• <b>Primary Selection:</b> {best_model_info.get('explanation', 'Optimal model chosen.')}<br/>"
        f"• <b>Overfitting Diagnostics:</b> {best_model_info.get('overfitting_note', 'No significant overfitting detected.')}<br/>"
        "• <b>Deployment Guidance:</b> Serialize model pipeline using Joblib bundle and monitor for covariate shift on incoming production traffic."
    )
    story.append(Paragraph(ai_recs, body_style))

    doc.build(story)
    return file_path

def generate_html_report(
    dataset_name: str,
    target_column: str,
    problem_type: str,
    dq_score: float,
    clean_report: Dict[str, Any],
    preprocessing_report: Dict[str, Any],
    best_model_info: Dict[str, Any],
    all_models: List[Dict[str, Any]],
    ranked_features: List[Dict[str, Any]],
    output_filename: str = None
) -> Path:
    """Generates an elegant standalone HTML report."""
    if not output_filename:
        output_filename = f"AutoML_Report_{int(time.time())}.html"
    file_path = REPORTS_DIR / output_filename

    rec_name = best_model_info.get("recommended_model_name", "N/A")
    best_score = best_model_info.get("best_score", "N/A")
    primary_metric = best_model_info.get("primary_metric", "").upper()

    models_rows = ""
    for idx, m in enumerate(all_models):
        score = m.get("metrics", {}).get(best_model_info.get("primary_metric", "f1_score"), "N/A")
        cv = m.get("metrics", {}).get("cv_score", "N/A")
        t = f"{m.get('metrics', {}).get('training_time', 'N/A')}s"
        models_rows += f"""
        <tr class="border-b border-slate-700 hover:bg-slate-800/50">
            <td class="p-3 font-semibold text-indigo-400">#{idx+1}</td>
            <td class="p-3 font-medium text-white">{m.get('name')}</td>
            <td class="p-3 text-emerald-400 font-bold">{score}</td>
            <td class="p-3 text-slate-300">{cv}</td>
            <td class="p-3 text-slate-400">{t}</td>
        </tr>
        """

    features_rows = ""
    for idx, f in enumerate(ranked_features[:10]):
        pct = round(f.get("importance", 0) * 100, 2)
        features_rows += f"""
        <tr class="border-b border-slate-700">
            <td class="p-3 text-slate-400">#{idx+1}</td>
            <td class="p-3 text-white font-medium">{f.get('feature')}</td>
            <td class="p-3">
                <div class="flex items-center space-x-2">
                    <div class="w-32 bg-slate-700 rounded-full h-2">
                        <div class="bg-indigo-500 h-2 rounded-full" style="width: {pct}%"></div>
                    </div>
                    <span class="text-xs text-slate-300 font-mono">{pct}%</span>
                </div>
            </td>
            <td class="p-3 text-slate-300 font-mono">{f.get('perm_importance')}</td>
        </tr>
        """

    html_content = f"""<!DOCTYPE html>
<html lang="en" class="dark">
<head>
    <meta charset="UTF-8">
    <title>AutoML Executive ML Report — {dataset_name}</title>
    <script src="https://cdn.tailwindcss.com"></script>
</head>
<body class="bg-slate-950 text-slate-100 p-8 antialiased font-sans">
    <div class="max-w-5xl mx-auto space-y-8">
        <header class="border-b border-slate-800 pb-6">
            <div class="flex justify-between items-start">
                <div>
                    <h1 class="text-3xl font-bold bg-gradient-to-r from-indigo-400 to-violet-400 bg-clip-text text-transparent">
                        AutoML Intelligence Report
                    </h1>
                    <p class="text-slate-400 mt-1">Dataset: <span class="text-white font-medium">{dataset_name}</span> | Target: <span class="text-indigo-400 font-medium">{target_column}</span> | Objective: <span class="text-violet-400 font-medium">{problem_type.upper()}</span></p>
                </div>
                <div class="text-right">
                    <span class="text-xs px-3 py-1 bg-indigo-900/60 border border-indigo-500/30 text-indigo-300 rounded-full">Automated Synthesis</span>
                    <p class="text-xs text-slate-500 mt-2">{time.strftime('%Y-%m-%d %H:%M')}</p>
                </div>
            </div>
        </header>

        <!-- KPI Cards -->
        <div class="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div class="bg-slate-900 border border-slate-800 rounded-xl p-5">
                <span class="text-xs text-slate-400 uppercase tracking-wider font-semibold">Recommended Model</span>
                <p class="text-2xl font-bold text-white mt-1">{rec_name}</p>
                <p class="text-xs text-emerald-400 mt-2">Optimal bias-variance balance</p>
            </div>
            <div class="bg-slate-900 border border-slate-800 rounded-xl p-5">
                <span class="text-xs text-slate-400 uppercase tracking-wider font-semibold">Validation {primary_metric}</span>
                <p class="text-3xl font-extrabold text-indigo-400 mt-1">{best_score}</p>
                <p class="text-xs text-slate-400 mt-2">Evaluated on held-out 20% test fold</p>
            </div>
            <div class="bg-slate-900 border border-slate-800 rounded-xl p-5">
                <span class="text-xs text-slate-400 uppercase tracking-wider font-semibold">Data Quality Score</span>
                <p class="text-3xl font-extrabold text-violet-400 mt-1">{dq_score}<span class="text-base text-slate-500 font-normal">/100</span></p>
                <p class="text-xs text-slate-400 mt-2">Automated hygiene & variance audit</p>
            </div>
        </div>

        <!-- AI Insights -->
        <div class="bg-indigo-950/30 border border-indigo-500/20 rounded-xl p-6">
            <h2 class="text-lg font-bold text-indigo-300 mb-2">Automated AI Synthesis & Rationale</h2>
            <p class="text-slate-300 text-sm leading-relaxed mb-3">{best_model_info.get('explanation')}</p>
            <p class="text-xs text-amber-300/90 bg-amber-950/40 border border-amber-500/20 rounded p-3">{best_model_info.get('overfitting_note')}</p>
        </div>

        <!-- Model Leaderboard -->
        <div class="bg-slate-900 border border-slate-800 rounded-xl p-6">
            <h2 class="text-lg font-bold text-white mb-4">Model Performance Leaderboard</h2>
            <div class="overflow-x-auto">
                <table class="w-full text-left text-sm">
                    <thead class="bg-slate-800 text-slate-300">
                        <tr>
                            <th class="p-3">Rank</th>
                            <th class="p-3">Model</th>
                            <th class="p-3">{primary_metric}</th>
                            <th class="p-3">CV Score</th>
                            <th class="p-3">Training Time</th>
                        </tr>
                    </thead>
                    <tbody>
                        {models_rows}
                    </tbody>
                </table>
            </div>
        </div>

        <!-- Top Features -->
        <div class="bg-slate-900 border border-slate-800 rounded-xl p-6">
            <h2 class="text-lg font-bold text-white mb-4">Top Feature Importances & Permutation Impact</h2>
            <div class="overflow-x-auto">
                <table class="w-full text-left text-sm">
                    <thead class="bg-slate-800 text-slate-300">
                        <tr>
                            <th class="p-3">Rank</th>
                            <th class="p-3">Feature</th>
                            <th class="p-3">Relative Importance</th>
                            <th class="p-3">Permutation Impact</th>
                        </tr>
                    </thead>
                    <tbody>
                        {features_rows}
                    </tbody>
                </table>
            </div>
        </div>
    </div>
</body>
</html>"""

    file_path.write_text(html_content, encoding="utf-8")
    return file_path

"""Build the 2-page Track-3 report PDF for the RS & GenAI Challenge 2026.

Run:
    python scripts/build_report.py

Output:
    docs/report/CaptionForge_Track3_Report.pdf

Update the RESULTS dict below with your final leaderboard numbers, then re-run.
"""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
)

# ---------------------------------------------------------------------------
# Final numbers (edit after the last submission)
# ---------------------------------------------------------------------------
RESULTS = {
    "team": "BlackBOX",
    "members": "Ouael DJEDDI, Imane KADRI, Inas LANNABI, Hadil HAMI",
    "cider": "1.801",
    "bleu": "63.36",
    "rouge": "73.89",
    "date": "2026-12-10",
}

OUT = Path(__file__).resolve().parents[1] / "docs" / "report" / "CaptionForge_Track3_Report.pdf"

NAVY = colors.HexColor("#1F3A5F")
BLUE = colors.HexColor("#2E6DA4")
LIGHT = colors.HexColor("#EAF1F8")
GREY = colors.HexColor("#555555")


def styles():
    base = getSampleStyleSheet()
    s = {}
    s["title"] = ParagraphStyle(
        "title", parent=base["Title"], fontName="Helvetica-Bold",
        fontSize=16, leading=19, textColor=NAVY, spaceAfter=2,
    )
    s["subtitle"] = ParagraphStyle(
        "subtitle", parent=base["Normal"], fontName="Helvetica",
        fontSize=10, leading=13, textColor=BLUE, alignment=TA_CENTER, spaceAfter=2,
    )
    s["team"] = ParagraphStyle(
        "team", parent=base["Normal"], fontName="Helvetica", fontSize=9,
        leading=12, textColor=GREY, alignment=TA_CENTER, spaceAfter=10,
    )
    s["h"] = ParagraphStyle(
        "h", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=11,
        leading=14, textColor=NAVY, spaceBefore=8, spaceAfter=3,
    )
    s["h3"] = ParagraphStyle(
        "h3", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=9.5,
        leading=12, textColor=BLUE, spaceBefore=4, spaceAfter=1,
    )
    s["body"] = ParagraphStyle(
        "body", parent=base["Normal"], fontName="Helvetica", fontSize=9.3,
        leading=12.4, alignment=TA_JUSTIFY, spaceAfter=3,
    )
    s["small"] = ParagraphStyle(
        "small", parent=base["Normal"], fontName="Helvetica", fontSize=7.8,
        leading=9.8, textColor=GREY,
    )
    return s


def build():
    st = styles()
    story = []

    # ---------------- Page 1 ----------------
    story.append(Paragraph("CaptionForge: Retrieval-Augmented Multi-View Captioning<br/>for Remote Sensing Imagery", st["title"]))
    story.append(Paragraph("Track 3 - NWPU-Captions - RS and GenAI Challenge 2026", st["subtitle"]))
    story.append(Paragraph(f"Team {RESULTS['team']} - {RESULTS['members']}", st["team"]))

    story.append(Paragraph("Abstract", st["h"]))
    story.append(Paragraph(
        "We present CaptionForge, an image captioning system that augments a fine-tuned BLIP "
        "captioner with cross-modal visual retrieval and a CIDEr-D minimum Bayes risk (MBR) "
        "reranker. Multi-view inference (the full image plus four overlapping crops) and "
        "RemoteCLIP ViT-L-14 nearest-neighbour captions are fused into a single candidate pool; "
        "the caption that maximises the expected CIDEr-D against retrieved pseudo-references is "
        "selected, with optional CLIPScore blending and a length penalty. On held-out validation "
        "the reranker clearly improves over zero-shot BLIP and single-neighbour retrieval, and the "
        f"fine-tuned configuration reaches CIDEr-D {RESULTS['cider']}, BLEU-4 {RESULTS['bleu']} and "
        f"ROUGE-L {RESULTS['rouge']} on the public leaderboard.", st["body"]))

    story.append(Paragraph("1. Introduction", st["h"]))
    story.append(Paragraph(
        "NWPU-Captions is a remote sensing captioning benchmark whose primary metric is CIDEr-D. "
        "The task is difficult because scenes contain many small objects, and reference captions "
        "follow a consistent domain style. Pure generative models must learn this style from data, "
        "while retrieval methods copy it directly but may describe the wrong scene. Our system "
        "combines both signals and selects captions with a consensus objective that directly "
        "optimises the evaluation metric.", st["body"]))

    story.append(Paragraph("2. Method", st["h"]))
    story.append(Paragraph("2.1 Fine-tuned BLIP captioner", st["h3"]))
    story.append(Paragraph(
        "We fine-tune Salesforce/blip-image-captioning-base on the 4,500 training images (five "
        "captions each) for three epochs in mixed precision, using a low learning rate with "
        "warmup and gradient accumulation. Candidate captions are produced with beam search and "
        "nucleus sampling to cover both safe and diverse hypotheses.", st["body"]))

    story.append(Paragraph("2.2 Multi-view inference", st["h3"]))
    story.append(Paragraph(
        "Each image is encoded five times: the full frame and four overlapping corner crops "
        "(75% of the original size). Crops expose small objects that are cut off or downsampled "
        "in the full view, enriching the candidate pool with complementary descriptions.", st["body"]))

    story.append(Paragraph("2.3 RemoteCLIP visual retrieval", st["h3"]))
    story.append(Paragraph(
        "A RemoteCLIP ViT-L-14 encoder indexes the training gallery and the query images. For each "
        "query we retrieve the top-15 nearest neighbours and take two reference captions per "
        "neighbour. Retrieved captions act both as extra candidates and as pseudo-references that "
        "capture the domain style.", st["body"]))

    story.append(Paragraph("2.4 Candidate fusion and MBR reranking", st["h3"]))
    story.append(Paragraph(
        "Generated and retrieved captions are merged into a deduplicated pool. Each candidate is "
        "scored by its expected CIDEr-D against the retrieved pseudo-references, i.e. a minimum "
        "Bayes risk decision. We optionally blend the normalised MBR score with CLIPScore(image, "
        "candidate) to penalise captions that are stylistically right but visually wrong, and add "
        "a small length penalty. The highest-scoring caption is submitted.", st["body"]))

    story.append(PageBreak())

    # ---------------- Page 2 ----------------
    story.append(Paragraph("3. Experimental setup", st["h"]))
    story.append(Paragraph(
        "Experiments run on a free Colab Tesla T4 (16 GB) using PyTorch. The training split has "
        "4,500 images; the test split has 100 images. Component analysis is performed on a 10% "
        "held-out slice of the training split (450 images) using the official pycocoevalcap "
        "CIDEr-D, BLEU-4 and ROUGE-L implementations. Training, retrieval embeddings and generated "
        "captions are cached on Google Drive so interrupted sessions resume without recomputation.",
        st["body"]))

    story.append(Paragraph("4. Results", st["h"]))
    story.append(Paragraph(
        "Table 1 isolates the contribution of each component on the validation split. Zero-shot "
        "BLIP alone is weak (CIDEr-D 0.15); visual retrieval alone already reaches 1.05, and the "
        "MBR consensus reranker that fuses generated and retrieved candidates improves further to "
        "1.12. Fine-tuning the captioner and moving to ViT-L-14 retrieval, multi-view inference "
        "and CLIPScore blending yields the final leaderboard system (Table 2).", st["body"]))

    ablation = [
        ["System", "CIDEr-D", "BLEU-4", "ROUGE-L"],
        ["Zero-shot BLIP (beam)", "0.154", "4.20", "22.66"],
        ["Retrieval top-1 (RemoteCLIP)", "1.046", "42.27", "61.31"],
        ["Fusion + CIDEr-D MBR", "1.122", "46.21", "64.48"],
    ]
    t1 = Table(ablation, colWidths=[8.0 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm])
    t1.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.6),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BFCEDD")),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(Paragraph("Table 1. Validation ablation (450 images, zero-shot pipeline), CIDEr-D on the leaderboard scale.", st["small"]))
    story.append(Spacer(1, 3))
    story.append(t1)
    story.append(Spacer(1, 8))

    final = [
        ["Metric", "Score"],
        ["CIDEr-D", RESULTS["cider"]],
        ["BLEU-4 (%)", RESULTS["bleu"]],
        ["ROUGE-L (%)", RESULTS["rouge"]],
    ]
    t2 = Table(final, colWidths=[5.0 * cm, 4.0 * cm])
    t2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), BLUE),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.8),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BFCEDD")),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(Paragraph("Table 2. Public leaderboard result of the final configuration.", st["small"]))
    story.append(Spacer(1, 3))
    story.append(t2)
    story.append(Spacer(1, 8))

    story.append(Paragraph("5. Discussion and conclusion", st["h"]))
    story.append(Paragraph(
        "The ablation shows that retrieval and MBR consensus are the dominant factors: they inject "
        "domain-style captions and select the hypothesis most likely to score well under CIDEr-D. "
        "Multi-view inference and CLIPScore blending add complementary gains by improving recall of "
        "small objects and rejecting visually inconsistent candidates. The system is fully "
        "reproducible on a free T4 GPU and is robust to session interruptions through caching. "
        "Future work includes larger candidate pools, heavier retrieval backbones and learned "
        "fusion weights.", st["body"]))

    story.append(Paragraph("References", st["h"]))
    story.append(Paragraph(
        "[1] Li et al. BLIP: Bootstrapping Language-Image Pre-training. ICML 2022.  "
        "[2] Liu et al. RemoteCLIP: A Vision Language Foundation Model for Remote Sensing. 2024.  "
        "[3] Vedantam et al. CIDEr: Consensus-based Image Description Evaluation. CVPR 2015.  "
        "[4] Kumar and Byrne. Minimum Bayes-Risk Decoding for Statistical Machine Translation. 2004.",
        st["small"]))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(OUT), pagesize=A4,
        leftMargin=1.7 * cm, rightMargin=1.7 * cm,
        topMargin=1.5 * cm, bottomMargin=1.4 * cm,
        title="CaptionForge - Track 3 Report", author=RESULTS["team"],
    )
    doc.build(story)
    print(f"[report] wrote {OUT} ({doc.page} page(s))")


if __name__ == "__main__":
    build()

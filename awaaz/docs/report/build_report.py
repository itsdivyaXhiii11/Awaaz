# ruff: noqa: E501
"""Build the Awaaz project report in DOCX, PDF and Markdown.

Owner: C. Run from the repo root:

    python docs/report/build_report.py

Requires python-docx, reportlab and matplotlib (pip install python-docx reportlab
matplotlib). Outputs:
    docs/report/Awaaz_Project_Report.docx
    docs/report/Awaaz_Project_Report.pdf
    docs/report/Awaaz_Project_Report.md
    docs/report/assets/*.png
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image as PILImage
from reportlab.lib import colors as rl_colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, inch
from reportlab.platypus import (
    CondPageBreak,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus import Image as RLImage

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "docs" / "report"
ASSETS = REPORT_DIR / "assets"
OUT_DOCX = REPORT_DIR / "Awaaz_Project_Report.docx"
OUT_PDF = REPORT_DIR / "Awaaz_Project_Report.pdf"
OUT_MD = REPORT_DIR / "Awaaz_Project_Report.md"

INK = (0x15 / 255, 0x13 / 255, 0x21 / 255)
MUTED = (0x4B / 255, 0x55 / 255, 0x63 / 255)
VIOLET = (0x6D / 255, 0x28 / 255, 0xD9 / 255)
PINK = (0xDB / 255, 0x27 / 255, 0x77 / 255)
AMBER = (0xB4 / 255, 0x53 / 255, 0x09 / 255)
GREEN = (0x04 / 255, 0x78 / 255, 0x57 / 255)
RED = (0xB9 / 255, 0x1C / 255, 0x1C / 255)
LIGHT_VIOLET = (0xED / 255, 0xE9 / 255, 0xFE / 255)
LIGHT_PINK = (0xFC / 255, 0xE7 / 255, 0xF3 / 255)
LIGHT_AMBER = (0xFE / 255, 0xF3 / 255, 0xC7 / 255)
LIGHT_GREEN = (0xD1 / 255, 0xFA / 255, 0xE5 / 255)
LIGHT_RED = (0xFE / 255, 0xE2 / 255, 0xE2 / 255)
CODE_BG = (0x11 / 255, 0x17 / 255, 0x2A / 255)
CODE_BG_HEX = "11172A"


# --------------------------------------------------------------------------- figures
def _box(ax, x, y, w, h, title, sub="", edge=VIOLET, fill=(1, 1, 1), title_size=10.5):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.5, edgecolor=edge, facecolor=fill, zorder=2,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h * (0.68 if sub else 0.5), title, ha="center", va="center",
            fontsize=title_size, fontweight="bold", color=INK, zorder=3)
    if sub:
        ax.text(x + w / 2, y + h * 0.31, sub, ha="center", va="center",
                fontsize=7.8, color=MUTED, zorder=3)


def _arrow(ax, x1, y1, x2, y2, color=VIOLET):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13,
        linewidth=1.6, color=color, zorder=1, shrinkA=0, shrinkB=0,
    ))


def build_assets() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)

    # Architecture flow figure
    fig, ax = plt.subplots(figsize=(12.4, 4.9), dpi=200)
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 5.0)
    ax.axis("off")
    fig.patch.set_facecolor("#F7F5FA")
    ax.set_facecolor("#F7F5FA")
    ax.text(0.15, 4.78, "Awaaz end-to-end architecture", fontsize=15,
            fontweight="bold", color=INK)
    flow = [
        (0.15, 3.2, 1.25, 1.15, "Audio in", "16 kHz mono", VIOLET),
        (1.8, 3.2, 1.75, 1.15, "Frozen WavLM", "base-plus · 50 Hz", INK),
        (3.95, 3.08, 2.0, 1.38, "Four heads", "CTC · 192 · 64 · 64", VIOLET),
        (6.35, 3.2, 1.5, 1.15, "Four codes", "content · speaker\nstyle · room", PINK),
        (8.25, 3.2, 1.45, 1.15, "Mel decoder", "80-bin log-mel\n62.5 Hz", AMBER),
        (10.1, 3.2, 1.45, 1.15, "HiFi-GAN", "pretrained\nvocoder", GREEN),
        (11.95, 3.2, 1.1, 1.15, "Audio out", "rebuilt WAV", INK),
    ]
    fills = {
        VIOLET: (0xED / 255, 0xE9 / 255, 0xFE / 255),
        PINK: (0xFC / 255, 0xE7 / 255, 0xF3 / 255),
        AMBER: (0xFE / 255, 0xF3 / 255, 0xC7 / 255),
        GREEN: (0xD1 / 255, 0xFA / 255, 0xE5 / 255),
        INK: (1, 1, 1),
    }
    for x, y, w, h, title, sub, col in flow:
        _box(ax, x, y, w, h, title, sub, edge=col, fill=fills[col], title_size=10)
    for x in (1.43, 3.6, 6.0, 7.9, 9.78, 11.59):
        _arrow(ax, x, 3.77, x + 0.31, 3.77)
    # training strip
    strip = FancyBboxPatch(
        (0.15, 1.95), 12.9, 0.78, boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.3, edgecolor="#2B3654", facecolor="#11172A", zorder=2,
    )
    ax.add_patch(strip)
    ax.text(0.4, 2.34, "Training signals", fontsize=9.5, fontweight="bold",
            color="#A5B4FC", va="center", zorder=3)
    ax.text(2.05, 2.34,
            "mel L1 reconstruction  ·  CTC content  ·  pair consistency  ·  "
            "adversarial probes (gradient reversal)  ·  cross-covariance",
            fontsize=8.4, color="white", va="center", zorder=3)
    # frontends
    ax.text(0.15, 1.58, "Interfaces and implementation modules", fontsize=10.5,
            fontweight="bold", color=INK)
    front = [
        (0.15, 0.28, 3.05, 1.0, "Gradio app · app.py", "Analyse · Swap Lab · Room Changer · Results",
         VIOLET, fills[VIOLET]),
        (3.5, 0.28, 3.45, 1.0, "Web UI + JSON API", "ui/ (9 pages) + web_app.py · port 7861",
         PINK, fills[PINK]),
        (7.25, 0.28, 2.75, 1.0, "CLI + Python API", "examples/analyse_clip.py · src/infer.py",
         AMBER, fills[AMBER]),
        (10.3, 0.28, 2.75, 1.0, "Core modules", "src/audio.py · src/model.py · src/train.py",
         GREEN, fills[GREEN]),
    ]
    for x, y, w, h, title, sub, col, fill in front:
        _box(ax, x, y, w, h, title, sub, edge=col, fill=fill, title_size=9.4)
    fig.tight_layout(pad=0.2)
    fig.savefig(ASSETS / "architecture.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    # Inference / interface flow figure
    fig, ax = plt.subplots(figsize=(12.4, 4.6), dpi=200)
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    fig.patch.set_facecolor("#F7F5FA")
    ax.set_facecolor("#F7F5FA")
    ax.text(0.15, 4.38, "Inference and interface flow", fontsize=15,
            fontweight="bold", color=INK)
    _box(ax, 0.15, 2.25, 3.05, 1.45, "Browser UI (ui/)",
         "9 static pages + awaaz-api.js\nAnalyse · Swap Lab · Room · Results",
         PINK, fills[PINK], title_size=10)
    _box(ax, 4.1, 2.25, 3.35, 1.45, "web_app.py",
         "stdlib ThreadingHTTPServer\nGET/POST JSON + base64 audio",
         VIOLET, fills[VIOLET], title_size=10)
    _box(ax, 8.35, 2.25, 2.35, 1.45, "src/infer.py",
         "analyse · swap_clips\nchange_room · results",
         AMBER, fills[AMBER], title_size=10)
    _box(ax, 11.3, 2.25, 1.75, 1.45, "src/audio.py\nsrc/model.py",
         "load_wav · mel · vocode\nencode · decode",
         GREEN, fills[GREEN], title_size=9)
    _arrow(ax, 3.25, 2.97, 4.05, 2.97)
    _arrow(ax, 7.5, 2.97, 8.3, 2.97)
    _arrow(ax, 10.75, 2.97, 11.25, 2.97)
    _box(ax, 0.15, 0.35, 3.05, 1.15, "Gradio app · app.py",
         "Same four flows as tabs\nport 7860", VIOLET, fills[VIOLET], title_size=9.8)
    _box(ax, 4.1, 0.35, 3.35, 1.15, "JSON API endpoints",
         "GET /api/health · /api/results · /api/presets\nPOST /api/analyse · /api/swap · /api/room",
         INK, (1, 1, 1), title_size=9.8)
    _box(ax, 8.35, 0.35, 4.7, 1.15, "Shared invariants",
         "25 MB cap · base64 audio/JSON · 16-bit WAV responses\n"
         "temporary files cleaned · path traversal guard · 127.0.0.1 default",
         GREEN, fills[GREEN], title_size=9.8)
    ax.text(6.6, 1.65,
            "Model checkpoint resolution: AWAZ_CHECKPOINT  ->  configs/app.yaml "
            "(ckpt/latest.pt)  ->  warning + untrained heads",
            ha="center", fontsize=8.8, color=MUTED)
    fig.tight_layout(pad=0.2)
    fig.savefig(ASSETS / "interfaces.png", facecolor=fig.get_facecolor())
    plt.close(fig)


# --------------------------------------------------------------------------- content
def inline_tokens(text: str):
    pattern = re.compile(r"(\*\*.*?\*\*|`[^`]+`)")
    for part in pattern.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            yield ("bold", part[2:-2])
        elif part.startswith("`") and part.endswith("`"):
            yield ("code", part[1:-1])
        else:
            yield ("text", part)


def compose():
    b = []

    def h1(t):
        b.append(("h1", t))

    def h2(t):
        b.append(("h2", t))

    def p(t):
        b.append(("p", t))

    def lead(t):
        b.append(("lead", t))

    def bullets(items):
        b.append(("bullets", items))

    def numbered(items):
        b.append(("numbered", items))

    def table(header, rows, widths=None, caption=None):
        b.append(("table", header, rows, widths, caption))

    def code(lines, caption=None):
        b.append(("code", lines, caption))

    def image(path, width, caption):
        b.append(("image", path, width, caption))

    def callout(kind, title, text):
        b.append(("callout", kind, title, text))

    def pagebreak():
        b.append(("pagebreak",))

    b.append(("title", {
        "title": "Awaaz",
        "subtitle": "Split any voice into words, speaker, style and room",
        "kind": "Project Report  ·  Architecture and Hands-On Implementation",
        "meta": [
            "SIC AI Hackathon 4  ·  Problem 3: Speech Disentanglement",
            "Team: Divyanshi Singh, Jhanvi Rani, Srishti Bharti",
            "Repository: github.com/itsdivyaXhiii11/Awaaz",
            "Document version 1.0  ·  January 2027",
        ],
    }))
    pagebreak()

    b.append(("toc", [
        "1. Executive Summary",
        "2. Introduction and Problem Statement",
        "3. System Architecture",
        "4. Data Pipeline",
        "5. Model Architecture",
        "6. Training and Disentanglement",
        "7. Implementation Details",
        "8. Evaluation Methodology",
        "9. Testing and Verification",
        "10. Current Status and Deployment Readiness",
        "11. Limitations and Future Work",
        "12. Team Contributions",
        "13. Conclusion",
        "References",
        "Appendix A. Quickstart and Command Reference",
        "Appendix B. Configuration and API Reference",
        "Appendix C. Ownership Map and Glossary",
    ]))
    pagebreak()

    # 1
    h1("1. Executive Summary")
    lead("Awaaz is a speech-disentanglement system that separates a 16 kHz speech clip "
         "into four independent codes: content (what is said), speaker (who says it), "
         "style (how it is said) and room (where it was recorded). Changing one code and "
         "rebuilding the audio produces an edited clip without re-recording.")
    p("The project was built for SIC AI Hackathon 4, Problem 3 (Speech Disentanglement). "
      "It combines a frozen WavLM encoder, four lightweight prediction heads, a shared "
      "mel decoder and a pretrained HiFi-GAN vocoder. Disentanglement is encouraged "
      "during training with single-factor pairs, pair consistency, adversarial probes "
      "using gradient reversal and a cross-covariance penalty.")
    p("The implementation covers the complete workflow: data preparation and split "
      "verification, training and checkpoint management, probing and evaluation, "
      "inference, a four-tab Gradio application, a nine-page web UI with a standard-"
      "library JSON backend, and a command-line example. The automated suite contains "
      "48 passing tests and Ruff reports no issues. Real runtime smoke checks confirm "
      "that WavLM, the mel decoder, HiFi-GAN vocoding, the Gradio app, the web API and "
      "the CLI example all execute.")
    p("Data preparation was verified on Google Colab and the `v1` and `final` runs were "
      "trained on a Colab T4 GPU. The `baseline` run and the held-out test-split "
      "evaluation are pending, so this report deliberately does not report evaluation "
      "numbers, probe heatmaps or checkpoint links. No metrics have been estimated or "
      "hand-edited.")
    bullets([
        "**Four codes:** content `(T,)` int64, speaker `(192,)`, style `(64,)`, room `(64,)`.",
        "**Four trainable heads + decoder:** only the heads, decoder and probe MLPs are "
        "trained; WavLM remains frozen.",
        "**Training recipe:** mel L1 + CTC + pair consistency + adversarial probes + "
        "cross-covariance, with baseline/v1/final ablations.",
        "**Interfaces:** `app.py` (Gradio), `web_app.py` + `ui/` (web UI/API), "
        "`examples/analyse_clip.py` (CLI).",
        "**Quality:** 48 tests pass, Ruff clean, ownership enforced by CODEOWNERS.",
    ])

    # 2
    h1("2. Introduction and Problem Statement")
    h2("2.1 Problem context")
    p("A recorded voice contains multiple factors at once. The words spoken, the identity "
      "of the speaker, the speaking style and the acoustics of the room are mixed into a "
      "single waveform. Changing one factor normally requires recording again, and a "
      "conventional autoencoder can reconstruct audio while keeping those factors "
      "entangled. If the room code also carries speaker identity, for example, changing "
      "the room will unintentionally change the voice.")
    p("Speech disentanglement addresses this by learning a representation in which each "
      "factor has its own editable code. The representation should preserve enough "
      "information to reconstruct the clip while keeping the factors independent enough "
      "that editing one code leaves the others unchanged.")

    h2("2.2 Objectives and scope")
    bullets([
        "Encode a 16 kHz mono clip (up to 10 seconds) into four explicit codes: "
        "content, speaker, style and room.",
        "Reconstruct audio from the four codes using a mel decoder and a pretrained "
        "HiFi-GAN vocoder.",
        "Train on single-factor pairs so that changed factors are encoded while shared "
        "factors remain consistent.",
        "Discourage leakage between codes using adversarial probes and cross-covariance.",
        "Provide usable interfaces: a Gradio app, a multi-page web UI with JSON API, "
        "and a reproducible CLI example.",
        "Provide evaluation probes and metrics that measure both reconstruction quality "
        "and cross-factor leakage.",
        "Keep datasets, checkpoints and generated artifacts out of version control and "
        "make ownership explicit through `.github/CODEOWNERS`.",
    ])

    h2("2.3 Success criteria")
    p("The primary evaluation criterion is that each code predicts its own factor best: "
      "the diagonal of the probe leakage matrix should dominate every row. A stretch "
      "target is that off-diagonal leakage remains within 10 percentage points of "
      "chance. Swap evaluation also checks that the target factor moves toward donor B "
      "while non-target factors stay anchored to clip A, with content preservation "
      "measured through WER/CER increase on swaps.")
    table(
        ["Requirement", "How it is checked"],
        [
            ["Code completeness", "All four codes returned with documented shapes by `src.model.encode`."],
            ["Reconstruction", "Mel L1 training loss; STOI/PESQ in `src.eval`."],
            ["Content preservation", "Greedy CTC transcripts; WER/CER on reconstruction and swaps."],
            ["Speaker fidelity", "Held-out speaker EER on speaker codes."],
            ["Style and room", "Style Macro-F1; RT60 MAE/RMSE/Pearson r."],
            ["Disentanglement", "Linear probe leakage matrix; off-diagonal mean; baseline comparison."],
            ["Usability", "Gradio tabs, web UI/API, CLI example and automated interface tests."],
        ],
        widths=[0.26, 0.74],
        caption="Table 1. Project requirements and verification methods.",
    )

    # 3
    h1("3. System Architecture")
    p("Awaaz is organised as a small set of modules with stable contracts. The model "
      "pipeline is deliberately narrow: a frozen encoder, four heads, a shared mel "
      "decoder and a pretrained vocoder. The application layer calls the same inference "
      "functions from both the Gradio app and the web backend.")
    image(ASSETS / "architecture.png", 6.55,
          "Figure 1. Awaaz end-to-end architecture: frozen WavLM, four heads, shared "
          "mel decoder, HiFi-GAN vocoder, training signals and user interfaces.")
    h2("3.1 Design principles")
    bullets([
        "**Frozen encoder, lightweight trainable core.** WavLM base-plus provides rich "
        "frame representations; training only the heads, decoder and probe MLPs keeps "
        "checkpoints small and training feasible on a single T4 GPU.",
        "**Explicit factor interfaces.** The four code dictionary is the contract "
        "between the model, training, evaluation and app layers.",
        "**Single ownership per file.** Every file maps to exactly one owner in "
        "`.github/CODEOWNERS`; tests enforce this mapping.",
        "**Honest status reporting.** The app warns when a checkpoint is missing, Results "
        "shows an awaiting-results state, and the report does not invent numbers.",
        "**No committed datasets or weights.** Raw/processed data stay on Drive/Colab "
        "and weights are distributed separately from git.",
    ])
    h2("3.2 End-to-end data flow")
    numbered([
        "Audio is loaded as mono 16 kHz float32 and converted to an 80-bin log-mel using "
        "HiFi-GAN-compatible settings.",
        "Frozen WavLM produces frame-level representations at 50 frames per second.",
        "Four heads produce content character logits/ids and continuous speaker, style "
        "and room vectors.",
        "The mel decoder combines content embeddings with projected speaker, style and "
        "room vectors and outputs an 80-bin log-mel at 62.5 frames per second.",
        "The pretrained HiFi-GAN vocoder converts the log-mel into a 16 kHz waveform.",
        "The application returns a transcript/estimates/spectrogram for Analyse, or a "
        "rebuilt WAV for Swap and Room Changer.",
    ])
    h2("3.3 Module boundaries and ownership")
    table(
        ["Layer", "Modules", "Responsibility", "Owner"],
        [
            ["Audio and inference", "src/audio.py, src/infer.py",
             "load_wav, mel, vocode, analyse, swap_clips, change_room, results helpers", "C"],
            ["Model and training", "src/model.py, src/losses.py, src/train.py",
             "WavLM wrapper, four heads, decoder, losses, training loop, checkpoints", "B"],
            ["Data and evaluation", "src/data.py, src/probes.py, src/eval.py",
             "prepare/verify data, pairs, linear probes, metrics and comparisons", "A"],
            ["Applications", "app.py, web_app.py, ui/, examples/",
             "Gradio tabs, HTTP/JSON backend, nine static pages, CLI recipes", "C"],
            ["Contracts and configs", "configs/, tests/, docs/",
             "YAML settings, automated tests, documentation and ownership", "A / B / C"],
        ],
        widths=[0.17, 0.23, 0.47, 0.13],
        caption="Table 2. Module responsibilities and owners.",
    )

    # 4
    h1("4. Data Pipeline")
    p("The data pipeline prepares speech and room impulse responses under "
      "`data/processed`, builds disjoint splits and constructs single-factor pairs. Raw "
      "archives and processed files are never committed to git.")
    h2("4.1 Datasets")
    table(
        ["Dataset", "Role", "Scale", "Licence"],
        [
            ["SynSpeech Medium", "Speech clips", "25 synthetic speakers (15 F, 10 M), "
             "452 shared sentences, 4 styles, 16 kHz", "CC BY 4.0"],
            ["RIR-Mega (rir_output_1k)", "Room impulse responses",
             "1,000 synthetic RIR WAV files with RT60 metadata", "CC BY-NC 4.0"],
        ],
        widths=[0.23, 0.18, 0.4, 0.19],
        caption="Table 3. Datasets used for training and evaluation.",
    )
    h2("4.2 Disjoint splits")
    p("Splits are created with seed 0 and hold out 5 speakers, 50 sentences and 200 "
      "rooms (20 percent). `verify_splits()` enforces zero overlap, including grouping "
      "duplicate sentences by `sentence_id`. The verified clip counts are:")
    table(
        ["Split", "Clips", "Purpose"],
        [
            ["train", "29,880", "Fit heads, decoder and adversarial probe MLPs."],
            ["val", "216", "Checkpoint selection and early stopping."],
            ["test", "1,160", "Held-out speakers, sentences and rooms for final evaluation."],
            ["speaker_probe", "4,176", "Known-speaker held-out sentences for speaker probing."],
            ["unused", "14,568", "Remaining prepared clips not used in the defined splits."],
        ],
        widths=[0.2, 0.16, 0.64],
        caption="Table 4. Verified clip counts after data preparation on Colab.",
    )
    h2("4.3 Single-factor pairs")
    p("A training pair contains two clips that share three factors and differ in exactly "
      "one. This gives the model a direct signal: the shared codes should match and the "
      "changed factor should carry the difference.")
    table(
        ["Changed factor", "Held fixed", "Example"],
        [
            ["content", "speaker, style, room", "Same voice and room with a new sentence."],
            ["speaker", "sentence, style, room", "Same words and room with a new speaker."],
            ["style", "speaker, sentence, room", "Same speaker and words with a new style."],
            ["room", "speaker, sentence, style", "Same clip rendered through a different RIR."],
        ],
        widths=[0.18, 0.3, 0.52],
        caption="Table 5. The four single-factor pair kinds returned by get_pairs(split, kind).",
    )
    p("`get_pairs(split, kind)` caps pairs at 1,000 train and 200 validation pairs per "
      "kind in the training configs. Room presets `small_room`, `classroom` and `hall` "
      "are selected strictly from held-out test rooms using target RT60 ranges. The "
      "preparation workflow is:")
    code([
        "python -m src.data --config configs/data.yaml --mode prepare",
        "python -m src.data --config configs/data.yaml --mode verify",
    ], caption="Listing 1. Prepare and verify data on a machine with the raw archives.")
    p("`configs/data.yaml` defines raw and processed directories, held-out counts, dataset "
      "sources, room preset RT60 ranges, pair defaults and probe/evaluation settings. "
      "Prepared data was verified on Colab with the counts in Table 4; raw and processed "
      "data remain on Drive and are not part of the repository.")

    # 5
    h1("5. Model Architecture")
    p("The model is implemented in `src/model.py`. It wraps a frozen `microsoft/wavlm-"
      "base-plus` encoder and attaches four heads and a shared mel decoder. The encoder "
      "runs in evaluation mode and its parameters are not updated.")
    h2("5.1 Encoder")
    p("For a waveform of length N samples at 16 kHz, WavLM produces T frames at 50 Hz, "
      "where `T = floor((N - 400) / 320) + 1`. The first 400 samples are dropped by the "
      "encoder. Frame-level representations feed all four heads, so the heads share one "
      "representation while producing separate outputs.")
    h2("5.2 Four heads and codes")
    table(
        ["Code", "Shape", "Type", "Head and training signal"],
        [
            ["content", "(T,)", "int64", "Linear layer over WavLM frames; 29 classes "
             "(CTC blank + a-z + apostrophe); CTC loss."],
            ["speaker", "(192,)", "float32", "Attentive pooling over time + linear layer."],
            ["style", "(64,)", "float32", "Attentive pooling over time + linear layer."],
            ["room", "(64,)", "float32", "Attentive pooling over time + linear layer."],
        ],
        widths=[0.13, 0.12, 0.12, 0.63],
        caption="Table 6. Output codes and their prediction heads.",
    )
    h2("5.3 Mel decoder and vocoder")
    p("The decoder takes the four-code dictionary. Content embeddings are projected and "
      "combined with projected speaker, style and room vectors, passed through two "
      "5-wide convolutional blocks and linearly resampled from 50 Hz to 62.5 Hz. It "
      "outputs an 80-bin log-mel of shape `(80, ceil(T * 320 / 256))` in the settings "
      "expected by the pretrained `speechbrain/tts-hifigan-libritts-16kHz` vocoder. "
      "Because WavLM drops the first 400 samples, the decoder mel is one or two frames "
      "shorter than `audio.mel(wav)`; the reconstruction loss trims both targets to the "
      "shorter length.")
    h2("5.4 Public interfaces and shape contract")
    code([
        "from src import model",
        "",
        "codes = model.encode(wav)",
        "# content (T,) int64, speaker (192,), style (64,), room (64,)",
        "mel = model.decode(codes)",
        "# (80, ceil(T * 320 / 256)) log-mel",
        "mixed = model.swap_codes(codes_a, codes_b, 'speaker')",
        "text = model.ids_to_text(model.greedy_decode(logits))",
    ], caption="Listing 2. Core model contract used by training, evaluation and the app.")
    h2("5.5 Checkpointing and loading")
    p("Checkpoints store only the trainable model state (heads and decoder), adversarial "
      "probes, optimizer, scheduler, epoch, step, best validation loss, config and run "
      "name. The frozen WavLM encoder is not stored; it is rebuilt from the config. "
      "`model.trainable_state()` and `model.load_weights(path)` handle serialization. "
      "`model.get_model()` resolves the checkpoint in this order:")
    numbered([
        "The `AWAZ_CHECKPOINT` environment variable, if set.",
        "The `checkpoint:` entry in `configs/app.yaml`, which defaults to `ckpt/latest.pt`.",
        "If no file exists, a warning is emitted and randomly initialised heads are used "
        "so the app can still start for smoke testing.",
    ])

    # 6
    h1("6. Training and Disentanglement")
    p("Training is config-driven and implemented in `src/train.py` with losses in "
      "`src/losses.py`. One optimizer step consumes `batch_size` pairs. The two "
      "batch-level disentanglement terms operate on the codes of all clips in the batch.")
    h2("6.1 Objective terms")
    table(
        ["Term", "Weight", "What it does"],
        [
            ["Mel L1", "1.0", "Reconstruct `audio.mel(wav)` from `decode(encode(wav))`, "
             "trimmed to the shorter length."],
            ["CTC loss", "0.5", "Supervise the content head logits against the transcript from pair metadata."],
            ["Pair consistency", "0.5", "Average L1 between codes of shared factors across "
             "each pair (content logits trimmed to shorter sequence)."],
            ["Adversarial probes", "0.05", "12 small MLPs read one code and predict another "
             "factor through gradient reversal; probes learn to predict while heads hide."],
            ["Cross-covariance", "0.05", "Standardise codes across the batch and penalise "
             "the mean squared cross-covariance between every pair of codes."],
        ],
        widths=[0.2, 0.1, 0.7],
        caption="Table 7. Training objective terms and weights in the final configuration.",
    )
    p("Both disentanglement terms are ramped linearly from zero to their configured "
      "weight over `ramp_steps = 2000` optimizer steps. This avoids destabilising early "
      "training while the reconstruction and content objectives are still forming.")
    h2("6.2 Run configurations")
    table(
        ["Run", "Config", "Consist.", "Adv.", "xCov", "Status"],
        [
            ["baseline", "configs/train_baseline.yaml", "0", "0", "0", "Training pending on GPU."],
            ["v1", "configs/train_v1.yaml", "0.5", "0", "0", "Trained on Colab T4."],
            ["final", "configs/train_final.yaml", "0.5", "0.05", "0.05", "Trained on Colab T4."],
        ],
        widths=[0.11, 0.29, 0.11, 0.09, 0.1, 0.30],
        caption="Table 8. Ablation ladder: all runs share mel L1 = 1.0 and CTC = 0.5.",
    )
    p("`configs/train.yaml` holds the defaults and is identical in values to "
      "`configs/train_final.yaml`; a test enforces this consistency with the checkpoint "
      "documentation.")
    h2("6.3 Optimisation and artifacts")
    bullets([
        "Optimizer: AdamW with learning rate `3e-4`, weight decay `0.01`.",
        "Schedule: linear warmup for 500 steps followed by cosine decay, stepped per "
        "optimizer step.",
        "Gradient clipping: `1.0`. Batch size: 8 pairs. Epochs: 30.",
        "Outputs per run: `ckpt/<run>/{last.pt,best.pt,log.jsonl}`.",
        "Resume support: `--resume` loads `last.pt`; `--epochs` and `--max-steps` support "
        "smoke tests such as `--epochs 1 --max-steps 5 --device cpu`.",
        "The training loop stops early with an informative message if prepared data or "
        "`audio.mel` is unavailable.",
    ])

    # 7
    h1("7. Implementation Details")
    h2("7.1 Repository layout")
    table(
        ["Path", "Contents"],
        [
            ["src/audio.py", "load_wav, mel, vocode, mel_to_figure; audio contract owner C."],
            ["src/model.py", "WavLM encoder, four heads, mel decoder, encode/decode/swap_codes, checkpoint loading."],
            ["src/losses.py", "mel L1, CTC, pair consistency, gradient reversal, adversarial probes, cross-covariance."],
            ["src/train.py", "Config-driven training loop, optimizer/scheduler, checkpoint save/resume, preflight."],
            ["src/data.py", "Dataset preparation, split verification, pair construction."],
            ["src/probes.py", "Linear probes, leakage matrix and probe artifact writer."],
            ["src/eval.py", "Metrics, swap evaluation, run comparison, listening-test template."],
            ["src/infer.py", " analyse, swap_clips, change_room and results helpers."],
            ["app.py / web_app.py", "Gradio tabs and standard-library HTTP/JSON server."],
            ["ui/", "Nine static pages, awaaz-api.js live wiring, local images."],
            ["examples/", "analyse_clip.py CLI and README recipes."],
            ["configs/", "data.yaml, train*.yaml and app.yaml."],
            ["tests/", "48 automated tests covering data, model, audio, inference, UI/API and ownership."],
            ["docs/", "Architecture, report, presentation, slide notes and setup documentation."],
        ],
        widths=[0.25, 0.75],
        caption="Table 9. Repository layout.",
    )
    h2("7.2 Inference pipeline")
    image(ASSETS / "interfaces.png", 6.55,
          "Figure 2. Interface and inference flow across the Gradio app, web UI/API and "
          "core modules.")
    p("`src/infer.py` implements the shared inference layer. Its main behaviours are:")
    numbered([
        "`analyse(path)` loads audio, encodes it with the real model, decodes a greedy "
        "CTC transcript, computes acoustic estimates and returns metadata plus a "
        "spectrogram figure. Gender uses an autocorrelation F0 estimate with a 165 Hz "
        "threshold, style uses voiced fraction and F0 coefficient of variation, and "
        "blind RT60 uses envelope decay.",
        "`swap_clips(a, b, factor, alpha)` swaps one code from clip B into clip A. "
        "Continuous speaker/style/room vectors are linearly blended by `alpha`; content "
        "switches at `alpha >= 0.5`. The mixed codes are decoded and vocoded.",
        "`change_room(path, room)` resolves a room preset from "
        "`data/processed/room_presets.json` or searches `data/raw/rirmega` for the RIR, "
        "then applies FFT convolution with direct-path alignment, energy normalisation "
        "and peak 0.95.",
        "Result helpers read `results/<run>_report.json` and comparison summaries without "
        "inventing numbers.",
    ])
    callout("amber", "Implementation note: Analyse estimates",
            "Analyse's gender, style and RT60 values are acoustic heuristics; they are "
            "not calibrated probe classifiers. The transcript and the swapped/room audio "
            "come from the real model and RIR paths. Exporting trained probe classifiers "
            "is listed as an optional future enhancement.")
    h2("7.3 Gradio application")
    p("`app.py` provides four tabs using Gradio. Each tab includes clear status and a "
      "missing-checkpoint warning when applicable:")
    table(
        ["Tab", "Function"],
        [
            ["Analyse", "Upload/record a clip; show transcript, acoustic estimates, "
             "spectrogram and waveform."],
            ["Swap Lab", "Choose clip B and factor; blend with alpha; receive swapped audio and figures."],
            ["Room Changer", "Choose small room, classroom or hall; convolve with the held-out RIR preset."],
            ["Results", "Load `results/<run>_report.json` and comparison summary; show awaiting state when absent."],
        ],
        widths=[0.18, 0.82],
        caption="Table 10. Gradio tabs.",
    )
    h2("7.4 Web UI and JSON API")
    p("`web_app.py` uses only the Python standard library (`ThreadingHTTPServer`). It "
      "serves the static pages in `ui/` and exposes JSON endpoints used progressively by "
      "`ui/awaaz-api.js` on Analyse, Swap Lab, Room Changer and Results. The nine pages "
      "are Home, Analyse, Swap Lab, Room Changer, Results, Listening Room, How It Works, "
      "Help Centre and Appearance & Frequency Settings.")
    table(
        ["Method", "Endpoint", "Purpose"],
        [
            ["GET", "/api/health", "Service status and checkpoint information."],
            ["GET", "/api/results", "Evaluated runs and report summaries from `results/`."],
            ["GET", "/api/presets", "Available room presets."],
            ["POST", "/api/analyse", "Base64 audio input; returns analysis JSON and figures/spectrogram."],
            ["POST", "/api/swap", "Two base64 clips, factor and alpha; returns mixed WAV."],
            ["POST", "/api/room", "Base64 clip and room preset; returns convolved WAV."],
        ],
        widths=[0.12, 0.24, 0.64],
        caption="Table 11. JSON API endpoints.",
    )
    p("The API accepts base64 audio/JSON payloads with a 25 MB request cap, returns "
      "16-bit WAV audio, cleans up temporary files, blocks path traversal and binds "
      "`127.0.0.1:7861` by default. The CLI supports `--host` and `--port` for container "
      "or remote deployment. `ui/` uses local images under `ui/images/` and a "
      "progressively enhanced JavaScript layer; the Results page hides illustrative "
      "placeholder sections once live reports exist.")
    h2("7.5 Command-line example and supporting docs")
    p("`examples/analyse_clip.py` demonstrates loading a clip, writing analysis JSON and "
      "a spectrogram, and swapping a factor with a donor clip. `examples/README.md` "
      "contains Python and curl recipes. `requirements/` separates app, training and "
      "evaluation dependencies. `docs/ARCHITECTURE.md` describes the model contracts and "
      "training details; `docs/presentation.pptx` is the companion architecture and "
      "hands-on deck.")

    # 8
    h1("8. Evaluation Methodology")
    p("Evaluation is implemented in `src/probes.py` and `src/eval.py`. It measures both "
      "whether audio reconstruction and swaps work and whether factors leak into each "
      "other's codes.")
    table(
        ["Area", "Metrics"],
        [
            ["Content", "WER and CER on reconstructed transcripts and swaps."],
            ["Speaker", "Cosine-similarity EER on held-out speaker codes."],
            ["Style and gender", "Accuracy and Macro-F1."],
            ["Room", "RT60 MAE, RMSE, maximum error and Pearson r."],
            ["Audio quality", "STOI and PESQ on reconstructed audio."],
            ["Disentanglement", "Linear probe leakage matrix for every factor on every code; off-diagonal mean."],
            ["Swaps", "Target factor moves toward donor B while non-target factors stay "
             "anchored to A."],
            ["Listening test", "Template of 20 blind clips written to results/."],
        ],
        widths=[0.22, 0.78],
        caption="Table 12. Evaluation metrics.",
    )
    h2("8.1 Probe leakage matrix")
    p("For each factor (content, speaker, style, room), a linear probe is trained on one "
      "code and then used to score every code. In a disentangled representation the probe "
      "trained for content should predict the content code best, the speaker probe should "
      "predict the speaker code best, and likewise for style and room. The diagonal of "
      "the matrix should dominate each row; low off-diagonal values mean less leakage. "
      "Comparison mode subtracts baseline results from the candidate and writes a "
      "summary.")
    h2("8.2 Evaluation commands and artifacts")
    code([
        "# Evaluate one run on the held-out test split",
        "AWAZ_CHECKPOINT=ckpt/final/best.pt \\",
        "  python -m src.eval --config configs/data.yaml \\",
        "  --mode eval --prefix final --split test",
        "",
        "# Compare baseline and final",
        "python -m src.eval --config configs/data.yaml --mode compare \\",
        "  --baseline results/baseline_report.json \\",
        "  --candidate results/final_report.json",
    ], caption="Listing 3. Evaluation workflow once checkpoints are available.")
    bullets([
        "`results/<run>_report.json` — per-run metrics and metadata.",
        "`results/<run>_probe_heatmap.png` — probe leakage heatmap.",
        "`results/comparison_summary.md` and `.json` — candidate versus baseline.",
        "`results/listening_test_template.csv` — blind listening-test template.",
    ])
    callout("red", "Reporting policy",
            "No evaluation numbers are shown in this report until `src.eval` runs on the "
            "held-out test split with real checkpoints. The Results UI shows an awaiting-"
            "results state when reports are absent.")

    # 9
    h1("9. Testing and Verification")
    h2("9.1 Automated tests")
    p("The test suite contains 48 passing tests. `ruff check .` reports no issues and "
      "`node --check ui/awaaz-api.js` confirms the JavaScript syntax is valid.")
    table(
        ["Test area", "Coverage highlights"],
        [
            ["Data", "Split invariants, pair construction, metadata schema, leakage-free checks."],
            ["Model and losses", "Encode/decode shapes, swap logic, CTC, consistency, "
             "gradient reversal, one full optimizer step on synthetic pairs with real "
             "`audio.mel`, checkpoint save/load."],
            ["Audio", "load_wav for file/tuple/resample/stereo/silence, mel shape, vocoder contract."],
            ["Inference and API", "analyse, swap, change_room, results helpers, web API "
             "payloads, HTTP round-trips, base64 audio."],
            ["UI", "Nine UI pages exist, local image references resolve, wired pages load "
             "`awaaz-api.js`, endpoints referenced and live-state behaviour present."],
            ["Ownership", "Every file maps to exactly one CODEOWNERS rule; generated caches ignored."],
        ],
        widths=[0.22, 0.78],
        caption="Table 13. Automated test coverage.",
    )
    h2("9.2 Runtime verification performed")
    table(
        ["Check", "Result"],
        [
            ["Gradio app launch", "`app.py` served HTTP 200 at `127.0.0.1:7860`."],
            ["HiFi-GAN vocode", "`audio.vocode` returned a finite 16 kHz float32 waveform."],
            ["WavLM inference", "Real `infer.analyse` and `swap_clips` ran end-to-end with "
             "the real encoder and vocoder; untrained heads and missing-checkpoint warning "
             "confirmed as expected."],
            ["CLI example", "`examples/analyse_clip.py` produced analysis JSON, spectrogram "
             "PNG and swapped WAV on a synthetic clip."],
            ["Web API", "Health, results, presets and base64 audio payloads exercised by tests."],
        ],
        widths=[0.24, 0.76],
        caption="Table 14. Runtime smoke checks performed on real code paths.",
    )
    h2("9.3 Reproducing checks")
    code([
        "pytest -q",
        "ruff check .",
        "node --check ui/awaaz-api.js",
    ], caption="Listing 4. Test and lint commands.")

    # 10
    h1("10. Current Status and Deployment Readiness")
    h2("10.1 Status summary")
    table(
        ["Component", "Status"],
        [
            ["Codebase (A/B/C)", "Complete: audio, model, losses, training, data, probes, "
             "evaluation, inference, Gradio, web backend/UI and CLI."],
            ["Data preparation", "Verified on Colab; raw and processed data stay on Drive and are not committed."],
            ["Training runs", "`v1` and `final` trained on Colab T4; `baseline` pending."],
            ["Evaluation", "Pending on the held-out test split after the baseline run; real "
             "reports, heatmaps and comparison summary not generated yet."],
            ["Checkpoints", "Stored on Drive/Colab, not in git; `ckpt/latest.pt` absent, so "
             "the app warns and uses untrained heads."],
            ["Room preset data", "`data/processed/room_presets.json` and RIR WAVs are not "
             "committed; Room Changer needs them supplied on a fresh machine."],
            ["Automated tests", "48 passed; Ruff clean."],
            ["Presentation and report", "`docs/presentation.pptx` (14 slides, speaker notes) "
             "and this report are in the repository."],
        ],
        widths=[0.24, 0.76],
        caption="Table 15. Current project status.",
    )
    callout("green", "What is already deployable",
            "The application code can run as a demo service now. `web_app.py --host "
            "0.0.0.0 --port $PORT` serves the web UI and API, and `app.py` serves the "
            "Gradio app (set `GRADIO_SERVER_NAME=0.0.0.0` and `GRADIO_SERVER_PORT` on "
            "cloud hosts). Meaningful outputs still require a trained checkpoint and "
            "room preset data.")
    h2("10.2 Deployment requirements and gaps")
    bullets([
        "**Trained checkpoint:** copy `final/best.pt` to `ckpt/latest.pt` or mount it and "
        "set `AWAZ_CHECKPOINT` to the local path. The code currently has no Hugging Face "
        "Hub downloader.",
        "**Room presets:** bundle `data/processed/room_presets.json` and the three RIR "
        "WAVs under the expected paths, or add a startup download step.",
        "**Evaluation artifacts:** add `results/<run>_report.json` and comparison files "
        "to populate the Results tab.",
        "**First-run downloads:** WavLM (~380 MB) and HiFi-GAN (~50 MB) are downloaded "
        "from Hugging Face on first use; pre-cache them in a container/space image.",
        "**Packaging:** there is no Dockerfile, Procfile or HF Spaces configuration yet; "
        "`requirements/app.txt` is largely unpinned. Add a Dockerfile/Space config and pin "
        "versions for reproducible deploys.",
        "**Operational hardening:** no authentication, HTTPS or rate limiting; the stdlib "
        "server and Gradio app are demo-grade. The UI loads Tailwind CDN and Google Fonts, "
        "so offline styling degrades.",
        "**Compute:** CPU inference works for short clips but is slow; a GPU is not "
        "required for inference. A free CPU Space with sufficient RAM can host a demo.",
    ])
    h2("10.3 Recommended deployment path")
    numbered([
        "Run `src.eval` for all three checkpoints and commit only the resulting small "
        "JSON/Markdown/PNG report artifacts under `results/` (never checkpoints/data).",
        "Publish `final/best.pt` to Hugging Face or another artifact host and add a "
        "download step or documented manual copy to `ckpt/latest.pt`.",
        "Bundle the three preset RIR WAVs and `room_presets.json` into the deployment "
        "image or a small download script.",
        "Package with a Dockerfile or Hugging Face Space: install `requirements/app.txt`, "
        "pre-cache WavLM/HiFi-GAN, set `AWAZ_CHECKPOINT`, bind `0.0.0.0` and expose the "
        "chosen port (`web_app.py` 7861 or Gradio 7860).",
        "Add authentication/rate limiting only if the demo is exposed beyond a controlled "
        "demo environment.",
    ])

    # 11
    h1("11. Limitations and Future Work")
    table(
        ["Limitation", "Impact", "Future work"],
        [
            ["Frame-aligned content", "Speaking rate and pauses can still carry style cues.",
             "Richer temporal pooling, style-invariant augmentation and probe checks."],
            ["Synthetic speech and rooms", "25 synthetic speakers and simulated RIRs may not "
             "generalise to real recordings.", "Validate on real speech and additional RIR "
             "datasets within licence terms."],
            ["Frozen WavLM encoder", "Limits adaptation and may cap disentanglement quality.",
             "Evaluate partial or full fine-tuning with available compute."],
            ["Acoustic estimates in Analyse", "Gender/style/RT60 use heuristics rather than "
             "calibrated probe models.", "Export trained probe classifiers from eval and "
             "load them in `src/infer.py`."],
            ["Room code is coarse", "A 64-d room code evaluated via RT60 is a summary of "
             "room acoustics.", "Explore richer acoustic descriptors and RIR conditioning."],
            ["Deployment overhead", "Large torch/WavLM/HiFi-GAN stack, first-run downloads "
             "and missing bundled presets.", "Pre-cache weights, bundle RIR presets and add "
             "Dockerfile/Space packaging."],
            ["Licensing", "RIR-Mega is CC BY-NC 4.0 and datasets/weights are not in git.",
             "Document asset sources and keep distribution non-commercial."],
        ],
        widths=[0.2, 0.38, 0.42],
        caption="Table 16. Limitations and mitigations.",
    )

    # 12
    h1("12. Team Contributions")
    table(
        ["Member", "Responsibilities", "Key deliverables"],
        [
            ["Divyanshi Singh", "Model, training, checkpointing",
             "WavLM wrapper, four heads and mel decoder, disentanglement losses, training "
             "loop, run configs, checkpoint loading and tests."],
            ["Jhanvi Rani", "Data, probes, evaluation",
             "Data preparation and split verification, single-factor pairs, linear probes, "
             "metrics, comparison tooling and evaluation tests."],
            ["Srishti Bharti", "Audio, inference, app, web UI, docs",
             "`src/audio.py`, `src/infer.py`, Gradio app, web backend and nine-page UI, "
             "examples, setup docs, presentation and report."],
        ],
        widths=[0.19, 0.24, 0.57],
        caption="Table 17. Team roles and deliverables.",
    )
    p("File ownership is recorded in `.github/CODEOWNERS` and `OWNERS.md`. The ownership "
      "test ensures every file has exactly one owner, and contributions follow "
      "`CONTRIBUTING.md` with one pull request per task.")

    # 13
    h1("13. Conclusion")
    p("Awaaz delivers a complete, tested speech-disentanglement stack: a frozen WavLM "
      "encoder with four explicit codes, a shared mel decoder and HiFi-GAN vocoder, a "
      "disentanglement training objective, data preparation and probing/evaluation "
      "tooling, and usable Gradio, web and CLI interfaces. The implementation is complete "
      "for the non-training-dependent scope, and real runtime checks confirm the model, "
      "vocoder, API and UI wiring work.")
    p("The remaining work is well-defined: finish the `baseline` GPU run, evaluate all "
      "checkpoints on the held-out test split, publish checkpoint artifacts and populate "
      "the Results tables and UI from real reports. After that, bundling the checkpoint "
      "and RIR presets into a container or Hugging Face Space yields a fully functional "
      "deployed demo.")

    # References
    h1("References")
    numbered([
        "SynSpeech Medium dataset, Zenodo record 14050653. "
        "https://zenodo.org/records/14050653 (CC BY 4.0).",
        "RIR-Mega dataset (`rir_output_1k`), Hugging Face: "
        "https://huggingface.co/datasets/mandipgoswami/rirmega (CC BY-NC 4.0).",
        "Microsoft WavLM (`microsoft/wavlm-base-plus`), Hugging Face Transformers.",
        "HiFi-GAN vocoder (`speechbrain/tts-hifigan-libritts-16kHz`), SpeechBrain.",
        "Awaaz repository: https://github.com/itsdivyaXhiii11/Awaaz.",
        "Awaaz architecture notes: `docs/ARCHITECTURE.md`; setup notes: "
        "`docs/readme_parts/C_setup.md`.",
    ])

    # Appendix A
    h1("Appendix A. Quickstart and Command Reference")
    code([
        "# 1. Environment",
        "python -m venv .venv && source .venv/bin/activate",
        "pip install -r requirements/app.txt",
        "",
        "# 2. Web UI + JSON backend (port 7861)",
        "python web_app.py --host 127.0.0.1 --port 7861",
        "",
        "# 3. Gradio app (port 7860)",
        "python app.py",
        "",
        "# 4. One-clip CLI example",
        "python examples/analyse_clip.py clip.wav \\",
        "  --spectrogram spec.png --swap-with donor.wav \\",
        "  --factor speaker --alpha 0.5 --out out.wav",
        "",
        "# 5. Tests, lint and JS syntax",
        "pytest -q && ruff check . && node --check ui/awaaz-api.js",
    ], caption="Listing 5. Five-command quickstart.")
    code([
        "# Training runs (GPU recommended; baseline pending)",
        "python -m src.train --config configs/train_baseline.yaml --run-name baseline",
        "python -m src.train --config configs/train_v1.yaml --run-name v1",
        "python -m src.train --config configs/train_final.yaml --run-name final",
        "python -m src.train --config configs/train_final.yaml --run-name final --resume",
        "",
        "# Evaluation on test split",
        "for run in baseline v1 final; do",
        "  AWAZ_CHECKPOINT=ckpt/$run/best.pt \\",
        "    python -m src.eval --config configs/data.yaml \\",
        "    --mode eval --prefix $run --split test",
        "done",
    ], caption="Listing 6. Training and evaluation command reference.")

    # Appendix B
    h1("Appendix B. Configuration and API Reference")
    table(
        ["Setting", "Value"],
        [
            ["Encoder", "`microsoft/wavlm-base-plus`, frozen, 50 frames/s"],
            ["Sample rate", "16,000 Hz mono, maximum clip length 10 s"],
            ["Audio features", "n_fft 1024, hop_length 256, win_length 1024, 80 mels, 0–8000 Hz"],
            ["Vocoder", "`speechbrain/tts-hifigan-libritts-16kHz`"],
            ["Checkpoint resolution", "`AWAZ_CHECKPOINT` → `configs/app.yaml` checkpoint → warning"],
            ["Room presets", "small room, classroom, hall (held-out RIRs)"],
            ["Web backend default", "127.0.0.1:7861; `--host` / `--port` options; 25 MB cap"],
            ["Training defaults", "batch 8 pairs, 30 epochs, lr 3e-4, wd 0.01, warmup 500, "
             "grad clip 1.0, ramp 2000"],
            ["Dependencies", "requirements/app.txt, requirements/train.txt, requirements/eval.txt"],
        ],
        widths=[0.28, 0.72],
        caption="Table 18. Key configuration defaults.",
    )

    # Appendix C
    h1("Appendix C. Ownership Map and Glossary")
    table(
        ["Term", "Meaning"],
        [
            ["Content code", "Frame-aligned character sequence produced by the CTC head."],
            ["Speaker code", "192-dimensional vector representing voice identity."],
            ["Style code", "64-dimensional vector representing prompted speaking style."],
            ["Room code", "64-dimensional vector representing room acoustics."],
            ["Single-factor pair", "Two clips that share three factors and differ in exactly one."],
            ["Probe leakage matrix", "Scores from training a probe per factor and testing every code."],
            ["Gradient reversal", "Identity in the forward pass and negated gradient in the backward pass."],
            ["RIR", "Room impulse response used to convolve dry audio with room acoustics."],
            ["RT60", "Reverberation time; time for sound level to decay by 60 dB."],
            ["STOI / PESQ", "Objective speech intelligibility and quality metrics."],
            ["EER", "Equal error rate for speaker verification."],
        ],
        widths=[0.24, 0.76],
        caption="Table 19. Glossary.",
    )
    table(
        ["Path", "Owner", "Rule"],
        [
            ["app.py, web_app.py, ui/, examples/, src/audio.py, src/infer.py, tests/test_audio.py, tests/test_infer.py, tests/test_ownership.py, README.md, docs/report/, docs/presentation.pptx",
             "Srishti Bharti (C)", "App, audio, inference, setup docs, repo meta, report and presentation."],
            ["src/model.py, src/losses.py, src/train.py, configs/train*.yaml, requirements/train.txt, ckpt/, tests/test_model.py, docs/ARCHITECTURE.md",
             "Divyanshi Singh (B)", "Model, losses, training, checkpoints and architecture notes."],
            ["src/data.py, src/probes.py, src/eval.py, configs/data.yaml, requirements/eval.txt, data/, results/, tests/test_data.py, docs/readme_parts/A_data_results.md",
             "Jhanvi Rani (A)", "Data, probes, evaluation, data and results directories."],
        ],
        widths=[0.5, 0.2, 0.3],
        caption="Table 20. Ownership summary; exact rules live in .github/CODEOWNERS.",
    )
    return b


# --------------------------------------------------------------------------- DOCX writer
def _set_cell_shading(cell, hex_color: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tc_pr.append(shd)


def _set_cell_margins(cell, top=60, bottom=60, left=90, right=90) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = OxmlElement("w:tcMar")
    for tag, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{tag}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tc_mar.append(node)
    tc_pr.append(tc_mar)


def _add_runs(paragraph, text: str, size=10.5, color=None, base_bold=False, mono_color=None):
    for kind, val in inline_tokens(text):
        run = paragraph.add_run(val)
        run.font.name = "Consolas" if kind == "code" else "Arial"
        run.font.size = Pt(size - 0.5 if kind == "code" else size)
        run.bold = base_bold or kind == "bold"
        if color is not None:
            run.font.color.rgb = color
        if kind == "code":
            run.font.color.rgb = RGBColor(0x4C, 0x1D, 0x95) if mono_color is None else mono_color


def _add_field(paragraph, instr: str) -> None:
    run = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr_el = OxmlElement("w:instrText")
    instr_el.set(qn("xml:space"), "preserve")
    instr_el.text = instr
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "1"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr_el)
    run._r.append(fld_sep)
    run._r.append(text)
    run._r.append(fld_end)


def write_docx(blocks) -> None:
    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(2.0)
    section.right_margin = Cm(2.0)
    section.top_margin = Cm(1.9)
    section.bottom_margin = Cm(1.9)

    normal = doc.styles["Normal"]
    normal.font.name = "Arial"
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.15

    for name, size, color in (
        ("Heading 1", 17, RGBColor(0x15, 0x13, 0x21)),
        ("Heading 2", 12.5, RGBColor(0x4C, 0x1D, 0x95)),
    ):
        style = doc.styles[name]
        style.font.name = "Arial"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = color
        style.paragraph_format.space_before = Pt(14 if name == "Heading 1" else 10)
        style.paragraph_format.space_after = Pt(5)
        style.paragraph_format.keep_with_next = True

    footer = section.footer
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = fp.add_run("Awaaz  ·  Project Report  ·  SIC AI Hackathon 4  ·  Problem 3    |    Page ")
    run.font.name = "Arial"
    run.font.size = Pt(8)
    run.font.color.rgb = RGBColor(0x4B, 0x55, 0x63)
    _add_field(fp, "PAGE")

    toc_entries = []

    def add_para(text, size=10.5, color=None, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
        para = doc.add_paragraph()
        para.alignment = align
        _add_runs(para, text, size=size, color=color)
        return para

    for block in blocks:
        kind = block[0]
        if kind == "title":
            data = block[1]
            for _ in range(3):
                doc.add_paragraph()
            kicker = doc.add_paragraph()
            kicker.alignment = WD_ALIGN_PARAGRAPH.LEFT
            r = kicker.add_run("SIC AI HACKATHON 4  ·  PROBLEM 3: SPEECH DISENTANGLEMENT")
            r.font.name = "Arial"
            r.font.size = Pt(10)
            r.font.bold = True
            r.font.color.rgb = RGBColor(0x6D, 0x28, 0xD9)
            title = doc.add_paragraph()
            r = title.add_run(data["title"])
            r.font.name = "Arial"
            r.font.size = Pt(48)
            r.font.bold = True
            r.font.color.rgb = RGBColor(0x15, 0x13, 0x21)
            subtitle = doc.add_paragraph()
            r = subtitle.add_run(data["subtitle"])
            r.font.name = "Arial"
            r.font.size = Pt(20)
            r.font.color.rgb = RGBColor(0x4C, 0x1D, 0x95)
            subtitle.paragraph_format.space_after = Pt(12)
            kind_para = doc.add_paragraph()
            r = kind_para.add_run(data["kind"])
            r.font.name = "Arial"
            r.font.size = Pt(13)
            r.font.bold = True
            r.font.color.rgb = RGBColor(0x04, 0x78, 0x57)
            for _ in range(5):
                doc.add_paragraph()
            for line in data["meta"]:
                m = doc.add_paragraph()
                r = m.add_run(line)
                r.font.name = "Arial"
                r.font.size = Pt(10.5)
                r.font.color.rgb = RGBColor(0x4B, 0x55, 0x63)
                m.paragraph_format.space_after = Pt(4)
        elif kind == "pagebreak":
            doc.add_page_break()
        elif kind == "toc":
            p = doc.add_paragraph()
            r = p.add_run("Contents")
            r.font.name = "Arial"
            r.font.size = Pt(18)
            r.font.bold = True
            r.font.color.rgb = RGBColor(0x15, 0x13, 0x21)
            p.paragraph_format.space_after = Pt(12)
            for item in block[1]:
                cp = doc.add_paragraph()
                cp.paragraph_format.space_after = Pt(6)
                cp.paragraph_format.left_indent = Cm(0.4)
                r = cp.add_run(item)
                r.font.name = "Arial"
                r.font.size = Pt(11)
                r.font.color.rgb = RGBColor(0x15, 0x13, 0x21)
                toc_entries.append(item)
        elif kind == "h1":
            doc.add_heading(block[1], level=1)
        elif kind == "h2":
            doc.add_heading(block[1], level=2)
        elif kind == "lead":
            para = add_para(block[1], size=12)
            para.paragraph_format.space_after = Pt(8)
            for run in para.runs:
                run.font.color.rgb = RGBColor(0x15, 0x13, 0x21)
        elif kind == "p":
            add_para(block[1])
        elif kind in ("bullets", "numbered"):
            for i, item in enumerate(block[1], 1):
                para = doc.add_paragraph()
                para.paragraph_format.left_indent = Cm(0.55)
                para.paragraph_format.first_line_indent = Cm(-0.35)
                para.paragraph_format.space_after = Pt(4)
                marker = "•  " if kind == "bullets" else f"{i}.  "
                mr = para.add_run(marker)
                mr.font.name = "Arial"
                mr.font.size = Pt(10.5)
                mr.font.bold = kind == "numbered"
                mr.font.color.rgb = RGBColor(0x6D, 0x28, 0xD9)
                _add_runs(para, item, size=10.5)
        elif kind == "table":
            _, header, rows, widths, caption = block
            tbl = doc.add_table(rows=1, cols=len(header))
            tbl.style = "Table Grid"
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            tbl.autofit = True
            hdr = tbl.rows[0].cells
            for i, val in enumerate(header):
                hdr[i].text = ""
                _set_cell_shading(hdr[i], "151321")
                _set_cell_margins(hdr[i])
                para = hdr[i].paragraphs[0]
                para.paragraph_format.space_after = Pt(0)
                run = para.add_run(str(val))
                run.font.name = "Arial"
                run.font.size = Pt(9)
                run.bold = True
                run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            for ri, row in enumerate(rows):
                cells = tbl.add_row().cells
                for i, val in enumerate(row):
                    cells[i].text = ""
                    _set_cell_margins(cells[i])
                    if ri % 2 == 1:
                        _set_cell_shading(cells[i], "F1EEF8")
                    para = cells[i].paragraphs[0]
                    para.paragraph_format.space_after = Pt(0)
                    _add_runs(para, str(val), size=9.2, base_bold=(i == 0 and len(header) > 2))
            if caption:
                cap = doc.add_paragraph()
                cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                cap.paragraph_format.space_before = Pt(3)
                cap.paragraph_format.space_after = Pt(10)
                r = cap.add_run(caption)
                r.font.name = "Arial"
                r.font.size = Pt(8.5)
                r.italic = True
                r.font.color.rgb = RGBColor(0x4B, 0x55, 0x63)
        elif kind == "code":
            _, lines, caption = block
            tbl = doc.add_table(rows=1, cols=1)
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            cell = tbl.rows[0].cells[0]
            _set_cell_shading(cell, CODE_BG_HEX)
            _set_cell_margins(cell, top=110, bottom=110, left=130, right=130)
            cell.text = ""
            para = cell.paragraphs[0]
            para.paragraph_format.space_after = Pt(0)
            for idx, line in enumerate(lines):
                if idx:
                    para.add_run().add_break()
                run = para.add_run(line if line else " ")
                run.font.name = "Consolas"
                run.font.size = Pt(8.6)
                run.font.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)
            if caption:
                cap = doc.add_paragraph()
                cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                cap.paragraph_format.space_before = Pt(3)
                cap.paragraph_format.space_after = Pt(10)
                r = cap.add_run(caption)
                r.font.name = "Arial"
                r.font.size = Pt(8.5)
                r.italic = True
                r.font.color.rgb = RGBColor(0x4B, 0x55, 0x63)
        elif kind == "image":
            _, path, width, caption = block
            doc.add_picture(str(path), width=Inches(width))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            if caption:
                cap = doc.add_paragraph()
                cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                cap.paragraph_format.space_before = Pt(2)
                cap.paragraph_format.space_after = Pt(10)
                r = cap.add_run(caption)
                r.font.name = "Arial"
                r.font.size = Pt(8.5)
                r.italic = True
                r.font.color.rgb = RGBColor(0x4B, 0x55, 0x63)
        elif kind == "callout":
            _, tone, title, text = block
            palette = {
                "amber": ("FEF3C7", "B45309"),
                "red": ("FEE2E2", "B91C1C"),
                "green": ("D1FAE5", "047857"),
                "violet": ("EDE9FE", "6D28D9"),
            }
            fill_hex, accent_hex = palette.get(tone, palette["violet"])
            tbl = doc.add_table(rows=1, cols=1)
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            cell = tbl.rows[0].cells[0]
            _set_cell_shading(cell, fill_hex)
            _set_cell_margins(cell, top=100, bottom=100, left=130, right=130)
            cell.text = ""
            p1 = cell.paragraphs[0]
            p1.paragraph_format.space_after = Pt(3)
            r = p1.add_run(title)
            r.font.name = "Arial"
            r.font.size = Pt(9.8)
            r.bold = True
            r.font.color.rgb = RGBColor.from_string(accent_hex)
            p2 = cell.add_paragraph()
            p2.paragraph_format.space_after = Pt(0)
            _add_runs(p2, text, size=9.5)
            doc.add_paragraph().paragraph_format.space_after = Pt(2)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_DOCX)


# --------------------------------------------------------------------------- PDF writer
def write_pdf(blocks) -> None:
    available_width = A4[0] - 3.6 * cm

    styles = getSampleStyleSheet()
    body = ParagraphStyle(
        "Body", parent=styles["BodyText"], fontName="Helvetica", fontSize=9.6,
        leading=13.6, textColor=rl_colors.HexColor("#151321"), alignment=TA_JUSTIFY,
        spaceAfter=6,
    )
    lead_style = ParagraphStyle(
        "Lead", parent=body, fontSize=10.8, leading=15.5, textColor=rl_colors.HexColor("#151321"),
        spaceAfter=8,
    )
    h1_style = ParagraphStyle(
        "H1", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=16,
        leading=20, textColor=rl_colors.HexColor("#151321"), spaceBefore=12, spaceAfter=6,
        keepWithNext=True,
    )
    h2_style = ParagraphStyle(
        "H2", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=11.5,
        leading=15, textColor=rl_colors.HexColor("#4C1D95"), spaceBefore=9, spaceAfter=4,
        keepWithNext=True,
    )
    bullet_style = ParagraphStyle(
        "Bullet", parent=body, leftIndent=14, bulletIndent=4, spaceAfter=3.5,
        alignment=TA_LEFT,
    )
    caption_style = ParagraphStyle(
        "Caption", parent=body, fontName="Helvetica-Oblique", fontSize=8,
        leading=10.5, textColor=rl_colors.HexColor("#4B5563"), alignment=TA_CENTER,
        spaceBefore=3, spaceAfter=9,
    )
    code_style = ParagraphStyle(
        "Code", parent=styles["Code"], fontName="Courier", fontSize=7.8, leading=10.2,
        textColor=rl_colors.HexColor("#E2E8F0"), backColor=rl_colors.HexColor("#11172A"),
        borderPadding=(6, 7, 6, 7), spaceBefore=4, spaceAfter=4, alignment=TA_LEFT,
    )
    small_style = ParagraphStyle("Small", parent=body, fontSize=8, leading=10.5)
    title_style = ParagraphStyle(
        "TitlePage", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=38,
        leading=44, textColor=rl_colors.HexColor("#151321"), alignment=TA_LEFT,
    )
    subtitle_style = ParagraphStyle(
        "SubtitlePage", parent=body, fontName="Helvetica", fontSize=18, leading=24,
        textColor=rl_colors.HexColor("#4C1D95"), alignment=TA_LEFT,
    )
    toc_style = ParagraphStyle("TOC", parent=body, fontSize=10.5, leading=17,
                               alignment=TA_LEFT, spaceAfter=2)

    story = []

    def md(text: str) -> str:
        out = []
        for kind, val in inline_tokens(text):
            if kind == "bold":
                out.append(f"<b>{val}</b>")
            elif kind == "code":
                safe = val.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                out.append(f"<font face='Courier' color='#4C1D95'>{safe}</font>")
            else:
                out.append(val.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
        return "".join(out)

    for block in blocks:
        kind = block[0]
        if kind == "title":
            data = block[1]
            story.append(Spacer(1, 2.4 * cm))
            story.append(Paragraph(
                "SIC AI HACKATHON 4  ·  PROBLEM 3: SPEECH DISENTANGLEMENT",
                ParagraphStyle("Kicker", parent=body, fontName="Helvetica-Bold", fontSize=9.5,
                               textColor=rl_colors.HexColor("#6D28D9"), alignment=TA_LEFT)))
            story.append(Spacer(1, 0.25 * cm))
            story.append(Paragraph(data["title"], title_style))
            story.append(Spacer(1, 0.1 * cm))
            story.append(Paragraph(data["subtitle"], subtitle_style))
            story.append(Spacer(1, 0.3 * cm))
            story.append(Paragraph(
                data["kind"], ParagraphStyle(
                    "Kind", parent=body, fontName="Helvetica-Bold", fontSize=12,
                    textColor=rl_colors.HexColor("#047857"), alignment=TA_LEFT)))
            story.append(Spacer(1, 3.5 * cm))
            for line in data["meta"]:
                story.append(Paragraph(
                    line, ParagraphStyle("Meta", parent=body, fontSize=10,
                                         textColor=rl_colors.HexColor("#4B5563"),
                                         alignment=TA_LEFT, spaceAfter=4)))
        elif kind == "pagebreak":
            story.append(PageBreak())
        elif kind == "toc":
            story.append(Paragraph("Contents", h1_style))
            for item in block[1]:
                story.append(Paragraph(item, toc_style))
        elif kind == "h1":
            story.append(CondPageBreak(2.0 * inch))
            story.append(Paragraph(md(block[1]), h1_style))
        elif kind == "h2":
            story.append(CondPageBreak(2.3 * inch))
            story.append(Paragraph(md(block[1]), h2_style))
        elif kind == "lead":
            story.append(Paragraph(md(block[1]), lead_style))
        elif kind == "p":
            story.append(Paragraph(md(block[1]), body))
        elif kind == "bullets":
            for item in block[1]:
                story.append(Paragraph(md(item), bullet_style, bulletText="•"))
        elif kind == "numbered":
            for i, item in enumerate(block[1], 1):
                story.append(Paragraph(md(item), bullet_style, bulletText=f"{i}."))
        elif kind == "table":
            _, header, rows, widths, caption = block
            if not widths or len(widths) != len(header):
                widths = [1 / len(header)] * len(header)
            col_widths = [available_width * w for w in widths]
            data = [
                [Paragraph(f"<b>{str(c).replace('&', '&amp;')}</b>",
                           ParagraphStyle("TH", parent=small_style, fontName="Helvetica-Bold",
                                          fontSize=8.4, leading=10.5, textColor=rl_colors.white))
                 for c in header]
            ]
            for row in rows:
                data.append([
                    Paragraph(md(str(c)), ParagraphStyle(
                        "TD", parent=small_style, fontSize=8.3, leading=10.6,
                        alignment=TA_LEFT)) for c in row
                ])
            tbl = Table(data, colWidths=col_widths, repeatRows=1)
            style_cmds = [
                ("BACKGROUND", (0, 0), (-1, 0), rl_colors.HexColor("#151321")),
                ("TEXTCOLOR", (0, 0), (-1, 0), rl_colors.white),
                ("GRID", (0, 0), (-1, -1), 0.35, rl_colors.HexColor("#D8D2E5")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
            for r in range(1, len(data)):
                if r % 2 == 0:
                    style_cmds.append(("BACKGROUND", (0, r), (-1, r),
                                       rl_colors.HexColor("#F1EEF8")))
            tbl.setStyle(TableStyle(style_cmds))
            story.append(tbl)
            if caption:
                story.append(Paragraph(md(caption), caption_style))
        elif kind == "code":
            _, lines, caption = block
            text = "\n".join(line if line else " " for line in lines)
            safe = text
            inner_style = ParagraphStyle(
                "CodeInner", parent=code_style, backColor=None,
                textColor=rl_colors.HexColor("#E2E8F0"),
            )
            tbl = Table([[Preformatted(safe, inner_style)]], colWidths=[available_width])
            tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), rl_colors.HexColor("#11172A")),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]))
            story.append(Spacer(1, 3))
            story.append(tbl)
            story.append(Spacer(1, 3))
            if caption:
                story.append(Paragraph(md(caption), caption_style))
        elif kind == "image":
            _, path, width, caption = block
            with PILImage.open(path) as im:
                iw, ih = im.size
            w = min(width * inch, available_width)
            h = w * ih / iw
            story.append(Spacer(1, 3))
            story.append(RLImage(str(path), width=w, height=h))
            story.append(Paragraph(md(caption), caption_style))
        elif kind == "callout":
            _, tone, title, text = block
            palette = {
                "amber": ("#FEF3C7", "#B45309"),
                "red": ("#FEE2E2", "#B91C1C"),
                "green": ("#D1FAE5", "#047857"),
                "violet": ("#EDE9FE", "#6D28D9"),
            }
            fill_hex, accent_hex = palette.get(tone, palette["violet"])
            content = Paragraph(
                f"<b><font color='{accent_hex}'>{title}</font></b><br/>{md(text)}",
                ParagraphStyle("Callout", parent=body, fontSize=9.2, leading=12.6,
                               alignment=TA_LEFT, spaceAfter=0))
            tbl = Table([[content]], colWidths=[available_width])
            tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), rl_colors.HexColor(fill_hex)),
                ("BOX", (0, 0), (-1, -1), 0.6, rl_colors.HexColor(accent_hex)),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]))
            story.append(Spacer(1, 3))
            story.append(tbl)
            story.append(Spacer(1, 8))

    def on_first(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(rl_colors.HexColor("#6D28D9"))
        canvas.setLineWidth(2.5)
        canvas.line(1.8 * cm, A4[1] - 1.4 * cm, A4[0] - 1.8 * cm, A4[1] - 1.4 * cm)
        canvas.restoreState()

    def on_later(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(rl_colors.HexColor("#4B5563"))
        canvas.drawString(1.8 * cm, A4[1] - 1.2 * cm,
                          "Awaaz  ·  Project Report  ·  SIC AI Hackathon 4  ·  Problem 3")
        canvas.drawRightString(A4[0] - 1.8 * cm, A4[1] - 1.2 * cm, "Awaaz")
        canvas.setStrokeColor(rl_colors.HexColor("#DDD6E8"))
        canvas.setLineWidth(0.5)
        canvas.line(1.8 * cm, A4[1] - 1.4 * cm, A4[0] - 1.8 * cm, A4[1] - 1.4 * cm)
        canvas.line(1.8 * cm, 1.35 * cm, A4[0] - 1.8 * cm, 1.35 * cm)
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(rl_colors.HexColor("#6B7280"))
        canvas.drawString(1.8 * cm, 1.0 * cm, "Awaaz Project Report  ·  Version 1.0  ·  January 2027")
        canvas.drawRightString(A4[0] - 1.8 * cm, 1.0 * cm, f"Page {doc.page}")
        canvas.restoreState()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    pdf = SimpleDocTemplate(
        str(OUT_PDF), pagesize=A4,
        leftMargin=1.8 * cm, rightMargin=1.8 * cm,
        topMargin=1.9 * cm, bottomMargin=1.9 * cm,
        title="Awaaz Project Report", author="Awaaz Team",
    )
    pdf.build(story, onFirstPage=on_first, onLaterPages=on_later)


# --------------------------------------------------------------------------- Markdown writer
def write_markdown(blocks) -> None:
    out = []
    for block in blocks:
        kind = block[0]
        if kind == "title":
            data = block[1]
            out.append(f"# {data['title']}\n")
            out.append(f"## {data['subtitle']}\n")
            out.append(f"**{data['kind']}**\n")
            for line in data["meta"]:
                out.append(f"- {line}")
            out.append("")
        elif kind == "pagebreak":
            out.append("\n---\n")
        elif kind == "toc":
            out.append("## Contents\n")
            for item in block[1]:
                out.append(f"- {item}")
            out.append("")
        elif kind == "h1":
            out.append(f"## {block[1]}\n")
        elif kind == "h2":
            out.append(f"### {block[1]}\n")
        elif kind == "lead":
            out.append(f"{block[1]}\n")
        elif kind == "p":
            out.append(f"{block[1]}\n")
        elif kind == "bullets":
            for item in block[1]:
                out.append(f"- {item}")
            out.append("")
        elif kind == "numbered":
            for i, item in enumerate(block[1], 1):
                out.append(f"{i}. {item}")
            out.append("")
        elif kind == "table":
            _, header, rows, widths, caption = block
            out.append("| " + " | ".join(str(h) for h in header) + " |")
            out.append("|" + "|".join("---" for _ in header) + "|")
            for row in rows:
                out.append("| " + " | ".join(str(c) for c in row) + " |")
            if caption:
                out.append(f"\n*{caption}*")
            out.append("")
        elif kind == "code":
            _, lines, caption = block
            out.append("```bash")
            out.extend(lines)
            out.append("```")
            if caption:
                out.append(f"\n*{caption}*")
            out.append("")
        elif kind == "image":
            _, path, width, caption = block
            rel = path.relative_to(REPORT_DIR) if path.is_relative_to(REPORT_DIR) else path
            out.append(f"![{caption}]({rel})\n")
            if caption:
                out.append(f"*{caption}*")
            out.append("")
        elif kind == "callout":
            _, tone, title, text = block
            out.append(f"> **{title}**  \n> {text}\n")
    OUT_MD.write_text("\n".join(out), encoding="utf-8")


def main() -> None:
    build_assets()
    blocks = compose()
    write_docx(blocks)
    write_pdf(blocks)
    write_markdown(blocks)
    print(f"wrote {OUT_DOCX}")
    print(f"wrote {OUT_PDF}")
    print(f"wrote {OUT_MD}")


if __name__ == "__main__":
    main()

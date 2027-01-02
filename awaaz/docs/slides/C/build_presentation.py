"""Build docs/presentation.pptx for Awaaz.

Owner: C. Requires python-pptx (pip install python-pptx). Run from the repo root:

    python docs/slides/C/build_presentation.py

The deck covers the architecture and hands-on implementation. Evaluation numbers are
intentionally reported as pending until real src.eval artifacts exist in results/.
"""
from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "docs" / "presentation.pptx"

# Palette
BG = RGBColor(0xF7, 0xF5, 0xFA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
INK = RGBColor(0x15, 0x13, 0x21)
MUTED = RGBColor(0x4B, 0x55, 0x63)
LINE = RGBColor(0xDD, 0xD6, 0xE8)
DARK = RGBColor(0x0B, 0x10, 0x20)
DARK_CARD = RGBColor(0x16, 0x1E, 0x35)
DARK_LINE = RGBColor(0x2B, 0x36, 0x54)
VIOLET = RGBColor(0x6D, 0x28, 0xD9)
PURPLE_BG = RGBColor(0xED, 0xE9, 0xFE)
PINK = RGBColor(0xDB, 0x27, 0x77)
PINK_BG = RGBColor(0xFC, 0xE7, 0xF3)
AMBER = RGBColor(0xB4, 0x53, 0x09)
AMBER_BG = RGBColor(0xFE, 0xF3, 0xC7)
GREEN = RGBColor(0x04, 0x78, 0x57)
GREEN_BG = RGBColor(0xD1, 0xFA, 0xE5)
RED = RGBColor(0xB9, 0x1C, 0x1C)
RED_BG = RGBColor(0xFE, 0xE2, 0xE2)
CODE_BG = RGBColor(0x11, 0x17, 0x2A)
CODE_FG = RGBColor(0xE2, 0xE8, 0xF0)
CODE_ACCENT = RGBColor(0xA5, 0xB4, 0xFC)

FONT = "Arial"
MONO = "Consolas"


def new_prs() -> Presentation:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    return prs


def blank(prs: Presentation):
    return prs.slides.add_slide(prs.slide_layouts[6])


def bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def no_line(shape) -> None:
    shape.line.fill.background()


def no_shadow(shape) -> None:
    try:
        shape.shadow.inherit = False
    except Exception:
        pass


def rect(slide, x, y, w, h, fill=None, line=None, radius=True, line_w=1.0):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        shape.fill.background()
    else:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill
    if line is None:
        no_line(shape)
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(line_w)
    if radius:
        try:
            shape.adjustments[0] = 0.08
        except Exception:
            pass
    no_shadow(shape)
    return shape


def arrow(slide, x, y, w=0.22, h=0.18, color=MUTED, down=False) -> None:
    shape_type = MSO_SHAPE.DOWN_ARROW if down else MSO_SHAPE.RIGHT_ARROW
    shape = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    no_line(shape)
    no_shadow(shape)


def textbox(slide, x, y, w, h, runs, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
            margin=0.04, line_spacing=1.08):
    """runs: list of paragraphs; each is a dict or a list of run dicts."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = Inches(margin)
    tf.margin_right = Inches(margin)
    tf.margin_top = Inches(margin)
    tf.margin_bottom = Inches(margin)
    for idx, para in enumerate(runs):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        items = para if isinstance(para, list) else [para]
        for item in items:
            r = p.add_run()
            r.text = item.get("text", "")
            r.font.name = item.get("font", FONT)
            r.font.size = Pt(item.get("size", 12))
            r.font.bold = item.get("bold", False)
            r.font.italic = item.get("italic", False)
            r.font.color.rgb = item.get("color", INK)
        p.space_after = Pt(para.get("space_after", 2) if isinstance(para, dict) else 2)
    return box


def header(slide, kicker: str, title: str, num: int, accent: RGBColor = VIOLET) -> None:
    bg(slide, BG)
    rect(slide, 0, 0, 13.333, 0.08, fill=accent, radius=False)
    textbox(slide, 0.6, 0.28, 11.0, 0.3,
            [{"text": kicker.upper(), "size": 10.5, "bold": True, "color": accent}])
    textbox(slide, 0.6, 0.58, 12.1, 0.7,
            [{"text": title, "size": 27, "bold": True, "color": INK}])
    rect(slide, 0.62, 1.28, 0.55, 0.05, fill=accent, radius=False)
    # footer
    textbox(slide, 0.6, 7.14, 8.0, 0.24,
            [{"text": "Awaaz  ·  SIC AI Hackathon 4  ·  Problem 3: Speech Disentanglement",
              "size": 8.5, "color": MUTED}])
    textbox(slide, 11.9, 7.12, 0.85, 0.25,
            [{"text": f"{num:02d} / 14", "size": 9, "bold": True, "color": MUTED}],
            align=PP_ALIGN.RIGHT)


def card_title(slide, x, y, w, title, color=INK, size=13.5):
    textbox(slide, x, y, w, 0.32, [{"text": title, "size": size, "bold": True, "color": color}])


def code_block(slide, x, y, w, h, lines, size=10.5, title=None):
    rect(slide, x, y, w, h, fill=CODE_BG, line=DARK_LINE)
    top = y + 0.12
    if title:
        textbox(slide, x + 0.15, y + 0.08, w - 0.3, 0.26,
                [{"text": title, "size": 9, "bold": True, "color": CODE_ACCENT,
                  "font": MONO}])
        top = y + 0.36
    paras = []
    for line in lines:
        if isinstance(line, tuple):
            text, color = line
        else:
            text, color = line, CODE_FG
        paras.append({"text": text, "size": size, "color": color, "font": MONO,
                      "space_after": 1})
    textbox(slide, x + 0.12, top, w - 0.24, h - (top - y) - 0.08, paras,
            line_spacing=1.05)


def table(slide, x, y, w, h, data, col_widths, header_fill=INK, header_color=WHITE,
          font_size=10, header_size=10, row_h=None, first_col_bold=False):
    rows, cols = len(data), len(data[0])
    shape = slide.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = shape.table
    tbl.first_row = True
    tbl.horz_banding = False
    for i, cw in enumerate(col_widths):
        tbl.columns[i].width = Inches(cw)
    if row_h:
        for i, rh in enumerate(row_h):
            tbl.rows[i].height = Inches(rh)
    for r in range(rows):
        for c in range(cols):
            cell = tbl.cell(r, c)
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if r == 0:
                cell.fill.fore_color.rgb = header_fill
            else:
                cell.fill.fore_color.rgb = WHITE if r % 2 else RGBColor(0xF1, 0xEE, 0xF8)
            tf = cell.text_frame
            tf.clear()
            tf.word_wrap = True
            p = tf.paragraphs[0]
            r_obj = p.add_run()
            r_obj.text = str(data[r][c])
            r_obj.font.name = FONT
            r_obj.font.size = Pt(header_size if r == 0 else font_size)
            r_obj.font.bold = r == 0 or (first_col_bold and c == 0)
            r_obj.font.color.rgb = header_color if r == 0 else INK
    return tbl


def notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def add_bullets(slide, x, y, w, h, items, size=12, color=INK, bullet_color=VIOLET,
                spacing=5):
    paras = []
    for item in items:
        if isinstance(item, tuple):
            head, rest = item
            paras.append({
                "text": "\u25aa  ",
                "size": size,
                "color": bullet_color,
                "space_after": spacing,
                # first run followed by bold/regular content is handled below
            })
            paras[-1] = [
                {"text": "\u25aa  ", "size": size, "color": bullet_color},
                {"text": head, "size": size, "bold": True, "color": color},
                {"text": rest, "size": size, "color": color},
            ]
        else:
            paras.append([
                {"text": "\u25aa  ", "size": size, "color": bullet_color},
                {"text": item, "size": size, "color": color},
            ])
        # copy spacing via dict wrapper after creation
    box = textbox(slide, x, y, w, h, paras, line_spacing=1.12)
    return box


def build() -> None:
    prs = new_prs()

    # ---------------------------------------------------------------- slide 1
    s = blank(prs)
    bg(s, DARK)
    rect(s, 0.58, 0.58, 0.06, 1.65, fill=VIOLET, radius=False)
    textbox(s, 0.82, 0.45, 11.5, 0.32,
            [{"text": "SIC AI HACKATHON 4  ·  PROBLEM 3: SPEECH DISENTANGLEMENT",
              "size": 11.5, "bold": True, "color": CODE_ACCENT}])
    textbox(s, 0.82, 0.92, 11.5, 0.9,
            [{"text": "Awaaz", "size": 56, "bold": True, "color": WHITE}])
    textbox(s, 0.82, 1.86, 11.6, 0.55,
            [{"text": "Split any voice into words, speaker, style and room.",
              "size": 24, "color": RGBColor(0xE9, 0xD5, 0xFF)}])
    textbox(s, 0.82, 2.62, 10.8, 0.4,
            [{"text": "Architecture and hands-on implementation",
              "size": 15, "color": RGBColor(0xCB, 0xD5, 0xE1)}])

    factors = [
        ("Content", "what is said", VIOLET, PURPLE_BG),
        ("Speaker", "who says it", PINK, PINK_BG),
        ("Style", "how it is said", AMBER, AMBER_BG),
        ("Room", "where it is said", GREEN, GREEN_BG),
    ]
    for i, (name, desc, col, light) in enumerate(factors):
        x = 0.82 + i * 2.95
        rect(s, x, 3.35, 2.68, 0.96, fill=DARK_CARD, line=col, line_w=1.4)
        rect(s, x + 0.15, 3.58, 0.09, 0.48, fill=col, radius=False)
        textbox(s, x + 0.35, 3.45, 2.2, 0.34,
                [{"text": name, "size": 16, "bold": True, "color": WHITE}])
        textbox(s, x + 0.35, 3.80, 2.2, 0.3,
                [{"text": desc, "size": 11, "color": RGBColor(0xCB, 0xD5, 0xE1)}])

    rect(s, 0.82, 4.66, 11.65, 1.1, fill=DARK_CARD, line=DARK_LINE)
    textbox(s, 1.05, 4.82, 11.2, 0.78,
            [[{"text": "One clip in, four independent codes out — ",
               "size": 17, "bold": True, "color": WHITE},
              {"text": "change one code, rebuild the audio.", "size": 17,
               "color": CODE_ACCENT}]], anchor=MSO_ANCHOR.MIDDLE)

    textbox(s, 0.82, 6.15, 11.65, 0.55,
            [[{"text": "Team  ", "size": 11, "bold": True, "color": CODE_ACCENT},
              {"text": "Jhanvi — data, probes, evaluation   ·   "
                       "Divyanshi — model, training, checkpointing   ·   "
                       "Srishti — audio, inference, app, web UI, docs",
               "size": 11, "color": RGBColor(0xCB, 0xD5, 0xE1)}]])
    textbox(s, 0.82, 6.86, 11.6, 0.3,
            [{"text": "github.com/itsdivyaXhiii11/Awaaz", "size": 10,
              "color": RGBColor(0x94, 0xA3, 0xB8), "font": MONO}])
    notes(s, "Awaaz is a speech disentanglement system built for SIC AI Hackathon 4, "
             "Problem 3. It takes one 16 kHz speech clip and decomposes it into four "
             "independent codes: content (the words), speaker identity, style "
             "(default/friendly/sad/whispering), and room acoustics. The interface lets "
             "a user analyse a clip, swap one factor from another clip, or re-record a "
             "dry clip through a room preset, then re-synthesises audio with a shared "
             "mel decoder and a pretrained HiFi-GAN vocoder. This deck covers the "
             "architecture and how the implementation is wired end-to-end.")

    # ---------------------------------------------------------------- slide 2
    s = blank(prs)
    header(s, "01 · Motivation", "One recording mixes four things. We pull them apart.", 2,
           accent=PINK)
    factors = [
        ("Content", "What is said",
         "Phonemes and words; 29 CTC classes (blank + a–z + apostrophe).",
         VIOLET, PURPLE_BG),
        ("Speaker", "Who says it", "Identity and timbre represented by a 192-d vector.",
         PINK, PINK_BG),
        ("Style", "How it is said", "Four prompted styles: default, friendly, sad, whispering.",
         AMBER, AMBER_BG),
        ("Room", "Where it is said", "Acoustic space, captured mainly by RT60 and the RIR.",
         GREEN, GREEN_BG),
    ]
    for i, (name, sub, desc, col, light) in enumerate(factors):
        x = 0.6 + i * 3.09
        rect(s, x, 1.62, 2.9, 1.85, fill=WHITE, line=LINE)
        rect(s, x, 1.62, 2.9, 0.08, fill=col, radius=False)
        textbox(s, x + 0.18, 1.82, 2.55, 0.28,
                [{"text": sub.upper(), "size": 8.5, "bold": True, "color": col}])
        textbox(s, x + 0.18, 2.08, 2.55, 0.38,
                [{"text": name, "size": 18, "bold": True, "color": INK}])
        textbox(s, x + 0.18, 2.52, 2.55, 0.8,
                [{"text": desc, "size": 10.5, "color": MUTED}])

    rect(s, 0.6, 3.78, 5.9, 2.92, fill=WHITE, line=LINE)
    card_title(s, 0.85, 3.95, 5.3, "The editing problem", INK)
    add_bullets(s, 0.85, 4.38, 5.35, 2.1, [
        ("Changing one attribute ", "normally means re-recording: a new voice also changes "
         "pacing, prosody and room sound."),
        ("A naive autoencoder ", "can reconstruct audio while still entangling factors — "
         "editing one code changes the others."),
        ("We need codes that ", "preserve their own factor and hide the other three."),
    ], size=12, bullet_color=PINK, spacing=8)

    rect(s, 6.8, 3.78, 5.92, 2.92, fill=DARK, line=DARK)
    textbox(s, 7.05, 3.94, 5.4, 0.3,
            [{"text": "THE AWAAZ IDEA", "size": 9, "bold": True, "color": CODE_ACCENT}])
    chained = [
        [{"text": "1  Encode ", "size": 13, "bold": True, "color": WHITE},
         {"text": "a clip with frozen WavLM into four compact codes.", "size": 12,
          "color": RGBColor(0xCB, 0xD5, 0xE1)}],
        [{"text": "2  Train ", "size": 13, "bold": True, "color": WHITE},
         {"text": "on single-factor pairs with consistency, adversarial probes and "
                  "cross-covariance.", "size": 12, "color": RGBColor(0xCB, 0xD5, 0xE1)}],
        [{"text": "3  Edit or swap ", "size": 13, "bold": True, "color": WHITE},
         {"text": "one code, decode to log-mel, vocode back to audio.", "size": 12,
          "color": RGBColor(0xCB, 0xD5, 0xE1)}],
    ]
    textbox(s, 7.05, 4.36, 5.4, 2.05, chained, line_spacing=1.22)
    notes(s, "A speech recording mixes four factors. Today changing a voice or room "
             "means re-recording, and a plain autoencoder reconstructs audio without "
             "guaranteeing that each code controls only one factor. Awaaz addresses this "
             "with four explicit codes and a training objective designed to disentangle "
             "them. The four code shapes are content (T,), speaker (192,), style (64,) "
             "and room (64,).")

    # ---------------------------------------------------------------- slide 3
    s = blank(prs)
    header(s, "02 · Architecture", "End-to-end system architecture", 3, accent=VIOLET)
    boxes = [
        ("Audio in", "16 kHz mono\n≤ 10 s", VIOLET, PURPLE_BG, 0.6, 1.22),
        ("Frozen WavLM", "wavlm-base-plus\n50 frames / s", INK, WHITE, 2.08, 1.75),
        ("Four heads", "CTC · 192 · 64 · 64\nattentive pooling", VIOLET, PURPLE_BG, 4.09, 1.98),
        ("Four codes", "content · speaker\nstyle · room", PINK, PINK_BG, 6.33, 1.5),
        ("Mel decoder", "80-bin log-mel\n62.5 Hz", AMBER, AMBER_BG, 8.09, 1.45),
        ("HiFi-GAN", "pretrained\n16 kHz vocoder", GREEN, GREEN_BG, 9.8, 1.45),
        ("Audio out", "rebuilt WAV\nsweep / swap / RIR", INK, WHITE, 11.5, 1.25),
    ]
    for title, sub, col, fill, x, w in boxes:
        y = 1.68
        rect(s, x, y, w, 1.28, fill=fill, line=col, line_w=1.2)
        rect(s, x, y, w, 0.06, fill=col, radius=False)
        textbox(s, x + 0.08, y + 0.2, w - 0.16, 0.34,
                [{"text": title, "size": 11.5, "bold": True, "color": INK}],
                align=PP_ALIGN.CENTER)
        textbox(s, x + 0.08, y + 0.58, w - 0.16, 0.55,
                [{"text": line, "size": 9, "color": MUTED} for line in sub.split("\n")],
                align=PP_ALIGN.CENTER, line_spacing=1.0)
    arrow_x = [1.82, 3.85, 6.09, 7.85, 9.56, 11.27]
    for ax in arrow_x:
        arrow(s, ax, 2.22, w=0.23, h=0.18, color=VIOLET)

    # training strip
    rect(s, 0.6, 3.25, 12.12, 0.78, fill=DARK, line=DARK)
    textbox(s, 0.82, 3.39, 11.7, 0.52,
            [[{"text": "Training signals   ", "size": 11, "bold": True,
               "color": CODE_ACCENT},
              {"text": "mel L1 reconstruction  ·  CTC content  ·  pair consistency  ·  "
                       "adversarial probes (gradient reversal)  ·  cross-covariance",
               "size": 11, "color": WHITE}]], anchor=MSO_ANCHOR.MIDDLE)

    cards = [
        ("Frozen encoder, small trainable core",
         "WavLM stays in eval mode; only four heads, the mel decoder and probe MLPs are "
         "trained. Checkpoints store trainable state only.", VIOLET),
        ("Stable module contracts",
         "A owns get_pairs; B owns encode / decode / swap_codes; C owns load_wav / mel / "
         "vocode. Every file has one owner in CODEOWNERS.", PINK),
        ("Three ways to use it",
         "Gradio app with four tabs; a 9-page web UI + JSON API via web_app.py; and a "
         "Python CLI example for scripted analysis and swapping.", GREEN),
    ]
    for i, (title, body, col) in enumerate(cards):
        x = 0.6 + i * 4.09
        rect(s, x, 4.3, 3.94, 2.15, fill=WHITE, line=LINE)
        rect(s, x, 4.3, 0.07, 2.15, fill=col, radius=False)
        textbox(s, x + 0.22, 4.48, 3.55, 0.35,
                [{"text": title, "size": 13, "bold": True, "color": INK}])
        textbox(s, x + 0.22, 4.9, 3.55, 1.35,
                [{"text": body, "size": 10.8, "color": MUTED}], line_spacing=1.15)
    notes(s, "This is the full system. Audio is loaded at 16 kHz mono, passed through a "
             "frozen microsoft/wavlm-base-plus encoder, and consumed by four heads. "
             "The content head is a frame-wise linear classifier trained with CTC; "
             "speaker, style and room use attentive pooling followed by linear layers. "
             "The decoder combines content embeddings with projected speaker, style and "
             "room vectors and outputs an 80-bin log-mel in HiFi-GAN's format. The "
             "pretrained HiFi-GAN vocoder turns the mel into playable audio. The same "
             "model is served by three surfaces: Gradio, the web UI/API and a CLI example.")

    # ---------------------------------------------------------------- slide 4
    s = blank(prs)
    header(s, "03 · Model", "One encoder, four codes, one decoder", 4, accent=VIOLET)
    heads = [
        ("Content", "(T,)  int64", "29 classes: blank + a–z + apostrophe\nFrame linear + CTC loss",
         VIOLET, PURPLE_BG),
        ("Speaker", "(192,)  float32", "Attentive pooling over WavLM frames\nLinear projection",
         PINK, PINK_BG),
        ("Style", "(64,)  float32", "Attentive pooling over WavLM frames\nLinear projection",
         AMBER, AMBER_BG),
        ("Room", "(64,)  float32", "Attentive pooling over WavLM frames\nLinear projection",
         GREEN, GREEN_BG),
    ]
    for i, (name, shape, desc, col, light) in enumerate(heads):
        x = 0.6 + i * 3.09
        rect(s, x, 1.55, 2.9, 1.45, fill=light, line=col, line_w=1.1)
        textbox(s, x + 0.15, 1.68, 1.5, 0.3,
                [{"text": name, "size": 14, "bold": True, "color": INK}])
        textbox(s, x + 1.55, 1.7, 1.2, 0.28,
                [{"text": shape, "size": 9.5, "bold": True, "color": col, "font": MONO}],
                align=PP_ALIGN.RIGHT)
        textbox(s, x + 0.15, 2.05, 2.6, 0.8,
                [{"text": line, "size": 9.8, "color": MUTED} for line in desc.split("\n")],
                line_spacing=1.12)

    code_block(s, 0.6, 3.3, 6.0, 3.25, [
        ("from src import model", CODE_ACCENT),
        "",
        "codes = model.encode(wav)",
        "    # content (T,) int64, speaker (192,),",
        "    # style (64,), room (64,)",
        "",
        "mel = model.decode(codes)",
        "    # (80, ceil(T * 320 / 256)) log-mel",
        "",
        "mixed = model.swap_codes(a, b, 'speaker')",
        "text = model.ids_to_text(",
        "    model.greedy_decode(logits))",
    ], size=11, title="model contract")

    rect(s, 6.8, 3.3, 5.92, 3.25, fill=WHITE, line=LINE)
    card_title(s, 7.02, 3.46, 5.4, "Decoder and shape contract", INK, 13)
    add_bullets(s, 7.02, 3.88, 5.45, 2.45, [
        ("Frame count: ", "T = floor((N - 400) / 320) + 1 at 50 Hz; WavLM drops the first "
         "400 samples."),
        ("Mel decoder: ", "content embeddings + projected speaker/style/room feed conv "
         "blocks and a linear 50 → 62.5 Hz resample."),
        ("Length alignment: ", "decoder mel is 1–2 frames shorter than audio.mel(wav); "
         "the loss trims both to min length."),
        ("Checkpoints: ", "model.trainable_state() stores heads + decoder + probes; the "
         "frozen encoder is rebuilt from config."),
    ], size=10.8, bullet_color=VIOLET, spacing=5)
    notes(s, "The model contract is deliberately small. encode returns a dict with the "
             "four codes; decode takes that dict and returns an 80-bin log-mel. The "
             "decoder is not a waveform model: it reconstructs the mel and hands it to "
             "the pretrained HiFi-GAN vocoder. One important implementation detail is "
             "the 400-sample offset in WavLM, which makes the decoded mel one or two "
             "frames shorter than audio.mel; training trims both sides to the shorter "
             "length. Only heads, decoder and probes are stored in checkpoints, which "
             "keeps checkpoint files small.")

    # ---------------------------------------------------------------- slide 5
    s = blank(prs)
    header(s, "04 · Data", "Single-factor pairs make disentanglement learnable", 5,
           accent=GREEN)
    stats = [
        ("25", "synthetic speakers", "SynSpeech Medium · 15 F / 10 M"),
        ("452", "shared sentences", "4 styles · 16 kHz mono"),
        ("1,000", "RIRs with RT60", "RIR-Mega rir_output_1k"),
        ("4", "pair kinds", "content · speaker · style · room"),
    ]
    for i, (big, label, sub) in enumerate(stats):
        x = 0.6 + i * 3.09
        rect(s, x, 1.55, 2.9, 1.2, fill=WHITE, line=LINE)
        textbox(s, x + 0.16, 1.65, 1.25, 0.5,
                [{"text": big, "size": 25, "bold": True, "color": GREEN}])
        textbox(s, x + 1.35, 1.72, 1.42, 0.3,
                [{"text": label, "size": 10, "bold": True, "color": INK}])
        textbox(s, x + 1.35, 2.0, 1.42, 0.55,
                [{"text": sub, "size": 8.8, "color": MUTED}])

    rect(s, 0.6, 3.02, 5.85, 3.52, fill=WHITE, line=LINE)
    card_title(s, 0.82, 3.18, 5.35, "Disjoint splits (seed 0)", INK)
    split_rows = [
        ["Split", "Clips", "Role"],
        ["train", "29,880", "fit heads, decoder, probes"],
        ["val", "216", "checkpoint selection / early stop"],
        ["test", "1,160", "held-out speakers, sentences, rooms"],
        ["speaker_probe", "4,176", "known-speaker held-out probe"],
    ]
    table(s, 0.82, 3.62, 5.4, 2.0, split_rows, [1.55, 1.0, 2.85],
          header_fill=GREEN, font_size=10, header_size=9.8,
          row_h=[0.38, 0.36, 0.36, 0.4, 0.42], first_col_bold=True)
    textbox(s, 0.82, 5.78, 5.4, 0.62,
            [{"text": "5 speakers, 50 sentences and 200 rooms are held out. "
                      "verify_splits() enforces zero overlap, including duplicate-sentence "
                      "grouping by sentence_id.", "size": 9.8, "color": MUTED}],
            line_spacing=1.1)

    rect(s, 6.75, 3.02, 5.97, 3.52, fill=WHITE, line=LINE)
    card_title(s, 6.97, 3.18, 5.5, "How a pair is built", INK)
    pair_rows = [
        ["Changed", "Held fixed", "Example"],
        ["content", "speaker, style, room", "same voice, new sentence"],
        ["speaker", "sentence, style, room", "same words, new speaker"],
        ["style", "speaker, sentence, room", "same clip, new delivery"],
        ["room", "speaker, sentence, style", "same dry clip, new RIR"],
    ]
    table(s, 6.97, 3.62, 5.5, 2.0, pair_rows, [0.95, 2.25, 2.3],
          header_fill=VIOLET, font_size=9.8, header_size=9.8,
          row_h=[0.38, 0.38, 0.38, 0.38, 0.38], first_col_bold=True)
    textbox(s, 6.97, 5.78, 5.5, 0.62,
            [{"text": "get_pairs(split, kind) caps pairs at 1,000 train / 200 val per kind. "
                      "Room presets small_room, classroom and hall come only from held-out "
                      "test rooms.", "size": 9.8, "color": MUTED}], line_spacing=1.1)
    notes(s, "The data pipeline prepares SynSpeech Medium and RIR-Mega under "
             "data/processed. Splits are disjoint by speaker, sentence and room, with zero "
             "overlap verified automatically. Training uses single-factor pairs: two "
             "clips share three factors and differ in exactly one, so the shared codes "
             "can be pulled together and the changed factor is the signal to encode. "
             "Caps of 1,000 train and 200 val pairs per kind keep each epoch and GPU "
             "memory manageable. Room presets are selected strictly from held-out rooms.")

    # ---------------------------------------------------------------- slide 6
    s = blank(prs)
    header(s, "05 · Training", "Disentanglement objective and three run recipes", 6,
           accent=AMBER)
    rect(s, 0.6, 1.55, 7.05, 4.95, fill=WHITE, line=LINE)
    card_title(s, 0.82, 1.7, 6.6, "Objective terms", INK)
    objective = [
        ["Term", "Weight", "Role"],
        ["Mel L1", "1.0", "reconstruct waveform content in mel space"],
        ["CTC loss", "0.5", "supervise content logits against transcript"],
        ["Pair consistency", "0.5", "shared factors match across a pair"],
        ["Adversarial probes", "0.05", "12 MLPs + gradient reversal hide other factors"],
        ["Cross-covariance", "0.05", "decorrelate every pair of codes in a batch"],
    ]
    table(s, 0.82, 2.12, 6.6, 2.85, objective, [1.55, 0.7, 4.35],
          header_fill=AMBER, font_size=9.6, header_size=9.6,
          row_h=[0.38, 0.42, 0.42, 0.42, 0.52, 0.52], first_col_bold=True)
    textbox(s, 0.82, 5.12, 6.6, 1.15,
            [[{"text": "Ramp: ", "size": 10.3, "bold": True, "color": INK},
              {"text": "both disentanglement terms ramp linearly from 0 to weight over "
                       "2,000 optimizer steps. Probes learn to predict; negated gradients "
                       "teach each code to hide the other factor.", "size": 10.3,
               "color": MUTED}]], line_spacing=1.15)

    rect(s, 7.9, 1.55, 4.82, 2.3, fill=WHITE, line=LINE)
    card_title(s, 8.12, 1.7, 4.4, "Run configurations", INK)
    runs = [
        ["Run", "Consist.", "Adv.", "xCov"],
        ["baseline", "0", "0", "0"],
        ["v1", "0.5", "0", "0"],
        ["final", "0.5", "0.05", "0.05"],
    ]
    table(s, 8.12, 2.12, 4.38, 1.5, runs, [1.25, 1.05, 1.0, 1.08],
          header_fill=INK, font_size=10, header_size=9.6,
          row_h=[0.36, 0.36, 0.36, 0.36], first_col_bold=True)
    textbox(s, 8.12, 3.6, 4.38, 0.22,
            [{"text": "All runs: mel L1 = 1.0, CTC = 0.5", "size": 8.8, "color": MUTED}])

    rect(s, 7.9, 4.0, 4.82, 2.5, fill=DARK, line=DARK)
    textbox(s, 8.12, 4.14, 4.4, 0.28,
            [{"text": "OPTIMISATION + ARTIFACTS", "size": 9, "bold": True,
              "color": CODE_ACCENT}])
    add_bullets(s, 8.12, 4.5, 4.4, 1.8, [
        "AdamW · lr 3e-4 · wd 0.01 · grad clip 1.0",
        "500-step warmup + cosine decay; batch = 8 pairs",
        "30 epochs; save last.pt, best.pt, log.jsonl",
        "Resume with --resume; frozen WavLM in eval mode",
    ], size=10, color=WHITE, bullet_color=CODE_ACCENT, spacing=5)
    textbox(s, 8.12, 6.08, 4.4, 0.28,
            [{"text": "Status: v1 and final trained on Colab T4; baseline pending.",
              "size": 9.3, "bold": True, "color": RGBColor(0xFD, 0xE6, 0x8A)}])
    notes(s, "Training combines five terms. Mel L1 and CTC are the basic reconstruction "
             "and transcription losses. Pair consistency pulls together the codes for "
             "factors a pair shares. Adversarial probes are 12 small MLPs that read one "
             "code and try to predict another factor; gradient reversal makes the code "
             "hide that factor. Cross-covariance penalises correlation between every "
             "pair of code vectors. The committed configs form an ablation ladder: "
             "baseline uses only mel + CTC; v1 adds consistency; final adds adversarial "
             "probes and cross-covariance, both ramped over 2,000 steps. Optimisation "
             "is AdamW with warmup + cosine, 30 epochs, batch of 8 pairs, saving "
             "resumable last/best checkpoints and a JSONL log. v1 and final have been "
             "trained on a Colab T4; baseline is still pending.")

    # ---------------------------------------------------------------- slide 7
    s = blank(prs)
    header(s, "06 · Hands-on", "From clone to running app in five commands", 7,
           accent=VIOLET)
    code_block(s, 0.6, 1.55, 6.55, 4.95, [
        ("# 1. environment", CODE_ACCENT),
        "python -m venv .venv && source .venv/bin/activate",
        "pip install -r requirements/app.txt",
        "",
        ("# 2. web UI + JSON backend (port 7861)", CODE_ACCENT),
        "python web_app.py --host 127.0.0.1 --port 7861",
        "",
        ("# 3. Gradio app with four tabs (port 7860)", CODE_ACCENT),
        "python app.py",
        "",
        ("# 4. one-clip CLI: analyse, spectrogram, swap", CODE_ACCENT),
        "python examples/analyse_clip.py clip.wav \\",
        "  --spectrogram spec.png --swap-with donor.wav \\",
        "  --factor speaker --alpha 0.5 --out out.wav",
        "",
        ("# 5. tests + lint", CODE_ACCENT),
        "pytest -q && ruff check .",
    ], size=10.4, title="quickstart")
    rect(s, 7.4, 1.55, 5.32, 4.95, fill=WHITE, line=LINE)
    card_title(s, 7.62, 1.7, 4.9, "Repository map", INK)
    tree = [
        ("src/audio.py", "load_wav · mel · vocode · mel_to_figure"),
        ("src/model.py", "encode · decode · swap_codes · checkpoints"),
        ("src/losses.py", "mel L1 · CTC · consistency · probes"),
        ("src/train.py", "config-driven loop · resume · preflight"),
        ("src/data.py", "prepare_data · get_pairs · verify_splits"),
        ("src/probes.py", "linear probes · leakage matrix"),
        ("src/eval.py", "metrics · swap eval · comparisons"),
        ("src/infer.py", "analyse · swap · room · results"),
        ("app.py / web_app.py", "Gradio tabs + HTTP/JSON server"),
        ("ui/", "9 pages · awaaz-api.js · local images"),
        ("configs/ · tests/", "run YAMLs · 48 tests"),
    ]
    for i, (name, desc) in enumerate(tree):
        y = 2.08 + i * 0.385
        textbox(s, 7.62, y, 1.85, 0.3,
                [{"text": name, "size": 9.3, "bold": True, "color": VIOLET,
                  "font": MONO}])
        textbox(s, 9.45, y, 3.05, 0.3,
                [{"text": desc, "size": 9.1, "color": MUTED}])
        if i < len(tree) - 1:
            rect(s, 7.62, y + 0.32, 4.85, 0.008, fill=LINE, radius=False)
    notes(s, "This is the practical entry point. After installing requirements/app.txt, "
             "the web UI and JSON backend start with web_app.py, the Gradio app starts "
             "with app.py, and the CLI example demonstrates loading a clip, writing an "
             "analysis JSON and spectrogram, and swapping a factor from a donor clip. "
             "The repository is split by responsibility: audio, model, losses, training, "
             "data, probes, evaluation, inference, and the two front ends. Model code "
             "can be exercised independently through encode, decode and swap_codes.")

    # ---------------------------------------------------------------- slide 8
    s = blank(prs)
    header(s, "07 · Hands-on: Inference", "What happens when a clip hits Analyse or Swap",
           8, accent=PINK)
    steps = [
        ("01", "Load audio", "audio.load_wav(path) normalises to mono 16 kHz float32 and "
         "computes the HiFi-GAN log-mel with audio.mel(wav).", VIOLET),
        ("02", "Encode + resolve checkpoint", "model.encode(wav) returns four codes. "
         "get_model() checks AWAZ_CHECKPOINT, then configs/app.yaml (ckpt/latest.pt); a "
         "missing file warns and uses untrained heads.", PINK),
        ("03", "Analyse", "Greedy CTC decode gives the transcript. Acoustic estimates "
         "give gender (F0 autocorrelation threshold 165 Hz), style (voiced fraction / F0 "
         "CV) and blind RT60 (envelope decay).", AMBER),
        ("04", "Swap", "swap_codes(a, b, factor) replaces one factor. alpha linearly "
         "blends continuous speaker/style/room vectors; content switches at alpha ≥ 0.5.", GREEN),
        ("05", "Rebuild audio", "model.decode(codes) → audio.vocode(mel) returns a 16 kHz "
         "waveform. mel_to_figure renders the spectrogram shown in the UI.", VIOLET),
    ]
    for i, (num, title, body, col) in enumerate(steps):
        y = 1.52 + i * 0.92
        rect(s, 0.6, y, 6.7, 0.82, fill=WHITE, line=LINE)
        rect(s, 0.6, y, 0.07, 0.82, fill=col, radius=False)
        textbox(s, 0.78, y + 0.11, 0.45, 0.3,
                [{"text": num, "size": 13, "bold": True, "color": col, "font": MONO}])
        textbox(s, 1.22, y + 0.09, 1.85, 0.3,
                [{"text": title, "size": 12, "bold": True, "color": INK}])
        textbox(s, 3.02, y + 0.08, 4.12, 0.68,
                [{"text": body, "size": 9.4, "color": MUTED}], line_spacing=1.06)

    code_block(s, 7.55, 1.52, 5.17, 2.6, [
        ("from src import infer", CODE_ACCENT),
        "",
        "info, fig = infer.analyse('clip.wav')",
        "audio_wav, fb, fa = infer.swap_clips(",
        "    'a.wav', 'b.wav', 'speaker', alpha=0.5)",
        "out = infer.change_room(",
        "    'dry.wav', 'concert hall')",
    ], size=9.8, title="python api")
    rect(s, 7.55, 4.3, 5.17, 2.18, fill=WHITE, line=LINE)
    card_title(s, 7.77, 4.44, 4.7, "Room Changer implementation", INK, 12.5)
    add_bullets(s, 7.77, 4.82, 4.75, 1.55, [
        "Looks up data/processed/room_presets.json or finds the RIR under data/raw/rirmega.",
        "FFT convolution with direct-path alignment, energy normalisation, peak 0.95.",
        "Aliases map UI names to presets: studio / bathroom / outdoor → small_room, "
        "custom space → classroom, concert hall → hall.",
    ], size=9.3, bullet_color=PINK, spacing=4)
    notes(s, "This slide walks through the inference path used by both the Gradio app and "
             "the web backend. First load_wav and mel. Then encode and resolve the model: "
             "the code checks AWAZ_CHECKPOINT first, then configs/app.yaml, and warns if "
             "no checkpoint exists. Analyse decodes the content head greedily and uses "
             "acoustic heuristics for gender, style and RT60 until probe classifiers are "
             "exported. Swap replaces one code; continuous factors interpolate with alpha "
             "while content flips at alpha 0.5. The decoder and HiFi-GAN vocoder rebuild "
             "audio. Room Changer uses real RIRs from the prepared preset JSON or the "
             "rirmega folder, applies FFT convolution with direct-path alignment and "
             "normalises energy. Note that real RIR files and a trained checkpoint are "
             "not committed, so a fresh machine needs those supplied.")

    # ---------------------------------------------------------------- slide 9
    s = blank(prs)
    header(s, "08 · Hands-on: Interfaces", "Two front ends, one backend contract", 9,
           accent=VIOLET)
    rect(s, 0.6, 1.55, 6.3, 1.42, fill=DARK, line=DARK)
    textbox(s, 0.82, 1.68, 5.9, 0.3,
            [{"text": "BROWSER  ·  ui/ (9 pages + awaaz-api.js)", "size": 10.5,
              "bold": True, "color": WHITE}])
    pages = ["Home", "Analyse", "Swap Lab", "Room Changer", "Results", "Listening Room",
             "How It Works", "Help Centre", "Frequency Settings"]
    for i, page in enumerate(pages):
        px = 0.82 + (i % 5) * 1.17
        py = 2.06 + (i // 5) * 0.38
        rect(s, px, py, 1.08, 0.29, fill=DARK_CARD, line=DARK_LINE)
        textbox(s, px + 0.02, py + 0.04, 1.04, 0.22,
                [{"text": page, "size": 7.8, "bold": True, "color": CODE_ACCENT}],
                align=PP_ALIGN.CENTER)

    arrow(s, 5.86, 3.0, w=0.28, h=0.17, color=VIOLET, down=True)
    rect(s, 4.4, 3.18, 3.2, 1.25, fill=WHITE, line=VIOLET, line_w=1.4)
    textbox(s, 4.55, 3.3, 2.9, 0.32,
            [{"text": "web_app.py", "size": 13.5, "bold": True, "color": INK,
              "font": MONO}], align=PP_ALIGN.CENTER)
    textbox(s, 4.55, 3.68, 2.9, 0.55,
            [{"text": "stdlib ThreadingHTTPServer\nserves ui/ + JSON API",
              "size": 9.2, "color": MUTED}], align=PP_ALIGN.CENTER, line_spacing=1.05)

    arrow(s, 5.86, 4.44, w=0.28, h=0.19, color=VIOLET, down=True)
    rect(s, 0.6, 4.68, 8.0, 0.72, fill=PURPLE_BG, line=VIOLET)
    textbox(s, 0.78, 4.78, 7.65, 0.52,
            [[{"text": "GET ", "size": 9.5, "bold": True, "color": GREEN, "font": MONO},
              {"text": "/api/health  /api/results  /api/presets    ",
               "size": 9.5, "color": INK, "font": MONO},
              {"text": "POST ", "size": 9.5, "bold": True, "color": PINK, "font": MONO},
              {"text": "/api/analyse  /api/swap  /api/room", "size": 9.5, "color": INK,
               "font": MONO}]], anchor=MSO_ANCHOR.MIDDLE)

    rect(s, 0.6, 5.56, 8.0, 0.92, fill=WHITE, line=LINE)
    add_bullets(s, 0.82, 5.66, 7.6, 0.75, [
        "Base64 WAV/JSON payloads with a 25 MB cap; 16-bit WAV responses; temporary files "
        "cleaned; path traversal blocked; default bind 127.0.0.1:7861.",
        "Gradio app.py exposes the same four flows as tabs (Analyse, Swap Lab, Room "
        "Changer, Results); --host/--port make web_app container-friendly.",
    ], size=9.3, bullet_color=VIOLET, spacing=2)

    # right column: feature cards
    feats = [
        ("Analyse", "Trim/waveform + transcript, gender/style/RT60 estimates, spectrogram.",
         VIOLET),
        ("Swap Lab", "Pick clip B and swap speaker, style, room or content with an alpha slider.",
         PINK),
        ("Room Changer", "Choose small_room, classroom or hall and convolve with the held-out RIR.",
         AMBER),
        ("Results", "Live probe matrix, speaker EER, audio quality and run comparison from "
         "results/.", GREEN),
    ]
    for i, (title, body, col) in enumerate(feats):
        y = 1.55 + i * 1.25
        rect(s, 9.2, y, 3.52, 1.1, fill=WHITE, line=LINE)
        rect(s, 9.2, y, 0.07, 1.1, fill=col, radius=False)
        textbox(s, 9.38, y + 0.1, 3.15, 0.28,
                [{"text": title, "size": 12.5, "bold": True, "color": INK}])
        textbox(s, 9.38, y + 0.42, 3.15, 0.62,
                [{"text": body, "size": 9.3, "color": MUTED}], line_spacing=1.06)
    notes(s, "The interface layer has two front ends. The Gradio app exposes Analyse, "
             "Swap Lab, Room Changer and Results as tabs. The static web UI has nine "
             "linked pages, with Analyse, Swap Lab, Room Changer and Results wired to the "
             "stdlib JSON backend through awaaz-api.js; the other pages document the "
             "concept and settings. The API accepts base64 audio, caps request size at "
             "25 MB, cleans temporary files, guards path traversal and returns 16-bit WAV. "
             "Results reads only real files in results/ and shows an empty state until "
             "evaluation artifacts exist.")

    # ---------------------------------------------------------------- slide 10
    s = blank(prs)
    header(s, "09 · Evaluation", "Measure leakage, not just reconstruction", 10, accent=GREEN)
    rect(s, 0.6, 1.55, 5.7, 2.7, fill=WHITE, line=LINE)
    card_title(s, 0.82, 1.69, 5.25, "What src.eval measures", INK)
    metrics = [
        ["Area", "Metrics"],
        ["Content", "WER / CER on transcripts and swaps"],
        ["Speaker", "EER on held-out speaker codes"],
        ["Style / room", "Style Macro-F1 · RT60 MAE (s)"],
        ["Audio quality", "STOI · PESQ on reconstructed audio"],
        ["Disentanglement", "Probe leakage matrix; off-diagonal mean"],
    ]
    table(s, 0.82, 2.08, 5.28, 1.95, metrics, [1.45, 3.83],
          header_fill=GREEN, font_size=9.4, header_size=9.4,
          row_h=[0.32, 0.32, 0.32, 0.32, 0.32, 0.32], first_col_bold=True)

    rect(s, 0.6, 4.45, 5.7, 2.05, fill=PURPLE_BG, line=VIOLET)
    card_title(s, 0.82, 4.58, 5.25, "How the probe matrix works", VIOLET, 12.5)
    add_bullets(s, 0.82, 4.98, 5.28, 1.45, [
        "Train one linear probe per factor (content, speaker, style, room).",
        "Score every code with every probe: diagonal should dominate; off-diagonal "
        "cells near chance mean low leakage.",
        "Compare runs with src.eval --mode compare baseline vs candidate, then read the "
        "artifacts in the Results tab.",
    ], size=9.6, bullet_color=VIOLET, spacing=4)

    code_block(s, 6.55, 1.55, 6.17, 2.75, [
        ("# per run on the held-out test split", CODE_ACCENT),
        "AWAZ_CHECKPOINT=ckpt/final/best.pt \\",
        "  python -m src.eval --config configs/data.yaml \\",
        "  --mode eval --prefix final --split test",
        "",
        ("# compare baseline vs final", CODE_ACCENT),
        "python -m src.eval --config configs/data.yaml --mode compare \\",
        "  --baseline results/baseline_report.json \\",
        "  --candidate results/final_report.json",
    ], size=9.2, title="evaluation commands")

    rect(s, 6.55, 4.48, 6.17, 2.02, fill=WHITE, line=LINE)
    card_title(s, 6.77, 4.61, 5.7, "Artifacts and honest status", INK, 12.5)
    add_bullets(s, 6.77, 5.0, 5.75, 1.42, [
        "Outputs: results/<run>_report.json, <run>_probe_heatmap.png, "
        "comparison_summary.md/.json, listening-test template + WAV samples.",
        "Data is prepared and v1/final are trained; baseline and the test-split evaluation "
        "are still pending, so the Results tables remain TBD until real files exist.",
        "The app never invents numbers: with no reports it shows an awaiting-results state.",
    ], size=9.2, bullet_color=GREEN, spacing=3)
    notes(s, "Evaluation has two goals: check that edits still sound right and check that "
             "factors have not leaked into each other's codes. src/eval covers content "
             "WER/CER, speaker EER, style macro-F1, RT60 MAE, STOI/PESQ and linear probes "
             "for all four factors. The probe matrix trains a probe per factor, then "
             "scores every code with every probe; a good model has a strong diagonal and "
             "near-chance off-diagonal cells. Comparison mode writes a summary of "
             "baseline minus candidate. We deliberately do not populate any numbers until "
             "the baseline run and test-split eval produce real artifacts in results/. "
             "The Results tab reads those files directly.")

    # ---------------------------------------------------------------- slide 11
    s = blank(prs)
    header(s, "10 · Quality", "What is already tested and verified", 11, accent=GREEN)
    rect(s, 0.6, 1.55, 5.85, 4.95, fill=WHITE, line=LINE)
    card_title(s, 0.82, 1.7, 5.35, "Automated suite", INK)
    textbox(s, 0.82, 2.1, 2.6, 0.7,
            [{"text": "48", "size": 40, "bold": True, "color": GREEN}])
    textbox(s, 2.5, 2.2, 3.5, 0.35,
            [{"text": "tests passing", "size": 15, "bold": True, "color": INK}])
    textbox(s, 2.5, 2.55, 3.5, 0.3,
            [{"text": "pytest -q · ruff check . clean · JS syntax checked", "size": 9.2,
              "color": MUTED}])
    add_bullets(s, 0.82, 3.02, 5.35, 3.15, [
        ("Data: ", "splits, pairs, metadata and leakage-free invariants."),
        ("Model: ", "encode/decode shapes, losses, swap logic, full optimizer step on "
         "synthetic pairs with real audio.mel, checkpoint save/load."),
        ("Audio: ", "load_wav file/tuple/resample/stereo/silence, mel shape, vocoder "
         "contract."),
        ("App/API: ", "infer analyse/swap/change_room/results, HTTP handlers, payload "
         "validation, UI assets and JS hooks."),
        ("Ownership: ", "every tracked file maps to exactly one CODEOWNERS entry; "
         "generated caches ignored."),
    ], size=10.2, bullet_color=GREEN, spacing=6)

    rect(s, 6.75, 1.55, 5.97, 4.95, fill=DARK, line=DARK)
    textbox(s, 6.98, 1.72, 5.5, 0.3,
            [{"text": "RUNTIME CHECKS (REAL CODE PATHS)", "size": 9.5, "bold": True,
              "color": CODE_ACCENT}])
    checks = [
        ("Gradio launch", "app.py served HTTP 200 at 127.0.0.1:7860."),
        ("HiFi-GAN vocode", "audio.vocode returned a finite 16 kHz float32 waveform."),
        ("WavLM end-to-end", "infer.analyse and swap_clips ran with real encoder + vocoder; "
         "missing-checkpoint warning confirmed."),
        ("CLI example", "examples/analyse_clip.py produced analyse JSON, a spectrogram PNG "
         "and a swapped WAV on a synthetic clip."),
        ("Web API", "health, results, presets and base64 audio payloads exercised through "
         "the HTTP test client."),
    ]
    for i, (head, body) in enumerate(checks):
        y = 2.18 + i * 0.82
        rect(s, 6.98, y, 0.28, 0.28, fill=GREEN, radius=True)
        textbox(s, 6.98, y + 0.02, 0.28, 0.24,
                [{"text": "\u2713", "size": 11, "bold": True, "color": WHITE}],
                align=PP_ALIGN.CENTER)
        textbox(s, 7.4, y - 0.03, 5.05, 0.68,
                [[{"text": head + "  ", "size": 10.5, "bold": True, "color": WHITE},
                  {"text": body, "size": 9.6, "color": RGBColor(0xCB, 0xD5, 0xE1)}]],
                line_spacing=1.08)
    notes(s, "The repository has 48 passing tests and clean Ruff output. Tests cover the "
             "data pipeline, model and loss contracts including a full optimizer step "
             "with the real audio.mel, audio loading and mel shapes, inference functions, "
             "the HTTP JSON API, UI assets and JS hooks, and ownership. We also ran real "
             "runtime smoke checks: the Gradio app launched and returned HTTP 200, the "
             "HiFi-GAN vocoder produced finite audio, WavLM encode plus analyse/swap ran "
             "end-to-end on a synthetic clip with the untrained-head warning, and the CLI "
             "example wrote JSON, a spectrogram and a swapped WAV. These checks prove the "
             "wiring works; meaningful audio quality still depends on loading a trained "
             "checkpoint.")

    # ---------------------------------------------------------------- slide 12
    s = blank(prs)
    header(s, "11 · Status and deployment", "What works now and what is blocked on runs",
           12, accent=AMBER)
    rect(s, 0.6, 1.55, 5.9, 4.95, fill=WHITE, line=LINE)
    card_title(s, 0.82, 1.7, 5.4, "Ready in the repository", GREEN)
    add_bullets(s, 0.82, 2.12, 5.4, 4.1, [
        ("All code paths: ", "audio, model, losses, training loop, data, probes, eval, "
         "inference, Gradio, web backend/UI and CLI example."),
        ("Training configs: ", "baseline, v1 and final YAMLs plus resume/checkpoint "
         "layout; v1 and final are trained on a Colab T4."),
        ("Data preparation: ", "verified on Colab with disjoint splits and pairs "
         "(raw/processed files stay on Drive and are not committed)."),
        ("Interfaces: ", "9 UI pages, four Gradio tabs, JSON API with health/results/"
         "presets endpoints, 48 tests and docs."),
        ("Deployment plumbing: ", "web_app.py accepts --host/--port; the model resolves "
         "AWAZ_CHECKPOINT or configs/app.yaml (ckpt/latest.pt)."),
    ], size=10.2, bullet_color=GREEN, spacing=6)

    rect(s, 6.8, 1.55, 5.92, 2.95, fill=WHITE, line=LINE)
    card_title(s, 7.02, 1.7, 5.45, "Blocked on training / evaluation", RED)
    add_bullets(s, 7.02, 2.12, 5.45, 2.2, [
        ("baseline run: ", "configs/train_baseline.yaml is pending on GPU/Colab."),
        ("Test-split evaluation: ", "real reports, probe heatmaps and comparison summary "
         "have not been produced yet."),
        ("Checkpoint availability: ", "trained checkpoints live on Drive, not in git; "
         "ckpt/latest.pt is absent, so the app warns and uses untrained heads."),
        ("Room preset data: ", "data/processed/room_presets.json and RIR WAVs are not "
         "committed, so Room Changer needs them supplied on a fresh machine."),
    ], size=9.6, bullet_color=RED, spacing=4)

    rect(s, 6.8, 4.68, 5.92, 1.82, fill=DARK, line=DARK)
    textbox(s, 7.02, 4.82, 5.45, 0.3,
            [{"text": "DEPLOYMENT NOTES", "size": 9, "bold": True, "color": CODE_ACCENT}])
    add_bullets(s, 7.02, 5.18, 5.45, 1.2, [
        "First run downloads WavLM (~380 MB) + HiFi-GAN (~50 MB); cache them in images.",
        "Set AWAZ_CHECKPOINT to a copied best.pt; bind 0.0.0.0 via CLI flags or "
        "GRADIO_SERVER_NAME/GRADIO_SERVER_PORT.",
        "No Dockerfile/Spaces config or auth yet; stdlib server is demo-grade.",
    ], size=9.2, color=WHITE, bullet_color=CODE_ACCENT, spacing=3)
    notes(s, "This status slide is deliberately split between what is finished and what "
             "requires the remaining runs. Everything that does not depend on training "
             "output is implemented: all modules, model/training code, data pipeline, "
             "tests, apps and docs. What remains is the baseline GPU run, the test-split "
             "evaluation that produces real reports/heatmaps/comparison, publishing the "
             "trained checkpoints and supplying the RIR preset data on a fresh machine. "
             "For deployment, the app already runs with web_app.py --host 0.0.0.0 --port "
             "or Gradio env vars; the practical blockers are the checkpoint, room preset "
             "data, first-run model downloads and the lack of container/Spaces packaging.")

    # ---------------------------------------------------------------- slide 13
    s = blank(prs)
    header(s, "12 · Limitations and roadmap", "Known limits and next engineering steps",
           13, accent=PINK)
    limits = [
        ["Limit", "Why it matters", "Next step"],
        ["Frame-aligned content", "Speaking rate and pauses can still leak style into "
         "the content code.", "Richer temporal pooling, style-invariant augmentation and "
         "probe checks."],
        ["Synthetic speech + rooms", "25 synthetic speakers and simulated RIRs may not "
         "transfer to real recordings.", "Validate on real speech and additional RIR "
         "datasets within licence terms."],
        ["Acoustic estimates in Analyse", "Gender/style/RT60 use pitch, voicing and "
         "envelope heuristics until probes are exported.", "Save trained probe classifiers "
         "in eval and load them in src/infer.py."],
        ["Heavy inference stack", "Torch + WavLM + vocoder mean large images, first-run "
         "downloads and slower CPU inference.", "Pre-cache weights in the image, cache "
         "the model, keep clips <= 10 s."],
        ["Data licensing", "RIR-Mega is CC BY-NC 4.0; datasets/weights are not in git.",
         "Document asset sources and keep distribution non-commercial."],
    ]
    table(s, 0.6, 1.55, 8.05, 4.95, limits, [1.75, 2.85, 3.45],
          header_fill=PINK, font_size=9.6, header_size=9.8,
          row_h=[0.4, 0.9, 0.9, 0.9, 0.9, 0.9], first_col_bold=True)

    rect(s, 8.95, 1.55, 3.77, 4.95, fill=DARK, line=DARK)
    textbox(s, 9.17, 1.72, 3.35, 0.3,
            [{"text": "ROADMAP TO COMPLETE RESULTS", "size": 9, "bold": True,
              "color": CODE_ACCENT}])
    roadmap = [
        ("01", "Finish baseline", "Run configs/train_baseline.yaml on GPU."),
        ("02", "Run evaluation", "Test split for baseline, v1, final; write results/."),
        ("03", "Publish checkpoints", "Upload best.pt to HF/Drive, copy final to ckpt/latest.pt."),
        ("04", "Populate deck/UI", "Fill Results tables, heatmaps and comparison from real files."),
        ("05", "Harden deployment",
         "Add Dockerfile/Space config, bundle RIR presets, pre-cache weights."),
    ]
    for i, (num, head, body) in enumerate(roadmap):
        y = 2.2 + i * 0.82
        textbox(s, 9.17, y, 0.4, 0.3,
                [{"text": num, "size": 11, "bold": True, "color": PINK, "font": MONO}])
        textbox(s, 9.62, y - 0.02, 2.9, 0.3,
                [{"text": head, "size": 10.8, "bold": True, "color": WHITE}])
        textbox(s, 9.62, y + 0.26, 2.9, 0.45,
                [{"text": body, "size": 8.8, "color": RGBColor(0xCB, 0xD5, 0xE1)}],
                line_spacing=1.04)
    notes(s, "The main technical limits are honest ones. Content codes are frame-aligned, "
             "so timing can still carry style; the datasets are synthetic; the encoder is "
             "frozen; and Analyse currently uses acoustic estimates rather than calibrated "
             "probe classifiers. The roadmap is concrete: run baseline, evaluate all "
             "three checkpoints on the held-out test split, publish checkpoints, replace "
             "TBDs in the deck and UI with real results, and add deployment packaging "
             "such as a Dockerfile/Space config with bundled RIR presets and cached "
             "model weights.")

    # ---------------------------------------------------------------- slide 14
    s = blank(prs)
    bg(s, DARK)
    rect(s, 0.6, 0.55, 0.06, 1.05, fill=GREEN, radius=False)
    textbox(s, 0.82, 0.48, 11.5, 0.3,
            [{"text": "IN CLOSING", "size": 10.5, "bold": True, "color": CODE_ACCENT}])
    textbox(s, 0.82, 0.86, 11.6, 0.8,
            [{"text": "Split. Edit. Rebuild.", "size": 38, "bold": True, "color": WHITE}])
    textbox(s, 0.82, 1.82, 11.6, 0.4,
            [{"text": "A complete disentanglement stack, wired end-to-end and tested.",
              "size": 16, "color": RGBColor(0xCB, 0xD5, 0xE1)}])

    score = [("4", "independent codes"), ("9", "UI pages + API"),
             ("48", "tests passing"), ("5", "commands to run")]
    for i, (big, label) in enumerate(score):
        x = 0.82 + i * 2.98
        rect(s, x, 2.55, 2.72, 1.05, fill=DARK_CARD, line=DARK_LINE)
        textbox(s, x + 0.18, 2.68, 0.9, 0.55,
                [{"text": big, "size": 28, "bold": True, "color": CODE_ACCENT}])
        textbox(s, x + 1.0, 2.78, 1.58, 0.55,
                [{"text": label, "size": 10.5, "bold": True, "color": WHITE}])

    team = [
        ("Jhanvi", "Data, probes, evaluation",
         "prepare_data + splits · single-factor pairs · src/probes.py · src/eval.py"),
        ("Divyanshi", "Model, training, checkpoints",
         "WavLM + four heads + decoder · disentanglement losses · train loop + configs"),
        ("Srishti", "Audio, inference, app, web UI",
         "audio.py · infer.py · Gradio app · web_app.py + 9-page UI · examples + docs"),
    ]
    for i, (name, role, body) in enumerate(team):
        x = 0.82 + i * 3.98
        rect(s, x, 3.95, 3.72, 1.72, fill=DARK_CARD, line=DARK_LINE)
        textbox(s, x + 0.2, 4.1, 3.3, 0.32,
                [{"text": name, "size": 16, "bold": True, "color": WHITE}])
        textbox(s, x + 0.2, 4.45, 3.32, 0.28,
                [{"text": role.upper(), "size": 8.5, "bold": True, "color": CODE_ACCENT}])
        textbox(s, x + 0.2, 4.82, 3.32, 0.7,
                [{"text": body, "size": 9.7, "color": RGBColor(0xCB, 0xD5, 0xE1)}],
                line_spacing=1.12)

    rect(s, 0.82, 6.02, 11.65, 0.65, fill=RGBColor(0x1E, 0x29, 0x45), line=DARK_LINE)
    textbox(s, 1.05, 6.16, 11.2, 0.38,
            [[{"text": "Repository  ", "size": 10, "bold": True, "color": CODE_ACCENT},
              {"text": "github.com/itsdivyaXhiii11/Awaaz", "size": 10.5, "color": WHITE,
               "font": MONO},
              {"text": "     Docs  ", "size": 10, "bold": True, "color": CODE_ACCENT},
              {"text": "README · docs/ARCHITECTURE.md · docs/C_setup · examples/",
               "size": 10.5, "color": WHITE}]], anchor=MSO_ANCHOR.MIDDLE)
    notes(s, "Closing summary: Awaaz delivers a complete speech-disentanglement stack — "
             "data preparation, four-code model, disentanglement training loop, probes "
             "and evaluation, inference, Gradio app, 9-page web UI with JSON API, CLI "
             "example, tests and documentation. The immediate next milestone is "
             "finishing baseline, running test-split evaluation, publishing checkpoints "
             "and replacing pending Results placeholders with real numbers. Thank you.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    print(f"wrote {OUT} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build()

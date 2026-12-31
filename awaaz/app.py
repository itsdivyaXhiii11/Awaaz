"""Gradio app with four tabs: Analyse, Swap Lab, Room Changer, Results."""
# Owner: C
from pathlib import Path

import gradio as gr
import yaml

from src import infer  # noqa: F401
from src.infer import analyse, change_room, swap_clips


def _load_presets():
    cfg_path = Path(__file__).resolve().parent / "configs" / "app.yaml"
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        return cfg.get("room_presets", ["small room", "classroom", "hall"])
    return ["small room", "classroom", "hall"]


def _on_analyse(audio):
    try:
        info, fig = analyse(audio)
        return info["transcript"], info["gender"], info["style"], info["rt60_sec"], fig, ""
    except Exception as exc:
        return "", "", "", None, None, f"Error: {exc}"


def _on_swap(clip_a, clip_b, factor, alpha):
    try:
        out_audio, fig_before, fig_after = swap_clips(clip_a, clip_b, factor, alpha)
        return out_audio, fig_before, fig_after, ""
    except Exception as exc:
        return None, None, None, f"Error: {exc}"


def _on_room(clip, preset):
    try:
        return change_room(clip, preset), ""
    except Exception as exc:
        return None, f"Error: {exc}"


def main():
    presets = _load_presets()
    with gr.Blocks(title="Awaaz") as demo:
        gr.Markdown("# Awaaz\nSwap **speaker, style, or room** (16 kHz, mono, up to 10 s).")

        with gr.Tab("Analyse"):
            audio_in = gr.Audio(
                label="Upload or record clip",
                sources=["upload", "microphone"],
                type="filepath",
            )
            btn_a = gr.Button("Analyse")
            status_a = gr.Textbox(label="Status", interactive=False)
            with gr.Row():
                transcript = gr.Textbox(label="Transcript")
                gender = gr.Textbox(label="Gender")
                style = gr.Textbox(label="Style")
                rt60 = gr.Number(label="Estimated RT60 (s)")
            spec_a = gr.Plot(label="Spectrogram")
            btn_a.click(
                _on_analyse,
                inputs=[audio_in],
                outputs=[transcript, gender, style, rt60, spec_a, status_a],
            )

        with gr.Tab("Swap Lab"):
            with gr.Row():
                clip_a = gr.Audio(
                    label="Clip A (base)", sources=["upload", "microphone"], type="filepath"
                )
                clip_b = gr.Audio(
                    label="Clip B (source)", sources=["upload", "microphone"], type="filepath"
                )
            factor = gr.Dropdown(["speaker", "style", "room"], value="room", label="Factor from B")
            alpha = gr.Slider(0.0, 1.0, value=1.0, step=0.05, label="Interpolation")
            btn_s = gr.Button("Swap")
            status_s = gr.Textbox(label="Status", interactive=False)
            audio_out = gr.Audio(label="Rebuilt Audio", type="numpy")
            with gr.Row():
                fig_before = gr.Plot(label="Before")
                fig_after = gr.Plot(label="After")
            btn_s.click(
                _on_swap,
                inputs=[clip_a, clip_b, factor, alpha],
                outputs=[audio_out, fig_before, fig_after, status_s],
            )

        with gr.Tab("Room Changer"):
            room_clip = gr.Audio(label="Clip", sources=["upload", "microphone"], type="filepath")
            preset = gr.Dropdown(presets, value=presets[0], label="Room preset")
            btn_r = gr.Button("Apply Room")
            status_r = gr.Textbox(label="Status", interactive=False)
            room_out = gr.Audio(label="Room-Changed Audio", type="numpy")
            btn_r.click(_on_room, inputs=[room_clip, preset], outputs=[room_out, status_r])

        with gr.Tab("Results"):
            gr.Dataframe(
                headers=["Code \\ Probe", "Content", "Speaker", "Style", "Room"],
                value=[["Placeholder", "-", "-", "-", "-"]],
                interactive=False,
            )
            gr.Textbox(
                label="Known Limits",
                value="Timing carries style; dummy fallback until final weights are plugged in.",
                interactive=False,
            )

    demo.launch()


if __name__ == "__main__":
    main()
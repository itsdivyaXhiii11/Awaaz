"""Gradio app with four tabs: Analyse, Swap Lab, Room Changer, Results."""
# Owner: C
from pathlib import Path

import gradio as gr
import yaml

from src.infer import (
    analyse,
    change_room,
    list_result_runs,
    results_view,
    room_preset_details,
    room_presets,
    swap_clips,
)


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
        ckpt = info.get("checkpoint") or {}
        status = info.get("warning") or f"Checkpoint: {ckpt.get('path')}"
        return info["transcript"], info["gender"], info["style"], info["rt60_sec"], fig, status
    except Exception as exc:
        return "", "", "", None, None, f"Error: {exc}"


def _on_swap(clip_a, clip_b, factor, alpha):
    try:
        out_audio, fig_before, fig_after = swap_clips(clip_a, clip_b, factor, alpha)
        status = f"Swapped {factor} from clip B (alpha={float(alpha):.2f})."
        return out_audio, fig_before, fig_after, status
    except Exception as exc:
        return None, None, None, f"Error: {exc}"


def _on_room(clip, preset):
    try:
        out = change_room(clip, preset)
        details = room_preset_details(preset)
        status = (
            f"Applied {details['key']} (room {details['room_id']}, RT60 {details['rt60']} s)."
        )
        return out, status
    except Exception as exc:
        return None, f"Error: {exc}"


def _on_results(run):
    runs, rows, summary = results_view(run)
    chosen = run if run in runs else (runs[-1] if runs else None)
    return gr.update(choices=runs, value=chosen), rows, summary


def _results_headers():
    return ["Code \\ Probe", "Content", "Speaker", "Style", "Room"]


def main():
    presets = _load_presets() or room_presets()
    runs = list_result_runs()
    default_run = "final" if "final" in runs else (runs[-1] if runs else None)
    _, initial_rows, initial_summary = results_view(default_run)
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
            with gr.Row():
                run_dd = gr.Dropdown(
                    choices=runs, value=default_run, label="Evaluated run"
                )
                btn_res = gr.Button("Load results")
            matrix = gr.Dataframe(
                headers=_results_headers(),
                value=initial_rows,
                interactive=False,
            )
            summary = gr.Textbox(
                label="Summary and known limits",
                value=initial_summary,
                lines=10,
                interactive=False,
            )
            btn_res.click(
                _on_results,
                inputs=[run_dd],
                outputs=[run_dd, matrix, summary],
            )

    demo.launch()


if __name__ == "__main__":
    main()
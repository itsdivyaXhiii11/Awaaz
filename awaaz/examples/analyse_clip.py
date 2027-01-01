"""Command-line example: analyse a clip, or swap/room-change it, using src.infer."""
# Owner: C
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import soundfile as sf  # noqa: E402

# Allow running as `python examples/analyse_clip.py` from the awaaz/ directory.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import infer  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Analyse (and optionally edit) a speech clip.")
    parser.add_argument("clip", help="Input wav/flac/mp3 file")
    parser.add_argument("--spectrogram", help="Save the input spectrogram PNG here")
    parser.add_argument("--swap-with", help="Donor clip B for a factor swap")
    parser.add_argument(
        "--factor", default="speaker", choices=("content", "speaker", "style", "room")
    )
    parser.add_argument(
        "--alpha", type=float, default=1.0, help="Blend: 0 = clip A, 1 = donor B"
    )
    parser.add_argument(
        "--room", help="Room preset (small room / classroom / hall or UI aliases)"
    )
    parser.add_argument("--out", help="Write the swapped or room-changed wav here")
    args = parser.parse_args(argv)

    clip = Path(args.clip)
    if not clip.exists():
        parser.error(f"clip not found: {clip}")

    info, fig = infer.analyse(str(clip))
    if args.spectrogram:
        fig.savefig(args.spectrogram, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(info, indent=2))

    if args.swap_with and args.room:
        parser.error("use either --swap-with or --room, not both")
    if args.swap_with:
        donor = Path(args.swap_with)
        if not donor.exists():
            parser.error(f"donor clip not found: {donor}")
        (sr, wav), fig_before, fig_after = infer.swap_clips(
            str(clip), str(donor), args.factor, args.alpha
        )
        plt.close(fig_before)
        plt.close(fig_after)
        out_path = Path(args.out or f"{clip.stem}_swapped_{args.factor}.wav")
        sf.write(str(out_path), wav, sr)
        print(f"wrote {out_path} ({args.factor}, alpha={args.alpha})")
    elif args.room:
        sr, wav = infer.change_room(str(clip), args.room)
        details = infer.room_preset_details(args.room)
        out_path = Path(args.out or f"{clip.stem}_{details['key']}.wav")
        sf.write(str(out_path), wav, sr)
        print(f"wrote {out_path} ({details['key']}, RT60 {details['rt60']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

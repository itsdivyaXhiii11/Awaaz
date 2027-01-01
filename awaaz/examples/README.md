# Examples (Owner: C)

Small command-line recipes that use the same code paths as the app and web UI.

```bash
# from awaaz/, with requirements/app.txt installed
python examples/analyse_clip.py clip.wav
python examples/analyse_clip.py clip.wav --spectrogram spectrogram.png
python examples/analyse_clip.py base.wav --swap-with donor.wav --factor speaker --alpha 0.5 --out swapped.wav
python examples/analyse_clip.py dry.wav --room hall --out hall.wav
```

`analyse_clip.py` prints the Analyse output as JSON (transcript, gender, style, RT60,
warning when no trained checkpoint is found) and optionally saves the spectrogram or a
processed wav. Swap and room use the same `src.infer.swap_clips` and
`src.infer.change_room` functions as the Gradio app and `web_app.py`.

## Web API

Start the web UI backend with `python web_app.py` (default `http://127.0.0.1:7861`) and
call it with JSON (base64 audio). `GET /api/health` checks the backend:

```bash
curl -s http://127.0.0.1:7861/api/health
```

POST endpoints take a JSON object:

- `POST /api/analyse`: `{"audio_b64": "...", "filename": "clip.wav"}`
- `POST /api/swap`: `{"audio_a_b64": "...", "audio_b_b64": "...", "factor": "speaker", "alpha": 0.5}`
- `POST /api/room`: `{"audio_b64": "...", "preset": "hall"}`

`GET /api/results` returns the reports and comparison from `results/`; `GET /api/presets`
lists the room presets. Request bodies are limited to 25 MB. A minimal Python client:

```python
import base64
import json
import urllib.request

wav = base64.b64encode(open("clip.wav", "rb").read()).decode()
req = urllib.request.Request(
    "http://127.0.0.1:7861/api/analyse",
    data=json.dumps({"audio_b64": wav, "filename": "clip.wav"}).encode(),
    headers={"Content-Type": "application/json"},
)
print(json.loads(urllib.request.urlopen(req).read()))
```

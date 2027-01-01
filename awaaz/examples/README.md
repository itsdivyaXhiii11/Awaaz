# Example Audio Clips (Owner: C)

Place short **16 kHz, mono, up to 10 s** `.wav` clips here for quick UI and pipeline testing. (`.wav` files are ignored by `.gitignore` so large binaries are not committed.)

## Generate two quick local test clips

From inside `awaaz/` with `.venv` active:

```powershell
python -c "import numpy as np, soundfile as sf; t=np.linspace(0,2,32000,endpoint=False); sf.write('examples/sample_tone_16k.wav', (0.2*np.sin(2*np.pi*440*t)).astype('float32'), 16000); sf.write('examples/sample_alt_16k.wav', (0.2*np.sin(2*np.pi*220*t)).astype('float32'), 16000)"
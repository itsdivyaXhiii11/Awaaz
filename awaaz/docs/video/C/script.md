# Member C Video Script — Audio, App and Demo (45 s)
<!-- Owner: C -->

**Target duration:** ~45 seconds (~105–115 words at natural speaking pace)

**[0:00–0:15] Show: Slide 3 — product and architecture overview**
> "Awaaz turns a 16 kHz clip into four separate codes — content, speaker, style and room. A frozen WavLM encoder splits the audio, a small decoder rebuilds the mel-spectrogram, and a pretrained HiFi-GAN vocoder turns it back into speech."

**[0:15–0:32] Show: Gradio app — Analyse, Swap Lab, Room Changer (after training, with a real checkpoint)**
> "In the app, Analyse shows the transcript, voice and style estimates, RT60 and a spectrogram. Swap Lab takes speaker, style or room from a second clip and blends it in with an alpha slider. Room Changer re-records a dry clip through a held-out room impulse response — small room, classroom or hall."

**[0:32–0:45] Show: Slide 9 — web UI pages and Results tab**
> "The same backend powers a nine-page web UI with a JSON API, and the Results tab reads the real evaluation report. Without a trained checkpoint the app warns and uses untrained heads; the audio, swap and room paths are already wired and tested."

# Member B Video Script — Model and Training (40 s)
<!-- Owner: B -->

**Target duration:** ~40 seconds (~95–105 words at natural speaking pace)

**[0:00–0:15] Show: Slide 5 — model block diagram**
> "Awaaz encodes a 16 kHz clip with a frozen WavLM encoder, then splits it into four codes: frame-aligned content for CTC, and three vectors for speaker, style and room. A small convolutional decoder rebuilds the mel-spectrogram from those four codes, and HiFi-GAN turns it back into audio."

**[0:15–0:30] Show: Slide 6 — objective table and gradient-reversal probe diagram**
> "Training uses single-factor pairs. Mel reconstruction, CTC and consistency between shared codes teach each head its own factor. Then two ramped penalties — adversarial probes through a gradient-reversal layer, and a cross-covariance penalty across the batch — push each code to hide the other three factors."

**[0:30–0:40] Show: training status / test run**
> "The training loop, checkpointing and 22 model tests are merged and pass. Full training runs are next, on the real paired data and a GPU."

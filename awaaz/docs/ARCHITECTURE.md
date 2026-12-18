# Architecture
<!-- Owner: B -->

## Pipeline

```mermaid
flowchart LR
  A[Audio 16 kHz] --> W[Frozen WavLM]
  W --> C[Content head, CTC]
  W --> S[Speaker head]
  W --> T[Style head]
  W --> R[Room head]
  C --> D[Mel decoder]
  S --> D
  T --> D
  R --> D
  D --> V[Pretrained HiFi-GAN]
  V --> O[Audio out]
```

## Codes

| Code | Form | Head |
|---|---|---|
| Content | One character per frame | Linear layer with CTC loss |
| Speaker | Vector | Attentive pooling |
| Style | Vector | Attentive pooling |
| Room | Vector | Attentive pooling |

## Training

Add the loss terms, weights and schedule here.

## Evaluation

Add the metrics and probe design here.

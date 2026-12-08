# Perfume tracker

English | [Українська](README.uk.md)

Finds perfume bottles in a video, draws a box around each one and keeps the box on the bottle as it moves. The original audio is preserved. Perfume names are not recognised: there is a single class, `perfume`.

<p align="center">
  <img src="docs/demo.gif" alt="Original | result" width="420">
</p>

```
input.mp4 ──▶ detect_perfume.py ──▶ out/output.mp4
                    ▲
            models/perfume.pt  ◀── train.py ◀── build_dataset.py ◀── label_with_gemini.py ◀── videos / photos
```

## Results on the demo video

|                           |                                                                                             |
| ------------------------- | ------------------------------------------------------------------------------------------- |
| Video                     | 20 s, 1080×1920, 59.94 fps, 1207 frames, two bottles (Rabanne 1 Million, Marc Jacobs Daisy) |
| Frames with a box         | 960 of 1207 (80%)                                                                           |
| When the box is on screen | 0.47–9.51 s and 12.63–19.60 s: exactly while a bottle is in frame                           |
| Speed                     | 17 fps on a MacBook Air M1, 67 s for the whole video                                        |
| Model validation          | precision 0.89, recall 1.00, mAP50 0.995 (12 held-out frames from the same video)           |

## Usage

```bash
brew install ffmpeg
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python detect_perfume.py input.mp4 -o out/output.mp4            # the trained model is already in models/
python detect_perfume.py input.mp4 -o out/output.mp4 --label    # adds a "perfume 0.87" label above the box
```

Side-by-side "original | result" video:

```bash
ffmpeg -i input.mp4 -i out/output.mp4 -filter_complex "[0:v]scale=-2:960[a];[1:v]scale=-2:960[b];[a][b]hstack" -c:v libx264 -crf 22 -an out/compare.mp4
```

## Retraining the model (or training on new videos)

```bash
export GEMINI_API_KEY=...                                   # https://aistudio.google.com/apikey
python label_with_gemini.py input.mp4 -o raw/demo --fps 3   # Gemini draws boxes around bottles on the frames
python build_dataset.py raw/demo -o dataset                 # dataset in YOLO format
python train.py                                             # YOLO11n, 60 epochs, Mac GPU (mps)
```

After the first command, check `raw/demo/previews/`: it holds every frame with the boxes Gemini drew. A wrong box can be fixed or deleted in `raw/demo/labels/`. More videos, or perfume photos from the web, are labelled the same way into a separate folder and added in `build_dataset.py`.

## How we got here

1. **The task.** Draw a box around a bottle when it appears, follow it, keep the audio. ffmpeg assembles the video; the boxes were supposed to come from an off-the-shelf computer vision model.
2. **Stock YOLO11, COCO class `bottle`.** The pipeline (ByteTrack tracking, smoothing, ffmpeg) worked right away, but detection did not: the model saw 1 Million as a `cell phone` (0.86) and Daisy as a `bottle` with 0.06–0.08 confidence. The box flickered or never appeared.
3. **A model with a dedicated `Perfume` class (Open Images, 600 classes).** Same problem: 1 Million came out as `Mobile phone` (0.89), Daisy as `Flower` (0.40).
4. **Text prompt `"perfume bottle"`.** YOLOE in three variants with several phrasings: 1 Million not found, Daisy 0.06–0.29. YOLO-World: 0 of 1207 frames, and 5 times slower.
5. **Visual prompt (draw a box around the bottle with the mouse on one frame).** Worked on a synthetic test (0.89–1.00), failed on the real video (0.11–0.20). It is also manual work for every bottle.
6. **Conclusion.** Small models don't know designer bottles shaped like a gold bar or a flower. A large multimodal model (Gemini) does, but it is slow and paid per frame. So Gemini labels the frames once, and a small YOLO11n learns from those labels (knowledge distillation). About 60 labelled frames, training on an M1, and the model runs locally, fast and for free.
7. **Polishing.** A cut detector (the box doesn't "jump" into a new scene), adaptive smoothing (the box doesn't shake, but doesn't lag when the bottle moves or comes closer), and holding the box for a few frames with inertia when detection is briefly lost. Found and fixed a bug: the model was trained on one frame size and run on another, so the box cropped the bottle.

## Limitations

- The model is trained on frames from a single video: two bottles, one background, one lighting setup. On that video it works reliably. These numbers don't show how it handles other settings or other perfumes.
- To extend it: label a few more videos (other rooms, lighting, bottles) and photos of popular perfumes, then retrain with the same commands. With three or more sources, `build_dataset.py` holds out whole videos for validation, so the metrics then reflect performance on unseen videos.
- Labelling with Gemini needs an API key. The model in `models/` works without one.

## Files

| File                   | What it does                                                                                            |
| ---------------------- | ------------------------------------------------------------------------------------------------------- |
| `detect_perfume.py`    | video → boxes, tracking, smoothing, cut detection → mp4 with the original audio                         |
| `label_with_gemini.py` | video or photos → frames → Gemini boxes in YOLO format + contact sheets for review                      |
| `build_dataset.py`     | labelled frames → dataset with a train/val split (optionally + `Perfume` class photos from Open Images) |
| `train.py`             | trains YOLO11n → `models/perfume.pt`                                                                    |
| `models/perfume.pt`    | the trained model                                                                                       |

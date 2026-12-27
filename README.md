# Love Portrait

Turns any photo into a portrait written in "I love you" in 63 languages, and films it as a 20 second vertical reel.

**Try it: https://pushpendra20-byte.github.io/love-portrait/**

Everything happens in the browser. The photo is never uploaded: there is no server, and the page's security policy forbids it to talk to any other site.

## How it works

| File | What it does |
| --- | --- |
| `app.js` | The page: choosing a photo, settings, saving |
| `brain.js` | A worker that finds the face, separates the person from the background, evens out the light and places thousands of words along the lines of the face |
| `film.js` | Draws the reel with WebGL 2, plus the code window and captions |
| `save.js` | Encodes the reel as MP4 with WebCodecs; older browsers record it in real time instead |
| `fetch.js` | Downloads that survive a shaky connection and are kept for the next visit |
| `models/words.png` | Every phrase, drawn once, so that all scripts look right on every phone |

There is no build step. To run it locally, serve the folder with any web server, for example `python -m http.server`.

## Built with

- [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) (MIT)
- [mp4-muxer](https://github.com/Vanilagy/mp4-muxer) (MIT)
- [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) face detection (MIT)
- [MediaPipe Selfie Segmentation](https://ai.google.dev/edge/mediapipe/solutions/vision/image_segmenter) (Apache 2.0), [ONNX version](https://huggingface.co/onnx-community/mediapipe_selfie_segmentation)

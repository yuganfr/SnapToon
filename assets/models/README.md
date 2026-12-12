# assets/models/

Model files are excluded from version control (`.gitignore`).

## Required model

| File | Size | Style |
|---|---|---|
| `animegan_face_paint.onnx` | ~8 MB | Anime (AI) effect |

## Download

```powershell
Invoke-WebRequest `
  -Uri "https://huggingface.co/akhaliq/AnimeGANv2-ONNX/resolve/main/face_paint_512_v2_0.onnx" `
  -OutFile "assets\models\animegan_face_paint.onnx"
```

The application runs fine without it — pressing **E** to reach the `anime` effect
will fall back to watercolour and log a warning until the file is present.

# paddleocr-rust-onnx-service

Rust HTTP service for PP-OCRv5 server models converted to ONNX.

## Prepare models

The script expects the downloaded Paddle inference tar files at:

- `C:\迅雷下载\PP-OCRv5_server_det_infer.tar`
- `C:\迅雷下载\PP-OCRv5_server_rec_infer.tar`

Run:

```powershell
.\scripts\prepare_models.ps1
```

On Windows the script defaults to downloading the already-converted server ONNX
models from ModelScope:

- `Liyulingyue/PP-OCRv5_server_det-ONNX`
- `Liyulingyue/PP-OCRv5_server_rec-ONNX`

To force local Paddle-to-ONNX conversion instead:

```powershell
.\scripts\prepare_models.ps1 -ConvertLocalPaddle
```

Expected output:

```text
models\onnx\PP-OCRv5_server_det\inference.onnx
models\onnx\PP-OCRv5_server_det\inference.yml
models\onnx\PP-OCRv5_server_rec\inference.onnx
models\onnx\PP-OCRv5_server_rec\inference.yml
```

Local conversion is kept as an option, but on this Windows machine Paddle's
`paddle2onnx==2.1.0` wheel fails to load `paddle2onnx_cpp2py_export`. The
ModelScope route produces the same expected `inference.onnx` + `inference.yml`
layout and is the recommended path here.

## Run

```powershell
cargo run -- --host 127.0.0.1 --port 8088
```

Use DirectML on Windows GPU hardware:

```powershell
cargo run --release -- --host 127.0.0.1 --port 8088 --execution-provider directml
```

To validate with the official mobile ONNX models downloaded under `models\onnx`:

```powershell
cargo run -- --host 127.0.0.1 --port 8088 `
  --det-model-dir models\onnx\PP-OCRv5_mobile_det `
  --rec-model-dir models\onnx\PP-OCRv5_mobile_rec
```

Health check:

```powershell
curl.exe http://127.0.0.1:8088/healthz
```

OCR request:

```powershell
$b64 = [Convert]::ToBase64String([IO.File]::ReadAllBytes("sample.png"))
Invoke-RestMethod http://127.0.0.1:8088/v1/ocr `
  -Method Post `
  -ContentType "application/json" `
  -Body (@{ image_base64 = $b64 } | ConvertTo-Json)
```

## Notes

This first implementation is dependency-light on Windows: it uses `image`/pure Rust geometry instead of OpenCV. The detection postprocess is compatible enough for service validation but is rectangular connected-component based, not a byte-for-byte clone of PaddleOCR's DB polygon postprocess.

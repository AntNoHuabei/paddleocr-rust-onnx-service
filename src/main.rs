mod ocr;

use std::{
    net::{IpAddr, SocketAddr},
    path::PathBuf,
    sync::{Arc, Mutex},
    time::Instant,
};

use anyhow::Context;
use axum::{
    Json, Router,
    extract::DefaultBodyLimit,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use base64::{Engine as _, engine::general_purpose};
use clap::Parser;
use image::ImageReader;
use ocr::{OcrEngine, OcrLine};
use serde::{Deserialize, Serialize};
use tracing::{error, info};

#[derive(Parser, Debug)]
#[command(version, about = "PP-OCRv5 ONNX HTTP service")]
struct Args {
    #[arg(long, default_value = "127.0.0.1")]
    host: IpAddr,

    #[arg(long, default_value_t = 8088)]
    port: u16,

    #[arg(long, default_value = "models/onnx/PP-OCRv5_server_det")]
    det_model_dir: PathBuf,

    #[arg(long, default_value = "models/onnx/PP-OCRv5_server_rec")]
    rec_model_dir: PathBuf,
}

#[derive(Clone)]
struct AppState {
    engine: Arc<Mutex<OcrEngine>>,
}

#[derive(Serialize)]
struct HealthResponse {
    ok: bool,
    det_model: String,
    rec_model: String,
}

#[derive(Deserialize)]
struct OcrRequest {
    image_base64: String,
}

#[derive(Serialize)]
struct OcrResponse {
    text: String,
    lines: Vec<OcrLine>,
    image_width: u32,
    image_height: u32,
    elapsed_ms: u128,
}

#[derive(Serialize)]
struct ErrorResponse {
    error: String,
}

struct ApiError {
    status: StatusCode,
    message: String,
}

impl ApiError {
    fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
        }
    }

    fn internal(err: anyhow::Error) -> Self {
        error!("{err:?}");
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: err.to_string(),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (
            self.status,
            Json(ErrorResponse {
                error: self.message,
            }),
        )
            .into_response()
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt::init();

    let args = Args::parse();
    let engine = OcrEngine::new(&args.det_model_dir, &args.rec_model_dir)
        .with_context(|| "failed to initialize OCR engine")?;
    let model_names = engine.model_names();
    let state = AppState {
        engine: Arc::new(Mutex::new(engine)),
    };

    let app = Router::new()
        .route("/healthz", get(move || healthz(model_names)))
        .route("/v1/ocr", post(ocr))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .with_state(state);

    let addr = SocketAddr::new(args.host, args.port);
    let listener = tokio::net::TcpListener::bind(addr).await?;
    info!("listening on http://{addr}");
    axum::serve(listener, app).await?;
    Ok(())
}

async fn healthz(model_names: (String, String)) -> Json<HealthResponse> {
    Json(HealthResponse {
        ok: true,
        det_model: model_names.0,
        rec_model: model_names.1,
    })
}

async fn ocr(
    State(state): State<AppState>,
    Json(req): Json<OcrRequest>,
) -> Result<Json<OcrResponse>, ApiError> {
    let started = Instant::now();
    let image_bytes = decode_base64_image(&req.image_base64)?;
    let reader = ImageReader::new(std::io::Cursor::new(image_bytes))
        .with_guessed_format()
        .map_err(|err| ApiError::bad_request(format!("failed to detect image format: {err}")))?;
    let image = reader
        .decode()
        .map_err(|err| ApiError::bad_request(format!("failed to decode image: {err}")))?
        .to_rgb8();
    let (image_width, image_height) = image.dimensions();

    let mut engine = state
        .engine
        .lock()
        .map_err(|_| ApiError::internal(anyhow::anyhow!("OCR engine mutex poisoned")))?;
    let lines = engine.predict(&image).map_err(ApiError::internal)?;
    let text = lines
        .iter()
        .map(|line| line.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");

    Ok(Json(OcrResponse {
        text,
        lines,
        image_width,
        image_height,
        elapsed_ms: started.elapsed().as_millis(),
    }))
}

fn decode_base64_image(input: &str) -> Result<Vec<u8>, ApiError> {
    let payload = input
        .split_once(',')
        .map(|(_, data)| data)
        .unwrap_or(input)
        .trim();
    general_purpose::STANDARD
        .decode(payload)
        .map_err(|err| ApiError::bad_request(format!("invalid image_base64: {err}")))
}

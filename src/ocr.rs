use std::{
    cmp::Ordering,
    collections::VecDeque,
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, bail};
use image::{
    GrayImage, ImageBuffer, Luma, Rgb, RgbImage,
    imageops::{FilterType, resize},
};
use ndarray::Array4;
use ort::{
    ep,
    session::Session,
    value::{TensorRef, TensorValueType},
};
use serde::Serialize;
use serde_yaml::Value;
use walkdir::WalkDir;

type Point = [f32; 2];

#[derive(Debug, Clone, Serialize)]
pub struct OcrLine {
    pub text: String,
    pub score: f32,
    pub box_points: [Point; 4],
}

#[derive(Debug, Clone)]
struct DetConfig {
    model_name: String,
    resize_long: u32,
    limit_type: LimitType,
    max_side_limit: u32,
    mean: [f32; 3],
    std: [f32; 3],
    scale: f32,
    thresh: f32,
    box_thresh: f32,
    unclip_ratio: f32,
}

#[derive(Debug, Clone)]
struct RecConfig {
    model_name: String,
    image_shape: [usize; 3],
    char_dict: Vec<String>,
}

#[derive(Debug, Clone, Copy)]
enum LimitType {
    Min,
    Max,
}

#[derive(Debug, Clone)]
struct DetBox {
    points: [Point; 4],
    score: f32,
}

pub struct OcrEngine {
    det_session: Session,
    rec_session: Session,
    det_input_name: String,
    rec_input_name: String,
    det_config: DetConfig,
    rec_config: RecConfig,
    execution_provider: ExecutionProvider,
}

impl OcrEngine {
    pub fn new_with_execution_provider(
        det_model_dir: &Path,
        rec_model_dir: &Path,
        execution_provider: ExecutionProvider,
    ) -> anyhow::Result<Self> {
        let det_model = model_file(det_model_dir, "inference.onnx")?;
        let rec_model = model_file(rec_model_dir, "inference.onnx")?;
        let det_config = parse_det_config(&read_config(det_model_dir)?)?;
        let rec_config = parse_rec_config(&read_config(rec_model_dir)?)?;

        let det_session = session_builder(execution_provider)?.commit_from_file(&det_model)?;
        let rec_session = session_builder(execution_provider)?.commit_from_file(&rec_model)?;
        let det_input_name = first_input_name(&det_session)?;
        let rec_input_name = first_input_name(&rec_session)?;

        Ok(Self {
            det_session,
            rec_session,
            det_input_name,
            rec_input_name,
            det_config,
            rec_config,
            execution_provider,
        })
    }

    pub fn model_names(&self) -> (String, String) {
        (
            self.det_config.model_name.clone(),
            self.rec_config.model_name.clone(),
        )
    }

    pub fn execution_provider(&self) -> ExecutionProvider {
        self.execution_provider
    }

    pub fn predict(&mut self, image: &RgbImage) -> anyhow::Result<Vec<OcrLine>> {
        let mut boxes = self.detect(image)?;
        sort_boxes(&mut boxes);

        let mut lines = Vec::new();
        for det_box in boxes {
            let crop = crop_by_box(image, &det_box.points);
            let rec = self.recognize(&crop)?;
            if !rec.text.is_empty() {
                lines.push(OcrLine {
                    text: rec.text,
                    score: rec.score * det_box.score,
                    box_points: det_box.points,
                });
            }
        }
        Ok(lines)
    }

    fn detect(&mut self, image: &RgbImage) -> anyhow::Result<Vec<DetBox>> {
        let prep = preprocess_det(image, &self.det_config);
        let tensor = TensorRef::from_array_view(&prep.input)?;
        let outputs = self.det_session.run(ort::inputs! {
            self.det_input_name.as_str() => tensor
        })?;
        let output = &outputs[0];
        let tensor = output.downcast_ref::<TensorValueType<f32>>()?;
        let (shape, data) = tensor.extract_tensor();
        postprocess_det(data, shape, &prep, &self.det_config)
    }

    fn recognize(&mut self, image: &RgbImage) -> anyhow::Result<RecResult> {
        let input = preprocess_rec(image, &self.rec_config)?;
        let tensor = TensorRef::from_array_view(&input)?;
        let outputs = self.rec_session.run(ort::inputs! {
            self.rec_input_name.as_str() => tensor
        })?;
        let output = &outputs[0];
        let tensor = output.downcast_ref::<TensorValueType<f32>>()?;
        let (shape, data) = tensor.extract_tensor();
        decode_ctc(data, shape, &self.rec_config.char_dict)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionProvider {
    Cpu,
    DirectML,
}

impl ExecutionProvider {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::DirectML => "directml",
        }
    }
}

fn session_builder(
    execution_provider: ExecutionProvider,
) -> anyhow::Result<ort::session::builder::SessionBuilder> {
    let builder = Session::builder()?;
    match execution_provider {
        ExecutionProvider::Cpu => Ok(builder),
        ExecutionProvider::DirectML => builder
            .with_execution_providers([ep::DirectML::default().build()])
            .map_err(|err| anyhow::anyhow!("{err}")),
    }
}

struct DetPrep {
    input: Array4<f32>,
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    ratio_w: f32,
    ratio_h: f32,
}

struct RecResult {
    text: String,
    score: f32,
}

fn model_file(model_dir: &Path, name: &str) -> anyhow::Result<PathBuf> {
    let path = model_dir.join(name);
    if path.is_file() {
        return Ok(path);
    }
    for entry in WalkDir::new(model_dir)
        .max_depth(3)
        .into_iter()
        .filter_map(Result::ok)
    {
        if entry.file_type().is_file() && entry.file_name() == name {
            return Ok(entry.path().to_path_buf());
        }
    }
    bail!("missing {} under {}", name, model_dir.display())
}

fn config_file_for_model(model_dir: &Path) -> anyhow::Result<PathBuf> {
    let path = model_dir.join("inference.yml");
    if path.is_file() {
        return Ok(path);
    }
    for entry in WalkDir::new(model_dir)
        .max_depth(3)
        .into_iter()
        .filter_map(Result::ok)
    {
        if entry.file_type().is_file() && entry.file_name() == "inference.yml" {
            return Ok(entry.path().to_path_buf());
        }
    }
    bail!("missing inference.yml under {}", model_dir.display())
}

fn read_config(model_dir: &Path) -> anyhow::Result<String> {
    fs::read_to_string(config_file_for_model(model_dir)?)
        .with_context(|| format!("failed to read inference.yml in {}", model_dir.display()))
}

fn first_input_name(session: &Session) -> anyhow::Result<String> {
    session
        .inputs()
        .first()
        .map(|input| input.name().to_string())
        .context("ONNX model has no inputs")
}

fn parse_det_config(text: &str) -> anyhow::Result<DetConfig> {
    let yaml: Value = serde_yaml::from_str(text)?;
    let model_name = string_at(&yaml, &["Global", "model_name"])
        .or_else(|| string_at(&yaml, &["model_name"]))
        .unwrap_or_else(|| "unknown-det".to_string());
    let resize = transform_op(&yaml, "DetResizeForTest");
    let normalize = transform_op(&yaml, "NormalizeImage");
    let post = yaml.get("PostProcess").unwrap_or(&Value::Null);

    Ok(DetConfig {
        model_name,
        resize_long: u32_at(resize, &["resize_long"]).unwrap_or(960),
        limit_type: match string_at(resize, &["limit_type"]).as_deref() {
            Some("min") | Some("MIN") => LimitType::Min,
            _ => LimitType::Max,
        },
        max_side_limit: u32_at(resize, &["max_side_limit"]).unwrap_or(4000),
        mean: array3_at(normalize, &["mean"]).unwrap_or([0.485, 0.456, 0.406]),
        std: array3_at(normalize, &["std"]).unwrap_or([0.229, 0.224, 0.225]),
        scale: scale_at(normalize, &["scale"]).unwrap_or(1.0 / 255.0),
        thresh: f32_at(post, &["thresh"]).unwrap_or(0.3),
        box_thresh: f32_at(post, &["box_thresh"]).unwrap_or(0.6),
        unclip_ratio: f32_at(post, &["unclip_ratio"]).unwrap_or(2.0),
    })
}

fn parse_rec_config(text: &str) -> anyhow::Result<RecConfig> {
    let yaml: Value = serde_yaml::from_str(text)?;
    let model_name = string_at(&yaml, &["Global", "model_name"])
        .or_else(|| string_at(&yaml, &["model_name"]))
        .unwrap_or_else(|| "unknown-rec".to_string());
    let resize = transform_op(&yaml, "RecResizeImg");
    let image_shape = usize_array3_at(resize, &["image_shape"])
        .context("RecResizeImg.image_shape is required in rec inference.yml")?;
    let post = yaml.get("PostProcess").unwrap_or(&Value::Null);
    let mut char_dict = string_array_at(post, &["character_dict"]).unwrap_or_else(|| {
        "0123456789abcdefghijklmnopqrstuvwxyz"
            .chars()
            .map(|c| c.to_string())
            .collect()
    });
    char_dict.push(" ".to_string());

    Ok(RecConfig {
        model_name,
        image_shape,
        char_dict,
    })
}

fn transform_op<'a>(yaml: &'a Value, name: &str) -> &'a Value {
    yaml.get("PreProcess")
        .and_then(|v| v.get("transform_ops"))
        .and_then(Value::as_sequence)
        .and_then(|ops| {
            ops.iter().find_map(|op| {
                op.as_mapping()
                    .and_then(|m| m.get(Value::String(name.to_string())))
            })
        })
        .unwrap_or(&Value::Null)
}

fn preprocess_det(image: &RgbImage, config: &DetConfig) -> DetPrep {
    let src_w = image.width();
    let src_h = image.height();
    let (mut resize_h, mut resize_w) = resize_for_det(src_h, src_w, config);
    resize_h = resize_h.max(32);
    resize_w = resize_w.max(32);
    let resized = resize(image, resize_w, resize_h, FilterType::Triangle);
    let mut input = Array4::<f32>::zeros((1, 3, resize_h as usize, resize_w as usize));

    for (x, y, pixel) in resized.enumerate_pixels() {
        for c in 0..3 {
            let v = pixel.0[c] as f32 * config.scale;
            input[[0, c, y as usize, x as usize]] = (v - config.mean[c]) / config.std[c];
        }
    }

    DetPrep {
        input,
        src_w,
        src_h,
        dst_w: resize_w,
        dst_h: resize_h,
        ratio_w: resize_w as f32 / src_w.max(1) as f32,
        ratio_h: resize_h as f32 / src_h.max(1) as f32,
    }
}

fn resize_for_det(src_h: u32, src_w: u32, config: &DetConfig) -> (u32, u32) {
    let long_side = src_h.max(src_w).max(1) as f32;
    let short_side = src_h.min(src_w).max(1) as f32;
    let target = match config.limit_type {
        LimitType::Max => {
            if long_side > config.resize_long as f32 {
                config.resize_long as f32 / long_side
            } else {
                1.0
            }
        }
        LimitType::Min => {
            if short_side < config.resize_long as f32 {
                config.resize_long as f32 / short_side
            } else {
                1.0
            }
        }
    };
    let max_scale = config.max_side_limit as f32 / long_side;
    let scale = target.min(max_scale).max(0.01);
    let h = round_to_multiple((src_h as f32 * scale).round() as u32, 32);
    let w = round_to_multiple((src_w as f32 * scale).round() as u32, 32);
    (h, w)
}

fn round_to_multiple(v: u32, multiple: u32) -> u32 {
    ((v + multiple - 1) / multiple) * multiple
}

fn postprocess_det(
    data: &[f32],
    shape: &[i64],
    prep: &DetPrep,
    config: &DetConfig,
) -> anyhow::Result<Vec<DetBox>> {
    let (h, w, offset) = match shape {
        [_, _, h, w] => (*h as usize, *w as usize, 0),
        [_, h, w] => (*h as usize, *w as usize, 0),
        [h, w] => (*h as usize, *w as usize, 0),
        other => bail!("unsupported det output shape: {other:?}"),
    };
    if data.len() < offset + h * w {
        bail!("det output is smaller than its shape");
    }
    let mut mask = vec![false; h * w];
    for y in 0..h {
        for x in 0..w {
            mask[y * w + x] = data[offset + y * w + x] > config.thresh;
        }
    }

    let mut visited = vec![false; h * w];
    let mut boxes = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if !mask[idx] || visited[idx] {
                continue;
            }
            if let Some(det_box) =
                collect_component(x, y, w, h, &mask, &mut visited, data, prep, config)
            {
                boxes.push(det_box);
            }
        }
    }
    Ok(boxes)
}

fn collect_component(
    start_x: usize,
    start_y: usize,
    w: usize,
    h: usize,
    mask: &[bool],
    visited: &mut [bool],
    scores: &[f32],
    prep: &DetPrep,
    config: &DetConfig,
) -> Option<DetBox> {
    let mut queue = VecDeque::new();
    queue.push_back((start_x, start_y));
    visited[start_y * w + start_x] = true;
    let (mut min_x, mut max_x) = (start_x, start_x);
    let (mut min_y, mut max_y) = (start_y, start_y);
    let (mut sum, mut count) = (0.0f32, 0usize);

    while let Some((x, y)) = queue.pop_front() {
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
        sum += scores[y * w + x];
        count += 1;

        let neighbors = [
            (x.wrapping_sub(1), y, x > 0),
            (x + 1, y, x + 1 < w),
            (x, y.wrapping_sub(1), y > 0),
            (x, y + 1, y + 1 < h),
        ];
        for (nx, ny, valid) in neighbors {
            if !valid {
                continue;
            }
            let idx = ny * w + nx;
            if mask[idx] && !visited[idx] {
                visited[idx] = true;
                queue.push_back((nx, ny));
            }
        }
    }

    if count < 9 {
        return None;
    }
    let score = sum / count as f32;
    if score < config.box_thresh {
        return None;
    }

    let bw = (max_x - min_x + 1) as f32;
    let bh = (max_y - min_y + 1) as f32;
    if bw < 3.0 || bh < 3.0 {
        return None;
    }
    let pad = (bw.min(bh) * (config.unclip_ratio - 1.0).max(0.0) * 0.5).min(20.0);
    let x0 = (min_x as f32 - pad).max(0.0);
    let y0 = (min_y as f32 - pad).max(0.0);
    let x1 = (max_x as f32 + pad).min(prep.dst_w.saturating_sub(1) as f32);
    let y1 = (max_y as f32 + pad).min(prep.dst_h.saturating_sub(1) as f32);
    let points = [
        [x0 / prep.ratio_w, y0 / prep.ratio_h],
        [x1 / prep.ratio_w, y0 / prep.ratio_h],
        [x1 / prep.ratio_w, y1 / prep.ratio_h],
        [x0 / prep.ratio_w, y1 / prep.ratio_h],
    ]
    .map(|[x, y]| {
        [
            x.clamp(0.0, prep.src_w as f32),
            y.clamp(0.0, prep.src_h as f32),
        ]
    });

    Some(DetBox { points, score })
}

fn crop_by_box(image: &RgbImage, points: &[Point; 4]) -> RgbImage {
    let width_top = distance(points[0], points[1]);
    let width_bottom = distance(points[3], points[2]);
    let height_left = distance(points[0], points[3]);
    let height_right = distance(points[1], points[2]);
    let crop_w = width_top.max(width_bottom).round().max(1.0) as u32;
    let crop_h = height_left.max(height_right).round().max(1.0) as u32;

    let mut out = RgbImage::new(crop_w, crop_h);
    for y in 0..crop_h {
        for x in 0..crop_w {
            let u = if crop_w <= 1 {
                0.0
            } else {
                x as f32 / (crop_w - 1) as f32
            };
            let v = if crop_h <= 1 {
                0.0
            } else {
                y as f32 / (crop_h - 1) as f32
            };
            let sx = (1.0 - u) * (1.0 - v) * points[0][0]
                + u * (1.0 - v) * points[1][0]
                + u * v * points[2][0]
                + (1.0 - u) * v * points[3][0];
            let sy = (1.0 - u) * (1.0 - v) * points[0][1]
                + u * (1.0 - v) * points[1][1]
                + u * v * points[2][1]
                + (1.0 - u) * v * points[3][1];
            out.put_pixel(x, y, sample_bilinear(image, sx, sy));
        }
    }

    if out.height() as f32 / out.width().max(1) as f32 >= 1.5 {
        rotate_90_ccw(&out)
    } else {
        out
    }
}

fn preprocess_rec(image: &RgbImage, config: &RecConfig) -> anyhow::Result<Array4<f32>> {
    let [channels, target_h, base_w] = config.image_shape;
    if channels != 3 {
        bail!("unexpected rec channels: {channels}");
    }
    let ratio = image.width() as f32 / image.height().max(1) as f32;
    let max_wh_ratio = (base_w as f32 / target_h as f32).max(ratio);
    let rec_w = ((target_h as f32 * max_wh_ratio).trunc() as usize).clamp(1, 3200);
    let resized_w = rec_w.min((target_h as f32 * ratio).ceil() as usize).max(1);
    let resized = resize(
        image,
        resized_w as u32,
        target_h as u32,
        FilterType::Triangle,
    );
    let mut input = Array4::<f32>::zeros((1, 3, target_h, rec_w));
    for (x, y, pixel) in resized.enumerate_pixels() {
        for c in 0..3 {
            input[[0, c, y as usize, x as usize]] = pixel.0[c] as f32 / 127.5 - 1.0;
        }
    }
    Ok(input)
}

fn decode_ctc(data: &[f32], shape: &[i64], dict: &[String]) -> anyhow::Result<RecResult> {
    let (time_steps, classes, offset) = match shape {
        [_, t, c] => (*t as usize, *c as usize, 0),
        [t, c] => (*t as usize, *c as usize, 0),
        other => bail!("unsupported rec output shape: {other:?}"),
    };
    if data.len() < offset + time_steps * classes {
        bail!("rec output is smaller than its shape");
    }
    let mut text = String::new();
    let mut confidences = Vec::new();
    let mut last_idx = 0usize;

    for t in 0..time_steps {
        let row = &data[offset + t * classes..offset + (t + 1) * classes];
        let (idx, prob) = argmax(row);
        if idx != 0 && idx != last_idx {
            if let Some(ch) = dict.get(idx - 1) {
                text.push_str(ch);
                confidences.push(prob);
            }
        }
        last_idx = idx;
    }
    let score = if confidences.is_empty() {
        0.0
    } else {
        confidences.iter().sum::<f32>() / confidences.len() as f32
    };
    Ok(RecResult { text, score })
}

fn sort_boxes(boxes: &mut [DetBox]) {
    boxes.sort_by(|a, b| {
        let ay = avg_y(&a.points);
        let by = avg_y(&b.points);
        if (ay - by).abs() > 10.0 {
            ay.partial_cmp(&by).unwrap_or(Ordering::Equal)
        } else {
            min_x(&a.points)
                .partial_cmp(&min_x(&b.points))
                .unwrap_or(Ordering::Equal)
        }
    });
}

fn argmax(values: &[f32]) -> (usize, f32) {
    values
        .iter()
        .copied()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal))
        .unwrap_or((0, 0.0))
}

fn distance(a: Point, b: Point) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}

fn avg_y(points: &[Point; 4]) -> f32 {
    points.iter().map(|p| p[1]).sum::<f32>() / 4.0
}

fn min_x(points: &[Point; 4]) -> f32 {
    points.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min)
}

fn sample_bilinear(image: &RgbImage, x: f32, y: f32) -> Rgb<u8> {
    let max_x = image.width().saturating_sub(1) as f32;
    let max_y = image.height().saturating_sub(1) as f32;
    let x = x.clamp(0.0, max_x);
    let y = y.clamp(0.0, max_y);
    let x0 = x.floor() as u32;
    let y0 = y.floor() as u32;
    let x1 = (x0 + 1).min(image.width().saturating_sub(1));
    let y1 = (y0 + 1).min(image.height().saturating_sub(1));
    let dx = x - x0 as f32;
    let dy = y - y0 as f32;
    let p00 = image.get_pixel(x0, y0).0;
    let p10 = image.get_pixel(x1, y0).0;
    let p01 = image.get_pixel(x0, y1).0;
    let p11 = image.get_pixel(x1, y1).0;
    let mut out = [0u8; 3];
    for c in 0..3 {
        let v = (1.0 - dx) * (1.0 - dy) * p00[c] as f32
            + dx * (1.0 - dy) * p10[c] as f32
            + (1.0 - dx) * dy * p01[c] as f32
            + dx * dy * p11[c] as f32;
        out[c] = v.round().clamp(0.0, 255.0) as u8;
    }
    Rgb(out)
}

fn rotate_90_ccw(image: &RgbImage) -> RgbImage {
    let mut out = RgbImage::new(image.height(), image.width());
    for y in 0..image.height() {
        for x in 0..image.width() {
            out.put_pixel(y, image.width() - 1 - x, *image.get_pixel(x, y));
        }
    }
    out
}

fn string_at(value: &Value, path: &[&str]) -> Option<String> {
    path.iter()
        .try_fold(value, |v, key| v.get(*key))
        .and_then(Value::as_str)
        .map(ToString::to_string)
}

fn f32_at(value: &Value, path: &[&str]) -> Option<f32> {
    path.iter()
        .try_fold(value, |v, key| v.get(*key))
        .and_then(|v| v.as_f64().or_else(|| v.as_i64().map(|x| x as f64)))
        .map(|v| v as f32)
}

fn u32_at(value: &Value, path: &[&str]) -> Option<u32> {
    path.iter()
        .try_fold(value, |v, key| v.get(*key))
        .and_then(Value::as_i64)
        .map(|v| v as u32)
}

fn scale_at(value: &Value, path: &[&str]) -> Option<f32> {
    path.iter()
        .try_fold(value, |v, key| v.get(*key))
        .and_then(|v| {
            v.as_f64()
                .map(|x| x as f32)
                .or_else(|| v.as_i64().map(|x| x as f32))
                .or_else(|| {
                    v.as_str().and_then(|s| {
                        if let Some((a, b)) = s.split_once('/') {
                            Some(a.trim().parse::<f32>().ok()? / b.trim().parse::<f32>().ok()?)
                        } else {
                            s.parse::<f32>().ok()
                        }
                    })
                })
        })
}

fn array3_at(value: &Value, path: &[&str]) -> Option<[f32; 3]> {
    let seq = path
        .iter()
        .try_fold(value, |v, key| v.get(*key))?
        .as_sequence()?;
    if seq.len() != 3 {
        return None;
    }
    Some([
        seq[0].as_f64()? as f32,
        seq[1].as_f64()? as f32,
        seq[2].as_f64()? as f32,
    ])
}

fn usize_array3_at(value: &Value, path: &[&str]) -> Option<[usize; 3]> {
    let seq = path
        .iter()
        .try_fold(value, |v, key| v.get(*key))?
        .as_sequence()?;
    if seq.len() != 3 {
        return None;
    }
    Some([
        seq[0].as_i64()? as usize,
        seq[1].as_i64()? as usize,
        seq[2].as_i64()? as usize,
    ])
}

fn string_array_at(value: &Value, path: &[&str]) -> Option<Vec<String>> {
    path.iter()
        .try_fold(value, |v, key| v.get(*key))?
        .as_sequence()
        .map(|seq| {
            seq.iter()
                .filter_map(Value::as_str)
                .map(ToString::to_string)
                .collect()
        })
}

#[allow(dead_code)]
fn find_model_dirs(root: &Path) -> anyhow::Result<Vec<PathBuf>> {
    Ok(WalkDir::new(root)
        .into_iter()
        .filter_map(Result::ok)
        .filter(|entry| entry.file_type().is_dir())
        .map(|entry| entry.path().to_path_buf())
        .filter(|path| {
            path.join("inference.onnx").is_file() && path.join("inference.yml").is_file()
        })
        .collect())
}

#[allow(dead_code)]
fn _mask_to_image(mask: &[bool], w: u32, h: u32) -> GrayImage {
    ImageBuffer::from_fn(w, h, |x, y| {
        if mask[y as usize * w as usize + x as usize] {
            Luma([255])
        } else {
            Luma([0])
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_ctc_with_blank_and_duplicates() {
        let dict = vec!["a".to_string(), "b".to_string()];
        let data = vec![
            0.1, 0.8, 0.1, // a
            0.1, 0.7, 0.2, // duplicate a
            0.9, 0.1, 0.0, // blank
            0.1, 0.2, 0.7, // b
        ];
        let result = decode_ctc(&data, &[1, 4, 3], &dict).unwrap();
        assert_eq!(result.text, "ab");
        assert!(result.score > 0.7);
    }

    #[test]
    fn sorts_boxes_by_rows() {
        let mut boxes = vec![
            DetBox {
                points: [[50.0, 30.0], [60.0, 30.0], [60.0, 40.0], [50.0, 40.0]],
                score: 1.0,
            },
            DetBox {
                points: [[10.0, 10.0], [20.0, 10.0], [20.0, 20.0], [10.0, 20.0]],
                score: 1.0,
            },
            DetBox {
                points: [[5.0, 32.0], [15.0, 32.0], [15.0, 42.0], [5.0, 42.0]],
                score: 1.0,
            },
        ];
        sort_boxes(&mut boxes);
        assert_eq!(min_x(&boxes[0].points), 10.0);
        assert_eq!(min_x(&boxes[1].points), 5.0);
        assert_eq!(min_x(&boxes[2].points), 50.0);
    }

    #[test]
    fn parses_rec_config() {
        let yaml = r#"
Global:
  model_name: PP-OCRv5_server_rec
PreProcess:
  transform_ops:
    - RecResizeImg:
        image_shape: [3, 48, 320]
PostProcess:
  character_dict: ["你", "好"]
"#;
        let config = parse_rec_config(yaml).unwrap();
        assert_eq!(config.model_name, "PP-OCRv5_server_rec");
        assert_eq!(config.image_shape, [3, 48, 320]);
        assert_eq!(config.char_dict[0], "你");
        assert_eq!(config.char_dict.last().unwrap(), " ");
    }
}

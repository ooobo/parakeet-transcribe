use clap::Parser;
use eyre::{Context, Result};
use hf_hub::api::sync::Api;
use parakeet_rs::sortformer::{DiarizationConfig, Sortformer, SpeakerSegment};
use parakeet_rs::{ExecutionConfig, ParakeetTDT, TimestampMode, Transcriber};
use rubato::{FftFixedIn, Resampler};
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{BufRead, Cursor, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

mod mpeg_wav_reader;

const SAMPLE_RATE: u32 = 16_000;
const OVERLAP_DURATION: f32 = 15.0;

macro_rules! status {
    ($debug:expr, $($arg:tt)*) => {
        if $debug { eprintln!($($arg)*); }
    };
}

#[derive(Parser, Debug)]
#[command(name = "parakeet-transcribe")]
#[command(about = "Transcribe audio using Parakeet TDT")]
struct Args {
    /// Path to audio file (omit to configure default settings)
    audio_file: Option<String>,

    /// Model name (v2 or v3)
    #[arg(long)]
    model: Option<String>,

    /// Chunk duration in seconds for long files
    #[arg(long)]
    chunk_duration: Option<f32>,

    /// Model quantization (int8 or none)
    #[arg(long)]
    quantization: Option<String>,

    /// Output JSON lines instead of plain text
    #[arg(long)]
    json: bool,

    /// Include timestamps in text output (ignored with --json)
    #[arg(long)]
    timestamps: bool,

    /// Include token-level timestamps in JSON output (requires --json)
    #[arg(long)]
    tokens: bool,

    /// Enable speaker diarization (Nemotron-3 Diarization, up to 8 speakers)
    #[arg(long)]
    diarize: bool,

    /// Run only speaker diarization (no transcription) and output speaker segments
    #[arg(long)]
    diarize_only: bool,

    /// Show verbose status messages on stderr
    #[arg(long)]
    debug: bool,

    /// File to create when transcription is complete
    #[arg(long)]
    completion_marker: Option<String>,

    /// Run benchmark: transcribe with multiple flag combinations and print timings
    #[arg(long)]
    benchmark: bool,
}

// ------------------------------------------------------------
// Saved defaults
// ------------------------------------------------------------

#[derive(Serialize, Deserialize, Debug, Clone)]
struct SavedConfig {
    #[serde(default = "default_model")]
    model: String,
    #[serde(default = "default_chunk_duration")]
    chunk_duration: f32,
    #[serde(default = "default_quantization")]
    quantization: String,
    #[serde(default)]
    timestamps: bool,
    #[serde(default)]
    diarize: bool,
    #[serde(default)]
    debug: bool,
}

fn default_model() -> String {
    "nemo-parakeet-tdt-0.6b-v2".to_string()
}
fn default_chunk_duration() -> f32 {
    120.0
}
fn default_quantization() -> String {
    "int8".to_string()
}

impl Default for SavedConfig {
    fn default() -> Self {
        Self {
            model: default_model(),
            chunk_duration: default_chunk_duration(),
            quantization: default_quantization(),
            timestamps: false,
            diarize: false,
            debug: false,
        }
    }
}

fn config_path() -> Result<PathBuf> {
    let dir = dirs::config_dir()
        .ok_or_else(|| eyre::eyre!("Could not find config directory"))?
        .join("parakeet-transcribe");
    Ok(dir.join("config.json"))
}

fn load_config() -> SavedConfig {
    config_path()
        .ok()
        .and_then(|p| fs::read_to_string(p).ok())
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

fn save_config(config: &SavedConfig) -> Result<()> {
    let path = config_path()?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let json = serde_json::to_string_pretty(config)?;
    fs::write(&path, json)?;
    Ok(())
}

/// Resolve effective settings: CLI args override saved config defaults.
#[derive(Clone)]
struct ResolvedArgs {
    audio_file: String,
    model: String,
    chunk_duration: f32,
    quantization: String,
    json: bool,
    timestamps: bool,
    tokens: bool,
    diarize: bool,
    diarize_only: bool,
    debug: bool,
    completion_marker: Option<String>,
    /// Suppress transcript output (used during benchmark runs).
    quiet: bool,
}

impl ResolvedArgs {
    fn from_args_and_config(args: &Args, config: &SavedConfig) -> Self {
        // If the user passed any boolean flag on the CLI, ignore config
        // booleans entirely and use only the CLI values.
        let any_flag = args.json
            || args.timestamps
            || args.tokens
            || args.diarize
            || args.diarize_only
            || args.debug;

        Self {
            audio_file: args.audio_file.clone().unwrap_or_default(),
            model: args.model.clone().unwrap_or_else(|| config.model.clone()),
            chunk_duration: args.chunk_duration.unwrap_or(config.chunk_duration),
            quantization: args
                .quantization
                .clone()
                .unwrap_or_else(|| config.quantization.clone()),
            json: args.json,
            timestamps: if any_flag {
                args.timestamps
            } else {
                args.timestamps || config.timestamps
            },
            tokens: args.tokens,
            diarize: if any_flag {
                args.diarize
            } else {
                args.diarize || config.diarize
            },
            diarize_only: args.diarize_only,
            debug: if any_flag {
                args.debug
            } else {
                args.debug || config.debug
            },
            completion_marker: args.completion_marker.clone(),
            quiet: false,
        }
    }
}

fn prompt_line(prompt: &str) -> String {
    eprint!("{}", prompt);
    let _ = std::io::stderr().flush();
    let mut line = String::new();
    let _ = std::io::stdin().lock().read_line(&mut line);
    line.trim().to_string()
}

fn run_settings_wizard() -> Result<()> {
    let current = load_config();

    eprintln!("=== Parakeet Transcribe - Default Settings ===");
    eprintln!();

    // Model
    eprintln!("Model options:");
    eprintln!("  [1] nemo-parakeet-tdt-0.6b-v2 (English only)");
    eprintln!("  [2] nemo-parakeet-tdt-0.6b-v3 (less accurate for English, supports 10 European languages)");
    let current_model_num = if current.model == "nemo-parakeet-tdt-0.6b-v3" {
        "2"
    } else {
        "1"
    };
    let model_choice = prompt_line(&format!(
        "Type number to select option (default: {}) >> ",
        current_model_num
    ));
    let model = match model_choice.as_str() {
        "1" => "nemo-parakeet-tdt-0.6b-v2".to_string(),
        "2" => "nemo-parakeet-tdt-0.6b-v3".to_string(),
        "" => current.model.clone(),
        _ => {
            eprintln!("Invalid choice, keeping current: {}", current.model);
            current.model.clone()
        }
    };

    // Quantization
    eprintln!();
    eprintln!("Quantization options:");
    eprintln!("  [1] int8 (smaller, faster)");
    eprintln!("  [2] none (more accurate, much slower)");
    let current_quant_num = if current.quantization == "none" {
        "2"
    } else {
        "1"
    };
    let quant_choice = prompt_line(&format!(
        "Type number to select option (default: {}) >> ",
        current_quant_num
    ));
    let quantization = match quant_choice.as_str() {
        "1" => "int8".to_string(),
        "2" => "none".to_string(),
        "" => current.quantization.clone(),
        _ => {
            eprintln!("Invalid choice, keeping current: {}", current.quantization);
            current.quantization.clone()
        }
    };

    // Output mode
    eprintln!();
    eprintln!("Default output mode:");
    eprintln!("  [1] Plain text");
    eprintln!("  [2] With timestamps");
    eprintln!("  [3] With speakers (diarization)");
    eprintln!("  [4] With speakers + timestamps");
    let current_mode = match (current.diarize, current.timestamps) {
        (false, false) => "1",
        (false, true) => "2",
        (true, false) => "3",
        (true, true) => "4",
    };
    let mode_choice = prompt_line(&format!(
        "Type number to select option (default: {}) >> ",
        current_mode
    ));
    let (diarize, timestamps) = match mode_choice.as_str() {
        "1" => (false, false),
        "2" => (false, true),
        "3" => (true, false),
        "4" => (true, true),
        "" => (current.diarize, current.timestamps),
        _ => {
            eprintln!("Invalid choice, keeping current mode.");
            (current.diarize, current.timestamps)
        }
    };

    // Chunk duration
    eprintln!();
    let chunk_input = prompt_line(&format!(
        "Chunk duration in seconds for long files (default: {}) >> ",
        current.chunk_duration
    ));
    let chunk_duration = if chunk_input.is_empty() {
        current.chunk_duration
    } else {
        chunk_input.parse::<f32>().unwrap_or_else(|_| {
            eprintln!(
                "Invalid number, keeping current: {}",
                current.chunk_duration
            );
            current.chunk_duration
        })
    };

    // Debug mode
    eprintln!();
    eprintln!("Enable debug mode?");
    eprintln!("  [1] No");
    eprintln!("  [2] Yes (show verbose status messages)");
    let current_debug_num = if current.debug { "2" } else { "1" };
    let debug_choice = prompt_line(&format!(
        "Type number to select option (default: {}) >> ",
        current_debug_num
    ));
    let debug = match debug_choice.as_str() {
        "1" => false,
        "2" => true,
        "" => current.debug,
        _ => {
            eprintln!("Invalid choice, keeping current.");
            current.debug
        }
    };

    let config = SavedConfig {
        model,
        chunk_duration,
        quantization,
        timestamps,
        diarize,
        debug,
    };

    save_config(&config)?;

    eprintln!();
    eprintln!("Settings saved! These will be used as defaults for future transcriptions.");
    eprintln!("You can override any setting with command-line flags (e.g. --timestamps).");
    let path = config_path()?;
    eprintln!("Config file: {}", path.display());

    Ok(())
}

mod serialize_f32_2dp {
    use serde::Serializer;

    pub fn serialize<S: Serializer>(val: &f32, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_f64((*val as f64 * 100.0).round() / 100.0)
    }
}

#[derive(Serialize, Debug, Clone)]
struct Token {
    token: String,
    #[serde(serialize_with = "serialize_f32_2dp::serialize")]
    start: f32,
    #[serde(serialize_with = "serialize_f32_2dp::serialize")]
    end: f32,
}

/// A speaker segment as output by `--diarize-only --json`.
#[derive(Serialize, Debug)]
struct SpeakerSpan {
    #[serde(serialize_with = "serialize_f32_2dp::serialize")]
    start: f32,
    #[serde(serialize_with = "serialize_f32_2dp::serialize")]
    end: f32,
    speaker: usize,
}

impl SpeakerSpan {
    fn from_segment(seg: &SpeakerSegment) -> Self {
        Self {
            start: seg.start as f32 / SAMPLE_RATE as f32,
            end: seg.end as f32 / SAMPLE_RATE as f32,
            speaker: seg.speaker_id,
        }
    }

    /// Text line, e.g. `[00:03 - 00:12] Speaker 1`.
    fn to_line(&self) -> String {
        format!(
            "[{} - {}] Speaker {}",
            format_mmss(self.start),
            format_mmss(self.end),
            self.speaker
        )
    }
}

#[derive(Serialize, Debug)]
struct Segment {
    text: String,
    #[serde(serialize_with = "serialize_f32_2dp::serialize")]
    start: f32,
    #[serde(serialize_with = "serialize_f32_2dp::serialize")]
    end: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    speaker: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tokens: Option<Vec<Token>>,
}

// ------------------------------------------------------------
// Model helpers
// ------------------------------------------------------------

fn get_repo_id(model: &str) -> Result<&'static str> {
    match model {
        "nemo-parakeet-tdt-0.6b-v2" => Ok("istupakov/parakeet-tdt-0.6b-v2-onnx"),
        "nemo-parakeet-tdt-0.6b-v3" => Ok("istupakov/parakeet-tdt-0.6b-v3-onnx"),
        _ => Err(eyre::eyre!(
            "Unknown model: {}. Supported: nemo-parakeet-tdt-0.6b-v2, nemo-parakeet-tdt-0.6b-v3",
            model
        )),
    }
}

fn get_model_dir(model: &str, quantization: &str) -> Result<PathBuf> {
    let cache_dir = dirs::cache_dir()
        .ok_or_else(|| eyre::eyre!("Could not find cache directory"))?
        .join("parakeet-tdt")
        .join(format!("{model}-{quantization}"));
    Ok(cache_dir)
}

fn ensure_model_files(model: &str, quantization: &str, debug: bool) -> Result<PathBuf> {
    let repo_id = get_repo_id(model)?;
    let model_dir = get_model_dir(model, quantization)?;
    fs::create_dir_all(&model_dir)?;

    let use_int8 = quantization.to_lowercase() == "int8";

    let encoder_path = model_dir.join("encoder-model.onnx");
    let decoder_path = model_dir.join("decoder_joint-model.onnx");
    let vocab_path = model_dir.join("vocab.txt");

    if encoder_path.exists() && decoder_path.exists() && vocab_path.exists() {
        status!(debug, "Using cached model files from {model_dir:?}");
        return Ok(model_dir);
    }

    status!(debug, "Downloading model files from {repo_id}...");
    let api = Api::new().wrap_err("Failed to create HuggingFace API client")?;
    let repo = api.model(repo_id.to_string());

    status!(debug, "  Downloading vocab.txt...");
    let vocab_src = repo
        .get("vocab.txt")
        .wrap_err("Failed to download vocab.txt")?;
    fs::copy(&vocab_src, &vocab_path).wrap_err("Failed to copy vocab.txt")?;

    if use_int8 {
        status!(debug, "  Downloading encoder-model.int8.onnx...");
        let encoder_src = repo
            .get("encoder-model.int8.onnx")
            .wrap_err("Failed to download encoder-model.int8.onnx")?;
        fs::copy(&encoder_src, &encoder_path).wrap_err("Failed to copy encoder model")?;

        status!(debug, "  Downloading decoder_joint-model.int8.onnx...");
        let decoder_src = repo
            .get("decoder_joint-model.int8.onnx")
            .wrap_err("Failed to download decoder_joint-model.int8.onnx")?;
        fs::copy(&decoder_src, &decoder_path).wrap_err("Failed to copy decoder model")?;
    } else {
        status!(debug, "  Downloading encoder-model.onnx...");
        let encoder_src = repo
            .get("encoder-model.onnx")
            .wrap_err("Failed to download encoder-model.onnx")?;
        fs::copy(&encoder_src, &encoder_path).wrap_err("Failed to copy encoder model")?;

        status!(debug, "  Downloading encoder-model.onnx.data...");
        let encoder_data_src = repo
            .get("encoder-model.onnx.data")
            .wrap_err("Failed to download encoder-model.onnx.data")?;
        let encoder_data_path = model_dir.join("encoder-model.onnx.data");
        fs::copy(&encoder_data_src, &encoder_data_path)
            .wrap_err("Failed to copy encoder model data")?;

        status!(debug, "  Downloading decoder_joint-model.onnx...");
        let decoder_src = repo
            .get("decoder_joint-model.onnx")
            .wrap_err("Failed to download decoder_joint-model.onnx")?;
        fs::copy(&decoder_src, &decoder_path).wrap_err("Failed to copy decoder model")?;
    }

    status!(debug, "Model files downloaded to {model_dir:?}");
    Ok(model_dir)
}

const DIARIZATION_REPO: &str = "altunenes/parakeet-rs";
const DIARIZATION_FILE: &str = "nemotron3_diar_v3.onnx";

fn ensure_diarization_model(debug: bool) -> Result<PathBuf> {
    let model_dir = dirs::cache_dir()
        .ok_or_else(|| eyre::eyre!("Could not find cache directory"))?
        .join("parakeet-tdt")
        .join("nemotron-3-diarization");
    fs::create_dir_all(&model_dir)?;

    let model_path = model_dir.join(DIARIZATION_FILE);

    if model_path.exists() {
        status!(debug, "Using cached Nemotron-3 diarization model from {model_dir:?}");
        return Ok(model_path);
    }

    status!(debug, "Downloading Nemotron-3 diarization model (~400 MB)...");
    let api = Api::new().wrap_err("Failed to create HuggingFace API client")?;
    let repo = api.model(DIARIZATION_REPO.to_string());

    let src = repo
        .get(&format!("nemotron-3-diarization/{DIARIZATION_FILE}"))
        .wrap_err("Failed to download Nemotron-3 diarization model")?;
    fs::copy(&src, &model_path).wrap_err("Failed to copy Nemotron-3 diarization model")?;

    status!(debug, "Nemotron-3 diarization model downloaded to {model_dir:?}");
    Ok(model_path)
}

// ------------------------------------------------------------
// ONNX Runtime setup
// ------------------------------------------------------------

/// The process-wide ONNX Runtime environment. parakeet-rs requires one, and
/// every model should share it, so it is built once and reused (including
/// across the repeated `run()` calls made by `--benchmark`).
static ORT_ENV: OnceLock<parakeet_rs::ort::environment::Environment> = OnceLock::new();

fn exec_config(threads: usize) -> Result<ExecutionConfig> {
    let env = match ORT_ENV.get() {
        Some(env) => env.clone(),
        None => {
            let env = parakeet_rs::ort::init()
                .build()
                .map_err(|e| eyre::eyre!("Failed to initialize ONNX Runtime: {e}"))?;
            ORT_ENV.get_or_init(|| env).clone()
        }
    };
    Ok(ExecutionConfig::new()
        .with_intra_threads(threads)
        .with_environment(env))
}

/// Load the Nemotron-3 diarization model and run it over the whole file.
fn run_diarization(audio: Vec<f32>, threads: usize, debug: bool) -> Result<Vec<SpeakerSegment>> {
    status!(debug, "Loading Nemotron-3 diarization model...");
    let model_path = ensure_diarization_model(debug)
        .wrap_err("Failed to download Nemotron-3 diarization model")?;

    // Default DiarizationConfig reproduces NeMo's behaviour for this model, and
    // the default (offline) streaming profile is the fastest choice for files.
    let mut sortformer = Sortformer::with_config(
        &model_path,
        Some(exec_config(threads)?),
        DiarizationConfig::default(),
    )
    .wrap_err("Failed to load Nemotron-3 diarization model")?;

    status!(debug, "Running speaker diarization...");
    let segs = sortformer
        .diarize(audio, SAMPLE_RATE, 1)
        .wrap_err("Diarization failed")?;
    status!(debug, "Found {} speaker segments", segs.len());
    Ok(segs)
}

// ------------------------------------------------------------
// Audio loading / resampling
// ------------------------------------------------------------

fn load_audio_native(path: &Path, debug: bool) -> Result<Vec<f32>> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("unknown");

    // Check for MPEG-in-WAV (common in BWF files)
    if ext.eq_ignore_ascii_case("wav") || ext.eq_ignore_ascii_case("bwf") {
        let mut file = File::open(path).wrap_err("Failed to open audio file")?;
        if let Some(mpeg_data) = mpeg_wav_reader::extract_mpeg_from_wav(&mut file)? {
            status!(debug, "Detected MPEG audio in WAV container, extracting...");
            let cursor = Cursor::new(mpeg_data);
            let mss = MediaSourceStream::new(Box::new(cursor), Default::default());

            let mut hint = Hint::new();
            hint.with_extension("mp3");

            return load_audio_from_stream(mss, hint, ext);
        }
    }

    let file = File::open(path).wrap_err("Failed to open audio file")?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    let hint_ext = if ext.eq_ignore_ascii_case("bwf") {
        "wav"
    } else {
        ext
    };
    hint.with_extension(hint_ext);

    load_audio_from_stream(mss, hint, ext)
}

fn load_audio_from_stream(
    mss: MediaSourceStream,
    hint: Hint,
    original_ext: &str,
) -> Result<Vec<f32>> {
    let unsupported_msg = format!(
        "Cannot decode .{} files. Supported: WAV, BWF, MP3, FLAC, AAC/M4A, OGG. \
        In REAPER, select the item and use 'Glue items' (Cmd+Shift+G) to convert it first.",
        original_ext
    );
    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|_| eyre::eyre!("{unsupported_msg}"))?;

    let mut format = probed.format;

    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != symphonia::core::codecs::CODEC_TYPE_NULL)
        .ok_or_else(|| eyre::eyre!("No audio track found"))?;

    let track_id = track.id;
    let codec_params = track.codec_params.clone();

    let source_sample_rate = codec_params
        .sample_rate
        .ok_or_else(|| eyre::eyre!("Unknown sample rate"))?;
    let channels = codec_params.channels.map_or(1, |c| c.count());

    let mut decoder = symphonia::default::get_codecs()
        .make(&codec_params, &DecoderOptions::default())
        .map_err(|_| eyre::eyre!("{unsupported_msg}"))?;

    let mut all_samples: Vec<f32> = Vec::new();

    loop {
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(symphonia::core::errors::Error::IoError(e))
                if e.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(e) => return Err(e).wrap_err("Failed to read packet"),
        };

        if packet.track_id() != track_id {
            continue;
        }

        let decoded = match decoder.decode(&packet) {
            Ok(decoded) => decoded,
            Err(symphonia::core::errors::Error::DecodeError(_)) => continue,
            Err(e) => return Err(e).wrap_err("Failed to decode packet"),
        };

        let spec = *decoded.spec();
        let num_frames = decoded.frames();

        if num_frames == 0 {
            continue;
        }

        let mut sample_buf = SampleBuffer::<f32>::new(num_frames as u64, spec);
        sample_buf.copy_interleaved_ref(decoded);

        all_samples.extend(sample_buf.samples());
    }

    if all_samples.is_empty() {
        return Err(eyre::eyre!("No audio samples decoded"));
    }

    // Convert to mono if multi-channel
    let mono_samples = if channels > 1 {
        all_samples
            .chunks(channels)
            .map(|chunk| chunk.iter().sum::<f32>() / channels as f32)
            .collect()
    } else {
        all_samples
    };

    // Resample to 16kHz if needed
    if source_sample_rate != SAMPLE_RATE {
        resample_audio(&mono_samples, source_sample_rate, SAMPLE_RATE)
    } else {
        Ok(mono_samples)
    }
}

fn resample_audio(samples: &[f32], source_rate: u32, target_rate: u32) -> Result<Vec<f32>> {
    let chunk_size = 4096;
    let mut resampler =
        FftFixedIn::<f32>::new(source_rate as usize, target_rate as usize, chunk_size, 2, 1)
            .wrap_err("Failed to create resampler")?;

    let mut output = Vec::new();
    let mut pos = 0;

    while pos < samples.len() {
        let end = (pos + chunk_size).min(samples.len());
        let mut chunk = samples[pos..end].to_vec();

        if chunk.len() < chunk_size {
            chunk.resize(chunk_size, 0.0);
        }

        let resampled = resampler
            .process(&[chunk], None)
            .wrap_err("Resampling failed")?;

        if !resampled.is_empty() {
            output.extend(&resampled[0]);
        }

        pos += chunk_size;
    }

    // Trim to expected length (avoid padding artifacts at the end)
    let expected_len = (samples.len() as f64 * target_rate as f64 / source_rate as f64) as usize;
    output.truncate(expected_len);

    Ok(output)
}

// ------------------------------------------------------------
// Text cleanup
// ------------------------------------------------------------

/// Fix punctuation spacing artifacts from the model's tokenization.
/// The model sometimes separates periods and commas from adjacent text,
/// producing "D .C ." instead of "D.C." and "$30 ,000" instead of "$30,000".
fn clean_segment_text(text: &str) -> String {
    let mut chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i + 2 < chars.len() {
        if chars[i] == ' ' {
            // Space before period followed by a letter: " .C" → ".C"
            if chars[i + 1] == '.' && chars.get(i + 2).map_or(false, |c| c.is_alphabetic()) {
                chars.remove(i);
                continue;
            }
            // Space before comma followed by a digit: " ,000" → ",000"
            if chars[i + 1] == ',' && chars.get(i + 2).map_or(false, |c| c.is_ascii_digit()) {
                chars.remove(i);
                continue;
            }
        }
        i += 1;
    }
    chars.into_iter().collect()
}

/// Merge orphaned punctuation-only segments into the previous segment's text.
fn merge_orphaned_punctuation(segments: &mut Vec<Segment>) {
    let mut i = 1;
    while i < segments.len() {
        let trimmed = segments[i].text.trim().to_string();
        if trimmed.len() <= 2 && trimmed.chars().all(|c| c.is_ascii_punctuation()) {
            // Append to previous segment
            segments[i - 1].text.push_str(&trimmed);
            segments[i - 1].end = segments[i].end;
            segments.remove(i);
        } else {
            i += 1;
        }
    }
}

// ------------------------------------------------------------
// Transcription
// ------------------------------------------------------------

/// Finalize a batch of segments: merge orphaned punctuation and clean text.
fn finalize_segments(segments: &mut Vec<Segment>) {
    merge_orphaned_punctuation(segments);
    for seg in segments {
        seg.text = clean_segment_text(&seg.text);
    }
}

/// The model sometimes emits a word boundary as its own whitespace-only token
/// (e.g. `["prepared", ",", " ", "vers", "us"]`). Fold each one into the
/// following token as a leading space, so the word keeps its separator when
/// whitespace tokens are later dropped.
fn attach_space_tokens(raw_tokens: Vec<parakeet_rs::TimedToken>) -> Vec<parakeet_rs::TimedToken> {
    let mut out = Vec::with_capacity(raw_tokens.len());
    let mut pending_space = false;
    for mut t in raw_tokens {
        if t.text.trim().is_empty() {
            pending_space |= !t.text.is_empty();
            continue;
        }
        if pending_space && !t.text.starts_with(char::is_whitespace) {
            t.text.insert(0, ' ');
        }
        pending_space = false;
        out.push(t);
    }
    out
}

/// Whether a token starts a new word (after `attach_space_tokens`, word-start
/// tokens carry a leading space).
fn starts_word(t: &parakeet_rs::TimedToken) -> bool {
    t.text.starts_with(char::is_whitespace)
}

/// Whether a sentence ends after `tokens[i]`: the token ends in `.`, `?` or
/// `!` and the next token (if any) starts a new word, so "3.5" is not split.
fn ends_sentence_at(tokens: &[parakeet_rs::TimedToken], i: usize) -> bool {
    tokens[i].text.trim().ends_with(['.', '?', '!'])
        && tokens.get(i + 1).map_or(true, starts_word)
}

/// Group raw token-level TimedTokens into sentence-level Segments,
/// splitting on sentence-ending punctuation (`.`, `?`, `!`).
fn group_tokens_into_sentences(raw_tokens: Vec<parakeet_rs::TimedToken>) -> Vec<Segment> {
    let tokens: Vec<parakeet_rs::TimedToken> = raw_tokens
        .into_iter()
        .filter(|t| !t.text.trim().is_empty())
        .collect();

    let mut segments: Vec<Segment> = Vec::new();
    let mut sentence_start = 0;
    for i in 0..tokens.len() {
        if i + 1 == tokens.len() || ends_sentence_at(&tokens, i) {
            let sentence = &tokens[sentence_start..=i];
            segments.push(Segment {
                text: sentence
                    .iter()
                    .map(|t| t.text.as_str())
                    .collect::<String>()
                    .trim()
                    .to_string(),
                start: sentence[0].start,
                end: sentence[sentence.len() - 1].end,
                speaker: None,
                tokens: Some(
                    sentence
                        .iter()
                        .map(|t| Token {
                            token: t.text.clone(),
                            start: t.start,
                            end: t.end,
                        })
                        .collect(),
                ),
            });
            sentence_start = i + 1;
        }
    }

    segments
}

/// Sentence segments from tokens, with or without the per-token detail.
fn tokens_to_segments(tokens: Vec<parakeet_rs::TimedToken>, token_timestamps: bool) -> Vec<Segment> {
    let mut segments = group_tokens_into_sentences(tokens);
    if !token_timestamps {
        for seg in &mut segments {
            seg.tokens = None;
        }
    }
    segments
}

/// Keep this far (seconds) from either edge of an overlap when choosing where
/// to switch chunks: the model is unreliable right at a chunk's edges (it
/// tends to invent a full stop where the audio was cut, and capitalise the
/// first word of a chunk).
const CUT_EDGE_MARGIN: f32 = 2.0;

/// Choose where to switch from one chunk's transcript to the next within
/// their overlap `[overlap_start, overlap_end]` (absolute seconds), using the
/// earlier chunk's tokens: the widest gap between two words near the middle
/// of the overlap, so no word is split or seen twice. Returns a time inside
/// that gap.
fn choose_cut(tokens: &[parakeet_rs::TimedToken], overlap_start: f32, overlap_end: f32) -> f32 {
    let mid = (overlap_start + overlap_end) / 2.0;
    let reach = ((overlap_end - overlap_start) / 2.0 - CUT_EDGE_MARGIN).max(0.0);

    // (gap, distance from mid, cut time)
    let mut best: Option<(f32, f32, f32)> = None;
    for pair in tokens.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        let dist = (b.start - mid).abs();
        if !starts_word(b) || dist > reach {
            continue;
        }
        let gap = (b.start - a.end).max(0.0);
        let cut = (a.end.min(b.start) + b.start) / 2.0;
        let better = match best {
            None => true,
            Some((best_gap, best_dist, _)) => {
                gap > best_gap + 0.01 || ((gap - best_gap).abs() <= 0.01 && dist < best_dist)
            }
        };
        if better {
            best = Some((gap, dist, cut));
        }
    }
    best.map_or(mid, |(_, _, cut)| cut)
}

/// Index after the last complete sentence in `tokens` (0 if there is none).
fn complete_sentences_len(tokens: &[parakeet_rs::TimedToken]) -> usize {
    (0..tokens.len().saturating_sub(1))
        .rev()
        .find(|&i| ends_sentence_at(tokens, i))
        .map_or(0, |i| i + 1)
}

fn transcribe_with_chunking(
    parakeet: &mut ParakeetTDT,
    audio_samples: Vec<f32>,
    chunk_duration: f32,
    token_timestamps: bool,
    mut on_segments: Option<&mut dyn FnMut(&[Segment])>,
) -> Result<Vec<Segment>> {
    let duration = audio_samples.len() as f32 / SAMPLE_RATE as f32;

    if duration <= chunk_duration {
        let ts_mode = if token_timestamps {
            TimestampMode::Tokens
        } else {
            TimestampMode::Sentences
        };
        let result = parakeet.transcribe_samples(audio_samples, SAMPLE_RATE, 1, Some(ts_mode))?;

        if token_timestamps {
            return Ok(group_tokens_into_sentences(attach_space_tokens(result.tokens)));
        }

        return Ok(result
            .tokens
            .into_iter()
            .map(|t| Segment {
                text: t.text,
                start: t.start,
                end: t.end,
                speaker: None,
                tokens: None,
            })
            .filter(|s| !s.text.trim().is_empty())
            .collect());
    }

    // Long file: transcribe overlapping chunks at token level. In each overlap
    // pick one switch point (see `choose_cut`); the earlier chunk supplies the
    // tokens before it and the later chunk those from it on. Sentences are
    // grouped from the merged tokens, so a sentence spanning a chunk boundary
    // comes out whole.
    let chunk_samples = (chunk_duration * SAMPLE_RATE as f32) as usize;
    let overlap_samples = (OVERLAP_DURATION * SAMPLE_RATE as f32) as usize;
    let stride = chunk_samples - overlap_samples;
    let total_samples = audio_samples.len();

    let mut all_segments: Vec<Segment> = Vec::new();
    // Merged tokens not yet output as segments.
    let mut pending: Vec<parakeet_rs::TimedToken> = Vec::new();
    // The latest chunk's tokens from the last switch point on; the ones before
    // the next switch point are moved to `pending` once it is known.
    let mut carry: Vec<parakeet_rs::TimedToken> = Vec::new();
    let mut last_cut = 0.0f32;
    let mut prev_end_time = 0.0f32;

    let mut emit = |segments: Vec<Segment>, all: &mut Vec<Segment>| {
        let mut segments = segments;
        finalize_segments(&mut segments);
        if let Some(ref mut cb) = on_segments {
            cb(&segments);
        }
        all.extend(segments);
    };

    let mut start = 0;
    loop {
        let end = (start + chunk_samples).min(total_samples);
        let chunk_start_time = start as f32 / SAMPLE_RATE as f32;
        let chunk: Vec<f32> = audio_samples[start..end].to_vec();

        let result =
            parakeet.transcribe_samples(chunk, SAMPLE_RATE, 1, Some(TimestampMode::Tokens))?;
        let tokens: Vec<parakeet_rs::TimedToken> = attach_space_tokens(result.tokens)
            .into_iter()
            .map(|mut t| {
                t.start += chunk_start_time;
                t.end += chunk_start_time;
                t
            })
            .collect();

        if start == 0 {
            carry = tokens;
        } else {
            let cut = choose_cut(&carry, chunk_start_time, prev_end_time).max(last_cut);
            pending.extend(carry.drain(..).filter(|t| t.start < cut));
            carry = match tokens.iter().position(|t| t.start >= cut && starts_word(t)) {
                Some(first) => tokens[first..].to_vec(),
                None => Vec::new(),
            };
            last_cut = cut;

            // Output every sentence that is now complete
            let done = complete_sentences_len(&pending);
            if done > 0 {
                let rest = pending.split_off(done);
                let finished = std::mem::replace(&mut pending, rest);
                emit(tokens_to_segments(finished, token_timestamps), &mut all_segments);
            }
        }

        prev_end_time = end as f32 / SAMPLE_RATE as f32;
        if end >= total_samples {
            break;
        }
        start += stride;
    }

    pending.append(&mut carry);
    if !pending.is_empty() {
        emit(tokens_to_segments(pending, token_timestamps), &mut all_segments);
    }

    Ok(all_segments)
}

// ------------------------------------------------------------
// Output helpers
// ------------------------------------------------------------

fn format_mmss(seconds: f32) -> String {
    let m = (seconds / 60.0) as u32;
    let s = (seconds % 60.0) as u32;
    format!("{:02}:{:02}", m, s)
}

fn format_timestamp(seconds: f32) -> String {
    format!("[{}]", format_mmss(seconds))
}

fn copy_to_clipboard(text: &str) {
    match arboard::Clipboard::new() {
        Ok(mut clipboard) => {
            if let Err(e) = clipboard.set_text(text) {
                eprintln!("Warning: could not copy to clipboard: {}", e);
            }
        }
        Err(e) => {
            eprintln!("Warning: could not access clipboard: {}", e);
        }
    }
}

/// Build a transcript string from segments.
fn build_transcript(segments: &[Segment], timestamps: bool) -> String {
    if timestamps {
        segments
            .iter()
            .map(|s| format!("{} {}", format_timestamp(s.start), s.text))
            .collect::<Vec<_>>()
            .join("\n")
    } else {
        segments
            .iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    }
}

// ------------------------------------------------------------
// Diarization helpers
// ------------------------------------------------------------

/// For each transcript segment, find the speaker with the most overlap.
fn assign_speakers(
    segments: &[Segment],
    speaker_segments: &[SpeakerSegment],
) -> Vec<Option<usize>> {
    segments
        .iter()
        .map(|seg| {
            speaker_segments
                .iter()
                .filter_map(|s| {
                    let s_start = s.start as f32 / SAMPLE_RATE as f32;
                    let s_end = s.end as f32 / SAMPLE_RATE as f32;
                    let overlap_start = seg.start.max(s_start);
                    let overlap_end = seg.end.min(s_end);
                    let overlap = (overlap_end - overlap_start).max(0.0);
                    if overlap > 0.0 {
                        Some((s.speaker_id, overlap))
                    } else {
                        None
                    }
                })
                .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
                .map(|(id, _)| id)
        })
        .collect()
}

/// A speaker turn: one or more consecutive segments from the same speaker.
struct SpeakerTurn {
    text: String,
    start: f32,
}

/// Group consecutive segments by speaker into turns.
fn group_by_speaker(segments: &[Segment]) -> Vec<SpeakerTurn> {
    let mut turns: Vec<SpeakerTurn> = Vec::new();
    let mut last_speaker: Option<usize> = None;

    for seg in segments {
        if seg.speaker == last_speaker && seg.speaker.is_some() {
            if let Some(last_turn) = turns.last_mut() {
                last_turn.text.push(' ');
                last_turn.text.push_str(seg.text.trim());
                continue;
            }
        }

        last_speaker = seg.speaker;
        turns.push(SpeakerTurn {
            text: seg.text.trim().to_string(),
            start: seg.start,
        });
    }

    turns
}

// ------------------------------------------------------------
// Main logic
// ------------------------------------------------------------

/// Reject invalid flag combinations and values.
fn validate_args(args: &ResolvedArgs) -> Result<()> {
    if args.diarize_only && args.tokens {
        return Err(eyre::eyre!("--tokens cannot be used with --diarize-only"));
    }

    if args.tokens && !args.json {
        return Err(eyre::eyre!("--tokens requires --json"));
    }

    if args.chunk_duration <= OVERLAP_DURATION {
        return Err(eyre::eyre!(
            "--chunk-duration must be more than {} seconds",
            OVERLAP_DURATION
        ));
    }

    let quantization = args.quantization.to_lowercase();
    if quantization != "int8" && quantization != "none" {
        return Err(eyre::eyre!(
            "Invalid quantization '{}'. Use 'int8' or 'none'",
            args.quantization
        ));
    }

    Ok(())
}

/// Speaker segments sorted by start time (then speaker), as output spans.
fn speaker_spans(mut segs: Vec<SpeakerSegment>) -> Vec<SpeakerSpan> {
    segs.sort_by_key(|s| (s.start, s.speaker_id));
    segs.iter().map(SpeakerSpan::from_segment).collect()
}

/// `--diarize-only`: run the diarizer alone (the ASR model is never
/// downloaded or loaded) and output the speaker segments.
fn run_diarize_only(
    args: &ResolvedArgs,
    audio_path: &Path,
    filename: &str,
    start_time: Instant,
) -> Result<()> {
    let debug = args.debug;

    status!(debug, "Loading audio...");
    let audio_samples = load_audio_native(audio_path, debug)?;
    let duration = audio_samples.len() as f32 / SAMPLE_RATE as f32;
    status!(
        debug,
        "Loaded {:.1}s of audio ({} samples)",
        duration,
        audio_samples.len()
    );

    if !args.quiet {
        eprintln!("Diarizing {} of {:.0}s...", filename, duration);
    }

    let total_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let spans = speaker_spans(run_diarization(audio_samples, total_threads, debug)?);

    if args.quiet {
        return Ok(());
    }

    if args.json {
        for span in &spans {
            println!("{}", serde_json::to_string(span)?);
        }
        std::io::stdout().flush()?;
    } else {
        let separator = "=============================================";
        let lines: Vec<String> = spans.iter().map(SpeakerSpan::to_line).collect();

        eprintln!();
        eprintln!("{}", separator);
        eprintln!();
        for line in &lines {
            println!("{}", line);
        }
        eprintln!();
        eprintln!("{}", separator);

        copy_to_clipboard(&lines.join("\n"));
        eprint!(
            "\nDiarized in {:.2}s, speaker segments copied to clipboard.",
            start_time.elapsed().as_secs_f32()
        );
    }

    Ok(())
}

fn run(args: &ResolvedArgs) -> Result<()> {
    let start_time = Instant::now();

    let audio_path = Path::new(&args.audio_file);
    if !audio_path.exists() {
        return Err(eyre::eyre!("Audio file not found: {}", args.audio_file));
    }

    validate_args(args)?;
    let quantization = args.quantization.to_lowercase();

    let debug = args.debug;

    let filename = audio_path
        .file_name()
        .map(|f| f.to_string_lossy().to_string())
        .unwrap_or_else(|| args.audio_file.clone());

    if args.diarize_only {
        return run_diarize_only(args, audio_path, &filename, start_time);
    }

    status!(
        debug,
        "Using model: {} with quantization: {}",
        args.model,
        quantization
    );
    let model_dir = ensure_model_files(&args.model, &quantization, debug)
        .wrap_err("Failed to download model files")?;

    status!(debug, "Loading audio...");
    let audio_samples = load_audio_native(audio_path, debug)?;
    let duration = audio_samples.len() as f32 / SAMPLE_RATE as f32;
    status!(
        debug,
        "Loaded {:.1}s of audio ({} samples)",
        duration,
        audio_samples.len()
    );

    if !args.quiet {
        eprintln!("Transcribing {} of {:.0}s...", filename, duration);
    }

    let separator = "=============================================";

    let is_json = args.json;
    let use_timestamps = args.timestamps;
    let chunk_duration = args.chunk_duration;
    let quiet = args.quiet;

    let total_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);

    // When diarizing, run diarization and transcription in parallel to cut wall time.
    // When not diarizing, run transcription with streaming output.
    // Create the shared ONNX Runtime environment up front, before any threads.
    exec_config(total_threads)?;

    let (speaker_segments, mut segments) = if args.diarize {
        let audio_for_diarize = audio_samples.clone();
        let half_threads = (total_threads / 2).max(1);

        status!(
            debug,
            "Running diarization and transcription in parallel..."
        );

        let result: Result<(Vec<SpeakerSegment>, Vec<Segment>)> = std::thread::scope(|s| {
            let diarize_handle = s.spawn(|| -> Result<Vec<SpeakerSegment>> {
                run_diarization(audio_for_diarize, half_threads, debug)
            });

            let transcribe_handle = s.spawn(|| -> Result<Vec<Segment>> {
                status!(debug, "Loading model...");
                let mut parakeet =
                    ParakeetTDT::from_pretrained(&model_dir, Some(exec_config(half_threads)?))
                    .wrap_err("Failed to load Parakeet TDT model")?;

                status!(debug, "Transcribing...");
                transcribe_with_chunking(
                    &mut parakeet,
                    audio_samples,
                    chunk_duration,
                    args.tokens,
                    None,
                )
            });

            let speaker_segs = diarize_handle
                .join()
                .map_err(|_| eyre::eyre!("Diarization thread panicked"))??;
            let transcript_segs = transcribe_handle
                .join()
                .map_err(|_| eyre::eyre!("Transcription thread panicked"))??;

            Ok((speaker_segs, transcript_segs))
        });

        let (speaker_segs, transcript_segs) = result?;
        (Some(speaker_segs), transcript_segs)
    } else {
        status!(debug, "Loading model...");
        let mut parakeet = ParakeetTDT::from_pretrained(&model_dir, Some(exec_config(total_threads)?))
            .wrap_err("Failed to load Parakeet TDT model")?;

        status!(debug, "Transcribing...");

        let will_chunk = duration > chunk_duration;
        if !is_json && !quiet && will_chunk {
            eprintln!();
            eprintln!("{}", separator);
            eprintln!();
        }
        let mut stream_cb = |segments: &[Segment]| {
            if quiet {
                return;
            }
            for seg in segments {
                if is_json {
                    if let Ok(json) = serde_json::to_string(seg) {
                        println!("{}", json);
                    }
                } else if use_timestamps {
                    println!("{} {}", format_timestamp(seg.start), seg.text);
                } else {
                    println!("{}", seg.text);
                }
            }
            let _ = std::io::stdout().flush();
        };

        let segs = transcribe_with_chunking(
            &mut parakeet,
            audio_samples,
            chunk_duration,
            args.tokens,
            Some(&mut stream_cb),
        )?;

        if !is_json && !quiet && will_chunk {
            eprintln!();
            eprintln!("{}", separator);
        }

        (None, segs)
    };

    // For short files the streaming callback isn't invoked, so finalize and output here
    let was_chunked = duration > args.chunk_duration;
    if !was_chunked {
        finalize_segments(&mut segments);
    }

    // Assign speaker labels to segments when diarizing
    if args.diarize {
        let speaker_segs = speaker_segments.as_ref().unwrap();
        let speakers = assign_speakers(&segments, speaker_segs);
        for (seg, speaker) in segments.iter_mut().zip(speakers.iter()) {
            seg.speaker = *speaker;
        }
    }

    if !quiet {
        if args.diarize && !args.json {
            let turns = group_by_speaker(&segments);

            let lines: Vec<String> = turns
                .iter()
                .map(|t| {
                    if use_timestamps {
                        format!("{} - {}", format_timestamp(t.start), t.text)
                    } else {
                        format!("- {}", t.text)
                    }
                })
                .collect();

            eprintln!();
            eprintln!("{}", separator);
            eprintln!();
            for line in &lines {
                println!("{}", line);
            }
            eprintln!();
            eprintln!("{}", separator);

            copy_to_clipboard(&lines.join("\n"));
            eprint!(
                "\nTranscribed in {:.2}s, transcript copied to clipboard.",
                start_time.elapsed().as_secs_f32()
            );
        } else if args.json {
            // Diarize path doesn't stream (callback is None), so segments are
            // always available here regardless of chunking.
            if !was_chunked || args.diarize {
                for segment in &segments {
                    println!("{}", serde_json::to_string(segment)?);
                }
                std::io::stdout().flush()?;
            }
        } else {
            let transcript = build_transcript(&segments, use_timestamps);
            if !was_chunked || args.diarize {
                eprintln!();
                eprintln!("{}", separator);
                eprintln!();
                println!("{}", transcript);
                eprintln!();
                eprintln!("{}", separator);
            }
            copy_to_clipboard(&transcript);
            eprint!(
                "\nTranscribed in {:.2}s, transcript copied to clipboard.",
                start_time.elapsed().as_secs_f32()
            );
        }
    }

    Ok(())
}

fn wait_for_keypress() {
    eprint!(" Press any key to close...");
    let _ = std::io::stderr().flush();
    let _ = std::io::stdin().read(&mut [0u8]);
}

fn main() {
    let args = Args::parse();

    // No audio file → enter settings wizard
    if args.audio_file.is_none() {
        if let Err(e) = run_settings_wizard() {
            eprintln!("ERROR: {:#}", e);
        }
        wait_for_keypress();
        return;
    }

    let config = load_config();

    if args.benchmark {
        run_benchmark(&args, &config);
        return;
    }

    let resolved = ResolvedArgs::from_args_and_config(&args, &config);
    let marker_path = resolved.completion_marker.clone();
    let is_json = resolved.json;

    let result = run(&resolved);

    // Always write completion marker if specified (even on error)
    if let Some(ref path) = marker_path {
        let _ = fs::write(path, "done\n");
    }

    if let Err(e) = result {
        eprintln!("ERROR: {:#}", e);
        if !is_json {
            wait_for_keypress();
        }
        std::process::exit(1);
    }

    if !is_json {
        wait_for_keypress();
    }
}

fn run_benchmark(args: &Args, config: &SavedConfig) {
    let mut base = ResolvedArgs::from_args_and_config(args, config);
    base.json = false;
    base.timestamps = false;
    base.tokens = false;
    base.diarize = false;
    base.diarize_only = false;
    base.debug = false;
    base.completion_marker = None;
    base.quiet = true;

    let runs: Vec<(&str, ResolvedArgs)> = vec![
        ("(plain)", base.clone()),
        (
            "--timestamps",
            ResolvedArgs {
                timestamps: true,
                ..base.clone()
            },
        ),
        (
            "--diarize",
            ResolvedArgs {
                diarize: true,
                ..base.clone()
            },
        ),
        (
            "--diarize --timestamps",
            ResolvedArgs {
                diarize: true,
                timestamps: true,
                ..base.clone()
            },
        ),
        (
            "--json --tokens",
            ResolvedArgs {
                json: true,
                tokens: true,
                ..base.clone()
            },
        ),
        (
            "--json --tokens --diarize",
            ResolvedArgs {
                json: true,
                tokens: true,
                diarize: true,
                ..base.clone()
            },
        ),
        (
            "--diarize-only",
            ResolvedArgs {
                diarize_only: true,
                ..base
            },
        ),
    ];

    eprintln!();
    eprintln!("=== Benchmark: {} ===", runs[0].1.audio_file);
    eprintln!("Model: {} ({})", runs[0].1.model, runs[0].1.quantization);
    eprintln!();

    for (i, (label, resolved)) in runs.iter().enumerate() {
        eprint!(
            "Run {}/{}: {:.<40} ",
            i + 1,
            runs.len(),
            format!("{} ", label)
        );
        let _ = std::io::stderr().flush();

        let start = std::time::Instant::now();
        let result = run(resolved);
        let elapsed = start.elapsed().as_secs_f32();

        match result {
            Ok(()) => eprintln!("{:.2}s", elapsed),
            Err(e) => eprintln!("ERROR: {:#}", e),
        };
    }

    eprintln!();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_clean_initials() {
        // The trailing "." comes as a separate segment (handled by merge_orphaned_punctuation)
        assert_eq!(clean_segment_text("Washington, D .C"), "Washington, D.C");
        assert_eq!(clean_segment_text("the U .S .A"), "the U.S.A");
    }

    #[test]
    fn test_clean_digit_separator() {
        assert_eq!(
            clean_segment_text("$30 ,000 difference"),
            "$30,000 difference"
        );
        assert_eq!(clean_segment_text("$1 ,000 ,000"), "$1,000,000");
    }

    #[test]
    fn test_clean_no_false_positives() {
        // Space before period at end of sentence should stay
        assert_eq!(clean_segment_text("end of sentence ."), "end of sentence .");
        // Space before comma followed by a word should stay
        assert_eq!(clean_segment_text("hello , world"), "hello , world");
        // Normal text unchanged
        assert_eq!(clean_segment_text("hello world"), "hello world");
    }

    fn resolve(cli: &[&str], config: &SavedConfig) -> ResolvedArgs {
        let mut argv = vec!["parakeet-transcribe", "audio.wav"];
        argv.extend_from_slice(cli);
        ResolvedArgs::from_args_and_config(&Args::try_parse_from(argv).unwrap(), config)
    }

    #[test]
    fn test_diarize_only_counts_as_cli_flag() {
        let config = SavedConfig {
            timestamps: true,
            diarize: true,
            debug: true,
            ..SavedConfig::default()
        };

        // No flags: saved booleans apply
        let r = resolve(&[], &config);
        assert!(!r.diarize_only && r.diarize && r.timestamps && r.debug);

        // --diarize-only overrides the saved booleans like any other flag
        let r = resolve(&["--diarize-only"], &config);
        assert!(r.diarize_only);
        assert!(!r.diarize && !r.timestamps && !r.debug);
    }

    #[test]
    fn test_diarize_only_rejects_tokens() {
        let config = SavedConfig::default();

        let err = validate_args(&resolve(&["--diarize-only", "--json", "--tokens"], &config))
            .unwrap_err();
        assert!(err.to_string().contains("--diarize-only"));

        assert!(validate_args(&resolve(&["--diarize-only"], &config)).is_ok());
        assert!(validate_args(&resolve(&["--diarize-only", "--json"], &config)).is_ok());
        assert!(validate_args(&resolve(&["--tokens"], &config)).is_err());
        assert!(validate_args(&resolve(&["--json", "--tokens"], &config)).is_ok());
    }

    #[test]
    fn test_speaker_spans_output() {
        let segs = vec![
            SpeakerSegment {
                start: 16_000 * 75,
                end: 16_000 * 80,
                speaker_id: 0,
            },
            SpeakerSegment {
                start: 8_000,
                end: 16_000 * 12 + 4_000,
                speaker_id: 1,
            },
        ];
        let spans = speaker_spans(segs);

        // Sorted by start time
        assert_eq!(spans[0].speaker, 1);
        assert_eq!(spans[0].to_line(), "[00:00 - 00:12] Speaker 1");
        assert_eq!(spans[1].to_line(), "[01:15 - 01:20] Speaker 0");
        assert_eq!(
            serde_json::to_string(&spans[0]).unwrap(),
            r#"{"start":0.5,"end":12.25,"speaker":1}"#
        );
    }

    #[test]
    fn test_attach_space_tokens() {
        let tok = |text: &str, start: f32| parakeet_rs::TimedToken {
            text: text.to_string(),
            start,
            end: start + 0.1,
        };
        let raw = vec![
            tok(" prepared", 0.0),
            tok(",", 0.1),
            tok(" ", 0.2),
            tok("vers", 0.3),
            tok("us", 0.4),
            tok(" New", 0.5),
            tok(" ", 0.6),
            tok("Zealand", 0.7),
            tok(".", 0.8),
        ];
        let tokens = attach_space_tokens(raw);
        let texts: Vec<&str> = tokens.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(
            texts,
            [" prepared", ",", " vers", "us", " New", " Zealand", "."]
        );
        // Timestamps of the receiving token are kept
        assert_eq!(tokens[2].start, 0.3);

        let segments = group_tokens_into_sentences(tokens);
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].text, "prepared, versus New Zealand.");
    }

    fn timed(words: &[(&str, f32, f32)]) -> Vec<parakeet_rs::TimedToken> {
        words
            .iter()
            .map(|&(text, start, end)| parakeet_rs::TimedToken {
                text: text.to_string(),
                start,
                end,
            })
            .collect()
    }

    #[test]
    fn test_sentences_not_split_inside_numbers() {
        let tokens = timed(&[
            (" It", 0.0, 0.1),
            (" is", 0.1, 0.2),
            (" 3", 0.2, 0.3),
            (".", 0.3, 0.4),
            ("5", 0.4, 0.5),
            (".", 0.5, 0.6),
            (" Next", 0.7, 0.8),
            (".", 0.8, 0.9),
        ]);
        let segments = group_tokens_into_sentences(tokens.clone());
        let texts: Vec<&str> = segments.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(texts, ["It is 3.5.", "Next."]);

        // Only "It is 3.5." is known to be complete: "Next." may continue
        assert_eq!(complete_sentences_len(&tokens), 6);
        assert_eq!(complete_sentences_len(&tokens[..5]), 0);
    }

    #[test]
    fn test_choose_cut_prefers_widest_gap_near_middle() {
        // Overlap 105..120, middle 112.5, cuts considered within 112.5 ± 5.5
        let tokens = timed(&[
            (" one", 104.0, 104.3),
            (" two", 106.5, 106.7),   // 2.2s gap, but outside the window
            (" three", 107.2, 109.5), // 0.5s gap
            (" four", 110.5, 110.8),  // 1.0s gap: widest in the window
            ("teen", 110.8, 111.0),   // not a word start
            (" five", 111.2, 112.0),
            (" six", 112.1, 112.5),
        ]);
        let cut = choose_cut(&tokens, 105.0, 120.0);
        assert!((cut - 110.0).abs() < 1e-4, "cut = {cut}");

        // No words in the window: fall back to the middle
        assert_eq!(choose_cut(&tokens[..1], 105.0, 120.0), 112.5);
    }

    #[test]
    fn test_chunk_duration_must_exceed_overlap() {
        let config = SavedConfig::default();
        assert!(validate_args(&resolve(&["--chunk-duration", "15"], &config)).is_err());
        assert!(validate_args(&resolve(&["--chunk-duration", "30"], &config)).is_ok());
    }

    #[test]
    fn test_merge_orphaned_punctuation() {
        let mut segments = vec![
            Segment {
                text: "Washington, D.C".to_string(),
                start: 0.0,
                end: 1.0,
                speaker: None,
                tokens: None,
            },
            Segment {
                text: ".".to_string(),
                start: 1.0,
                end: 1.1,
                speaker: None,
                tokens: None,
            },
            Segment {
                text: "Next sentence.".to_string(),
                start: 1.1,
                end: 2.0,
                speaker: None,
                tokens: None,
            },
        ];
        merge_orphaned_punctuation(&mut segments);
        assert_eq!(segments.len(), 2);
        assert_eq!(segments[0].text, "Washington, D.C.");
        assert_eq!(segments[0].end, 1.1);
        assert_eq!(segments[1].text, "Next sentence.");
    }
}

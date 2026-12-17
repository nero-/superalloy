pub mod grammar;
pub mod parser;
pub mod template;
pub mod tokenizer;
pub mod vision;

pub use grammar::{validate_value_against_schema, CompiledGrammar};
pub use parser::{
    detect_output_start, is_tml_contract, OutputStart, ParsedToolCall, ParserDelta, StopConfig,
    StreamingOutputParser, MAX_STRING_STOPS, MAX_STRING_STOPS_TOTAL_BYTES, MAX_TOKEN_STOP_LEN,
    MAX_TOKEN_STOP_SEQUENCES, MAX_TOOL_ENVELOPE_BYTES, MAX_TOTAL_TOOL_BYTES,
};
pub use template::{ChatMessage, ChatTemplate, MessageCut, RenderedPrompt};
pub use tokenizer::{read_verified_asset, NativeTokenizer};
pub use vision::{
    apply_exif_orientation, decode_base64_bounded, decode_bmp, decode_image_bytes, decode_jpeg,
    decode_png, pack_image_data_uris, pack_raw_images, parse_image_data_uri,
    parse_jpeg_exif_orientation, resize_rgb_bilinear, PackedVisionInput, RgbImage,
    DEFAULT_PATCH_SIZE, MAX_IMAGE_DIMENSION, MAX_IMAGE_PIXELS, MAX_RAW_IMAGE_BYTES,
};

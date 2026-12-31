// Copied from oculante, https://github.com/woelper/oculante (src/utils.rs).
// Copyright (c) 2020 Johann Woelper. MIT license, full text in NOTICE.

mod loader;

use std::panic::{self, AssertUnwindSafe};
use std::path::Path;

use image::DynamicImage;

pub(crate) use loader::{
    JPEG_MEMORY, RAW_EXTENSIONS, check_dimensions, jxl_builder, raf_jpeg, read_exif,
};
pub use loader::{open_image, orientation, reorient};

pub fn decode(path: &Path) -> anyhow::Result<DynamicImage> {
    // quickraw and others index into buffers at offsets read from the file
    panic::catch_unwind(AssertUnwindSafe(|| open_image(path))).unwrap_or_else(|payload| {
        Err(anyhow::anyhow!(
            "decoder panicked on {}: {}",
            path.display(),
            panic_message(payload.as_ref())
        ))
    })
}

pub(crate) fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(ToString::to_string)
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_default()
}

#[cfg(test)]
pub(crate) mod tests {
    use std::path::{Path, PathBuf};

    use image::GenericImageView;
    use sha2::{Digest, Sha256};

    use super::decode;

    const FIXTURES: &[(&str, (u32, u32))] = &[
        ("jpeg.jpg", (64, 48)),
        ("orientation-6.jpg", (48, 64)),
        ("png.png", (60, 44)),
        ("webp.webp", (56, 40)),
        ("gif.gif", (52, 36)),
        ("tiff.tif", (48, 32)),
        ("heic.heic", (68, 52)),
        ("avif.avif", (70, 54)),
        ("jxl.jxl", (74, 58)),
        ("dng.dng", (80, 60)),
        ("dng-orientation-6.dng", (56, 84)),
    ];

    fn fixture(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name)
    }

    fn sha256(path: &Path) -> Vec<u8> {
        Sha256::digest(std::fs::read(path).unwrap()).to_vec()
    }

    #[test]
    fn decodes_every_format_at_its_size() {
        for (name, dimensions) in FIXTURES {
            let image = decode(&fixture(name)).unwrap_or_else(|e| panic!("{name}: {e:#}"));
            assert_eq!(image.dimensions(), *dimensions, "{name}");
        }
    }

    #[test]
    fn decoding_leaves_fixtures_unchanged() {
        for (name, _) in FIXTURES {
            let path = fixture(name);
            let before = sha256(&path);
            decode(&path).unwrap();
            assert_eq!(sha256(&path), before, "{name}");
        }
    }

    #[test]
    fn wrong_extension_is_decoded_by_content() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("png.jpg");
        std::fs::copy(fixture("png.png"), &path).unwrap();
        assert_eq!(decode(&path).unwrap().dimensions(), (60, 44));
    }

    #[test]
    fn unreadable_file_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("broken.jpg");
        std::fs::write(&path, b"not an image").unwrap();
        assert!(decode(&path).is_err());
    }

    fn crc32(data: &[u8]) -> u32 {
        let mut crc = !0u32;
        for &byte in data {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                crc = if crc & 1 == 1 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }

    fn png_header(width: u32, height: u32, depth: u8, color: u8) -> Vec<u8> {
        let mut ihdr = b"IHDR".to_vec();
        ihdr.extend(width.to_be_bytes());
        ihdr.extend(height.to_be_bytes());
        ihdr.extend([depth, color, 0, 0, 0]);
        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        png.extend(13u32.to_be_bytes());
        png.extend(&ihdr);
        png.extend(crc32(&ihdr).to_be_bytes());
        for chunk in [&b"IDAT"[..], b"IEND"] {
            png.extend(0u32.to_be_bytes());
            png.extend(chunk);
            png.extend(crc32(chunk).to_be_bytes());
        }
        png
    }

    fn huge_jpeg() -> Vec<u8> {
        let mut jpeg = std::fs::read(fixture("jpeg.jpg")).unwrap();
        let sof = jpeg.windows(2).position(|w| w == [0xFF, 0xC0]).unwrap();
        jpeg[sof + 5..sof + 9].copy_from_slice(&[0xFF; 4]);
        jpeg
    }

    fn huge_tiff() -> Vec<u8> {
        let mut tiff = b"II\x2a\x00\x08\x00\x00\x00".to_vec();
        let entries: [(u16, u16, u32); 8] = [
            (256, 4, 65535),
            (257, 4, 65535),
            (258, 3, 8),
            (259, 3, 1),
            (262, 3, 1),
            (273, 4, 8),
            (278, 4, 65535),
            (279, 4, 1),
        ];
        tiff.extend(u16::try_from(entries.len()).unwrap().to_le_bytes());
        for (tag, kind, value) in entries {
            tiff.extend(tag.to_le_bytes());
            tiff.extend(kind.to_le_bytes());
            tiff.extend(1u32.to_le_bytes());
            tiff.extend(value.to_le_bytes());
        }
        tiff.extend(0u32.to_le_bytes());
        tiff
    }

    #[test]
    fn oversized_header_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        for (name, bytes) in [
            ("huge.png", png_header(65535, 65535, 8, 6)),
            // 4 bytes per pixel overflow a u64 to exactly the limit
            ("overflow.png", png_header(0x6000_0000, 0xAAAA_AAAB, 8, 0)),
            // within the limit at 4 bytes per pixel, twice over it at 8
            ("rgba16.png", png_header(23170, 23170, 16, 6)),
            ("huge.jpg", huge_jpeg()),
            ("huge.tif", huge_tiff()),
        ] {
            let path = dir.path().join(name);
            std::fs::write(&path, bytes).unwrap();
            let error = decode(&path).expect_err(name);
            assert!(format!("{error:#}").contains("limit"), "{name}: {error:#}");
        }
    }

    /// 64x64 progressive 4:4:4 JPEG with 16000x16000 in its header.
    pub(crate) fn huge_progressive_jpeg() -> Vec<u8> {
        let mut compressor = turbojpeg::Compressor::new().unwrap();
        compressor.set_progressive(true).unwrap();
        compressor.set_subsamp(turbojpeg::Subsamp::None).unwrap();
        let mut jpeg = compressor
            .compress_to_vec(turbojpeg::Image {
                pixels: &[128; 64 * 64 * 3],
                width: 64,
                pitch: 64 * 3,
                height: 64,
                format: turbojpeg::PixelFormat::RGB,
            })
            .unwrap();
        let sof = jpeg.windows(2).position(|w| w == [0xFF, 0xC2]).unwrap();
        let side = 16000u16.to_be_bytes();
        jpeg[sof + 5..sof + 9].copy_from_slice(&[side, side].concat());
        jpeg
    }

    /// The `dng.dng` fixture with `jpeg` as its preview.
    fn dng_with_preview(jpeg: &[u8]) -> Vec<u8> {
        let mut dng = std::fs::read(fixture("dng.dng")).unwrap();
        // StripByteCounts, one LONG
        let entry = [0x17, 0x01, 4, 0, 1, 0, 0, 0];
        let length = dng.windows(8).position(|w| w == entry).unwrap() + 8;
        let preview = dng.windows(3).position(|w| w == [0xFF, 0xD8, 0xFF]);
        dng.truncate(preview.unwrap());
        dng[length..length + 4].copy_from_slice(&u32::try_from(jpeg.len()).unwrap().to_le_bytes());
        dng.extend(jpeg);
        dng
    }

    fn assert_over_limit(name: &str, bytes: &[u8]) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(name);
        std::fs::write(&path, bytes).unwrap();
        let error = decode(&path).map(|_| ()).expect_err(name);
        assert!(
            format!("{error:#}").contains("16000x16000 is larger than the decode limit"),
            "{name}: {error:#}"
        );
    }

    #[test]
    fn oversized_progressive_jpeg_is_an_error() {
        assert_over_limit("huge.jpg", &huge_progressive_jpeg());
    }

    #[test]
    fn oversized_jpeg_detected_as_jpeg_ls_is_an_error() {
        let mut jpeg = huge_progressive_jpeg();
        // an empty segment that makes it look like JPEG-LS, which `image` skips
        jpeg.splice(2..2, [0xFF, 0xF7, 0, 2]);
        assert_over_limit("huge.jpg", &jpeg);
    }

    #[test]
    fn oversized_raw_preview_is_an_error() {
        assert_over_limit("huge.dng", &dng_with_preview(&huge_progressive_jpeg()));
    }

    #[test]
    fn jxl_extra_channel_is_ignored() {
        let image = decode(&fixture("jxl-extra.jxl")).unwrap();
        let expected = image::RgbImage::from_pixel(64, 64, image::Rgb([200, 100, 50]));
        assert!(image.as_rgb8() == Some(&expected));
    }

    #[test]
    fn decoder_panic_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("truncated.dng");
        let dng = std::fs::read(fixture("dng.dng")).unwrap();
        std::fs::write(&path, &dng[..dng.len() - 100]).unwrap();
        let error = decode(&path).unwrap_err();
        assert!(format!("{error:#}").contains("panicked"), "{error:#}");
    }
}

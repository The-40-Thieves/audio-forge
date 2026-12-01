//! RIFF/RF64 container chunk decoders for ADM BWF (`fmt `, `ds64`, `chna`, `axml`).

use std::io::{Read, Seek, SeekFrom};

use crate::adm_bwf::AdmBwfInfo;
use crate::adm_defs::ChnaAudioId;
use crate::adm_xml::{ParsedAxml, parse_adm_axml_document};
use crate::{ForgeError, Result};

const MAX_CHNA_BYTES: usize = 1024 * 1024;
const MAX_AXML_BYTES: usize = 16 * 1024 * 1024;

pub(crate) fn adm_err(origin: &str, message: impl std::fmt::Display) -> ForgeError {
    ForgeError::AudioIo {
        path: origin.to_string(),
        message: message.to_string(),
    }
}

pub(crate) fn read_exact_arr<const N: usize, R: Read>(
    r: &mut R,
    origin: &str,
    what: &str,
) -> Result<[u8; N]> {
    let mut buf = [0_u8; N];
    r.read_exact(&mut buf)
        .map_err(|e| adm_err(origin, format!("Truncated {what}: {e}")))?;
    Ok(buf)
}

fn read_bounded_chunk<R: Read>(
    r: &mut R,
    size: u64,
    cap: usize,
    origin: &str,
    id: &str,
) -> Result<Vec<u8>> {
    if size > cap as u64 {
        return Err(adm_err(
            origin,
            format!("RIFF '{id}' chunk ({size} bytes) exceeds {cap}-byte cap"),
        ));
    }
    let mut buf = vec![0_u8; size as usize];
    r.read_exact(&mut buf)
        .map_err(|e| adm_err(origin, format!("Truncated RIFF '{id}' chunk: {e}")))?;
    Ok(buf)
}

fn parse_fmt_chunk(buf: &[u8], info: &mut AdmBwfInfo, origin: &str) -> Result<()> {
    if buf.len() < 16 {
        return Err(adm_err(origin, "RIFF 'fmt ' chunk shorter than 16 bytes"));
    }
    info.audio_format = u16::from_le_bytes([buf[0], buf[1]]);
    info.channels = u16::from_le_bytes([buf[2], buf[3]]);
    info.sample_rate = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
    info.bits_per_sample = u16::from_le_bytes([buf[14], buf[15]]);
    if info.audio_format == 0xFFFE && buf.len() >= 20 {
        let valid_bits = u16::from_le_bytes([buf[18], buf[19]]);
        if valid_bits > 0 {
            info.bits_per_sample = valid_bits;
        }
    }
    Ok(())
}

fn parse_ds64_data_size(buf: &[u8], origin: &str) -> Result<Option<u64>> {
    if buf.len() < 28 {
        return Err(adm_err(origin, "RF64 'ds64' chunk shorter than 28 bytes"));
    }
    let data_size = u64::from_le_bytes(buf[8..16].try_into().unwrap_or([0; 8]));
    Ok((data_size > 0).then_some(data_size))
}

fn parse_axml_chunk(
    buf: &[u8],
    info: &mut AdmBwfInfo,
    parsed_out: &mut Option<ParsedAxml>,
    origin: &str,
) -> Result<()> {
    let xml = std::str::from_utf8(buf)
        .map_err(|e| adm_err(origin, format!("Invalid UTF-8 in ADM 'axml' chunk: {e}")))?;
    info.has_axml = true;
    match parse_adm_axml_document(xml) {
        Ok(parsed) => {
            info.adm_programmes = parsed.programmes.len();
            info.adm_contents = parsed.contents.len();
            info.adm_objects = parsed.objects.len();
            info.adm_track_uids = parsed.track_uids.len();
            info.binaural_render_modes = parsed.binaural_modes.clone();
            *parsed_out = Some(parsed);
        }
        Err(msg) => info.metadata_errors.push(msg),
    }
    Ok(())
}

fn trim_chna_ascii(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).trim().to_string()
}

fn parse_chna_chunk(buf: &[u8], info: &mut AdmBwfInfo, origin: &str) -> Result<()> {
    if buf.len() < 4 {
        return Err(adm_err(origin, "RIFF 'chna' chunk shorter than 4 bytes"));
    }
    info.has_chna = true;
    info.chna_tracks = u16::from_le_bytes([buf[0], buf[1]]);
    info.chna_uids = u16::from_le_bytes([buf[2], buf[3]]);
    let expected = 4 + usize::from(info.chna_uids) * 40;
    if buf.len() < expected {
        info.metadata_errors.push(format!(
            "chna chunk declares {} UIDs ({} bytes needed) but chunk has {} bytes",
            info.chna_uids,
            expected,
            buf.len()
        ));
        return Ok(());
    }
    info.chna_entries.clear();
    for idx in 0..usize::from(info.chna_uids) {
        let rec = &buf[4 + idx * 40..4 + (idx + 1) * 40];
        let track_index = u16::from_le_bytes([rec[0], rec[1]]);
        info.chna_entries.push(ChnaAudioId {
            track_index,
            uid: trim_chna_ascii(&rec[2..14]),
            track_ref: trim_chna_ascii(&rec[14..28]),
            pack_ref: trim_chna_ascii(&rec[28..39]),
        });
    }
    Ok(())
}

fn skip_chunk_payload<R: Seek>(reader: &mut R, size: u64, origin: &str, id: &str) -> Result<()> {
    let offset = i64::try_from(size).map_err(|_| {
        adm_err(
            origin,
            format!("RIFF '{id}' chunk size {size} overflows i64"),
        )
    })?;
    reader
        .seek(SeekFrom::Current(offset))
        .map_err(|e| adm_err(origin, format!("Failed seeking past RIFF '{id}': {e}")))?;
    Ok(())
}

pub(crate) fn handle_adm_chunk<R: Read + Seek>(
    reader: &mut R,
    chunk_id: &[u8; 4],
    chunk_size: u64,
    info: &mut AdmBwfInfo,
    parsed_axml: &mut Option<ParsedAxml>,
    ds64_data_size: &mut Option<u64>,
    origin: &str,
) -> Result<()> {
    match chunk_id {
        b"fmt " => {
            let buf = read_bounded_chunk(reader, chunk_size, 4096, origin, "fmt ")?;
            parse_fmt_chunk(&buf, info, origin)
        }
        b"ds64" => {
            let buf = read_bounded_chunk(reader, chunk_size, 65_536, origin, "ds64")?;
            *ds64_data_size = parse_ds64_data_size(&buf, origin)?;
            Ok(())
        }
        b"bext" => {
            info.has_bext = true;
            skip_chunk_payload(reader, chunk_size, origin, "bext")
        }
        b"chna" => {
            let buf = read_bounded_chunk(reader, chunk_size, MAX_CHNA_BYTES, origin, "chna")?;
            parse_chna_chunk(&buf, info, origin)
        }
        b"axml" => {
            let buf = read_bounded_chunk(reader, chunk_size, MAX_AXML_BYTES, origin, "axml")?;
            parse_axml_chunk(&buf, info, parsed_axml, origin)
        }
        _ => skip_chunk_payload(
            reader,
            chunk_size,
            origin,
            &String::from_utf8_lossy(chunk_id),
        ),
    }
}

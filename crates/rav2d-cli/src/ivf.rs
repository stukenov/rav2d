use std::io::{self, Read};

const IVF_HEADER_SIZE: usize = 32;
const IVF_FRAME_HEADER_SIZE: usize = 12;

pub struct IvfHeader {
    pub width: u32,
    pub height: u32,
    pub timebase_num: u32,
    pub timebase_den: u32,
    pub num_frames: u32,
}

pub fn read_header<R: Read>(reader: &mut R) -> io::Result<IvfHeader> {
    let mut buf = [0u8; IVF_HEADER_SIZE];
    reader.read_exact(&mut buf)?;

    if &buf[0..4] != b"DKIF" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "not an IVF file",
        ));
    }

    let codec = &buf[8..12];
    if codec != b"AV02" && codec != b"AV01" && codec != b"av02" && codec != b"av01" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "unsupported codec: {:?}",
                std::str::from_utf8(codec).unwrap_or("?")
            ),
        ));
    }

    Ok(IvfHeader {
        width: u16::from_le_bytes([buf[12], buf[13]]) as u32,
        height: u16::from_le_bytes([buf[14], buf[15]]) as u32,
        timebase_num: u32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]),
        timebase_den: u32::from_le_bytes([buf[20], buf[21], buf[22], buf[23]]),
        num_frames: u32::from_le_bytes([buf[24], buf[25], buf[26], buf[27]]),
    })
}

pub struct IvfFrame {
    pub data: Vec<u8>,
}

/// Larger than any real compressed frame; a size field past it is a corrupt
/// file, and trusting it would mean allocating up to 4 GiB up front.
const MAX_FRAME_SIZE: usize = 256 << 20;

pub fn read_frame<R: Read>(reader: &mut R) -> io::Result<Option<IvfFrame>> {
    let mut hdr = [0u8; IVF_FRAME_HEADER_SIZE];
    // EOF is clean only before the first byte of a frame header.
    match reader.read_exact(&mut hdr[..1]) {
        Ok(()) => reader.read_exact(&mut hdr[1..])?,
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }

    let size = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as usize;
    if size > MAX_FRAME_SIZE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("IVF frame of {size} bytes, the file is corrupt"),
        ));
    }

    let mut data = vec![0u8; size];
    reader.read_exact(&mut data)?;

    Ok(Some(IvfFrame { data }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_frame_boundary_is_clean_eof() {
        let mut frame = [0u8; IVF_FRAME_HEADER_SIZE + 1];
        frame[0] = 1;
        frame[IVF_FRAME_HEADER_SIZE] = 42;
        for len in 1..frame.len() {
            assert_eq!(
                read_frame(&mut &frame[..len]).err().map(|e| e.kind()),
                Some(io::ErrorKind::UnexpectedEof),
                "truncated at byte {len}"
            );
        }
        let mut input = &frame[..];
        assert_eq!(read_frame(&mut input).unwrap().unwrap().data, [42]);
        assert!(read_frame(&mut input).unwrap().is_none());
    }
}

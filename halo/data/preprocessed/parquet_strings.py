"""Parallel Snappy decoding for a large, flat string column in one Parquet row group."""

import struct
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow as pa


def _header(data):
    """Read the compact Thrift subset used by a V1 DataPageHeader, including optional statistics."""
    pos = 0

    def unsigned():
        nonlocal pos
        value = 0
        for shift in range(0, 70, 7):
            byte = data[pos]
            pos += 1
            value |= (byte & 127) << shift
            if byte < 128:
                return value
        raise ValueError("Invalid varint")

    def fields(depth):
        nonlocal pos
        number = 0
        record = {}
        while tag := data[pos]:
            pos += 1
            if not tag >> 4:
                raise ValueError("Non-incremental field number")
            number += tag >> 4
            kind = tag & 15
            if kind in (1, 2):
                value = kind == 1
            elif kind in (4, 5, 6):
                encoded = unsigned()
                value = (encoded >> 1) ^ -(encoded & 1)
            elif kind == 8:
                # Skip a binary min/max in the statistics.
                size = unsigned()
                pos += size
                value = None
            elif kind == 12 and depth < 2:
                value = fields(depth + 1)
            else:
                raise ValueError("Unsupported page header")
            record[number] = value
        pos += 1
        return record

    return fields(0), pos


def _pages(buf, col):
    """Leave an initial run of dictionary pages to the standard reader."""
    at = col.data_page_offset
    end = (col.dictionary_page_offset if col.has_dictionary_page else at) + col.total_compressed_size
    if not 0 <= at < end <= len(buf):
        raise ValueError("Invalid column extent")
    prefix = rows = total = 0
    pages = []
    while at < end:
        h, size = _header(buf[at : min(end, at + 65536)])
        page = h[5]
        count, encoding = page[1], page[2]
        at += size
        rows += count
        total += h[2]
        if (
            h[1] != 0  # DATA_PAGE v1
            or 4 in h  # CRC
            or not 0 < count <= col.num_values
            or not 0 < h[3] <= end - at
            or not 0 < h[2] <= 64 << 20
            or total > min(col.total_uncompressed_size, 512 << 20)
            or rows > col.num_values
            or page[3] != 3  # RLE definition levels
        ):
            raise ValueError("Unsupported V1 page")
        if encoding in (2, 8) and not pages:
            prefix += count
        elif encoding == 0 and len(pages) < 4096:  # PLAIN
            pages.append((buf[at : at + h[3]], h[2], count))
        else:
            raise ValueError("Non-plain page after dictionary")
        at += h[3]
    if rows != col.num_values or not pages:
        raise ValueError("Incomplete column")
    return prefix, pages


def _decode(page):
    """Decode only one all-present definition run and bounds-check every length before forming a view."""
    payload, size, count = page
    raw = pa.Codec("snappy").decompress(payload, size)
    # A nullable, flat column with no missing rows has one RLE run
    # (varint of count << 1, followed by the definition level one).
    run = bytearray()
    code = count << 1
    while code >= 128:
        run.append((code & 127) | 128)
        code >>= 7
    run.extend((code, 1))
    pos = 4 + len(run)
    if bytes(raw.slice(0, pos)) != struct.pack("<I", len(run)) + run:
        raise ValueError("Unsupported definition levels")
    starts = np.empty(count, np.int32)
    lengths = np.empty(count, np.int32)
    for i in range(count):
        length = struct.unpack_from("<I", raw, pos)[0]
        pos += 4
        if length > size - pos:
            raise ValueError("Invalid string length")
        starts[i], lengths[i] = pos, length
        pos += length
    if pos != size:
        raise ValueError("Unused page bytes")
    data = pa.Array.from_buffers(pa.uint8(), size, [None, raw])
    values = pa.ListViewArray.from_arrays(starts, lengths, data).flatten()
    offsets = np.empty(count + 1, dtype=np.int32)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])
    payload = values.buffers()[1]
    if payload is not None:
        payload = payload.slice(values.offset, len(values))
    result = pa.Array.from_buffers(pa.string(), count, [None, pa.py_buffer(offsets), payload])
    result.validate(full=True)
    return result


def read_strings(reader, source, workers):
    """Return a table or None to retry through Arrow. Never mix partial results from different readers."""
    meta = reader.metadata
    schema = reader.schema_arrow
    if (
        meta.num_row_groups != 1
        or not len(schema)
        or any("." in name for name in schema.names)
        or len(set(schema.names)) != len(schema)
        or meta.num_columns != len(schema)
    ):
        return None
    group = meta.row_group(0)
    i = max(range(len(schema)), key=lambda j: group.column(j).total_uncompressed_size)
    col = group.column(i)
    field = schema.field(i)
    if (
        col.compression != "SNAPPY"
        or col.total_uncompressed_size < 16 << 20
        or col.file_path
        or not field.nullable
        or meta.schema.column(i).max_definition_level != 1
        or meta.schema.column(i).max_repetition_level != 0
        or col.num_values != meta.num_rows
        or not col.is_stats_set
        or col.statistics.null_count != 0
    ):
        return None
    try:
        source.seek(0)
        prefix, pages = _pages(memoryview(source.read_buffer()).cast("B"), col)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = [pool.submit(_decode, page) for page in pages]
            chunks = []
            if prefix:
                batch = next(reader.iter_batches(batch_size=prefix, columns=[field.name], use_threads=False))
                if len(batch) != prefix:
                    return None
                chunks.append(batch.column(0))
            columns = [
                reader.read(columns=[name], use_threads=False).column(0) if j != i else None
                for j, name in enumerate(schema.names)
            ]
            chunks.extend(f.result() for f in pending)
        columns[i] = pa.chunked_array(chunks)
        return pa.Table.from_arrays(columns, schema=schema)
    except (
        IndexError,
        KeyError,
        ValueError,
        TypeError,
        OverflowError,
        StopIteration,
        struct.error,
        pa.ArrowException,
        OSError,
    ):
        return None

"""Character-based text chunking with overlap.

Source-agnostic: each service extracts text from its documents (PDF pages, Confluence
pages, ...) and wraps the pieces returned here with its own metadata.
"""


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into ~chunk_size character pieces that overlap by `overlap` characters.

    Instead of cutting blindly every N characters, it tries to end each chunk at a
    natural boundary (paragraph, line, sentence, then word) so chunks stay readable.

    Example with chunk_size=10, overlap=3:
        "abcdefghijklmno" -> ["abcdefghij", "hijklmno"]   (the "hij" part is shared)
    """
    # Overlap must be smaller than the chunk, otherwise we'd never move forward.
    if overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    # Short text fits in a single chunk; no splitting needed.
    if len(text) <= chunk_size:
        return [text]

    chunks, start = [], 0
    while start < len(text):
        # Tentative end of this chunk: chunk_size characters ahead (or end of text).
        end = min(start + chunk_size, len(text))

        # If we're not at the end of the text, try to move `end` back to a nicer break point.
        if end < len(text):
            window = text[start:end]
            # Try separators from "best" to "worst" boundary.
            for sep in ("\n\n", "\n", ". ", " "):
                pos = window.rfind(sep)
                # Only accept a break in the second half of the window, so chunks
                # don't become much smaller than chunk_size.
                if pos > chunk_size // 2:
                    end = start + pos + len(sep)
                    break

        # Save the chunk (trimmed of surrounding whitespace) if it isn't empty.
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        # Reached the end of the text: we're done.
        if end >= len(text):
            break

        # Start the next chunk `overlap` characters before this one ended, so
        # context crossing the boundary appears in both chunks.
        # max(..., start + 1) guarantees progress and prevents an infinite loop.
        start = max(end - overlap, start + 1)
    return chunks

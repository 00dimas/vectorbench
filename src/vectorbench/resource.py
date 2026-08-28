from __future__ import annotations

import sys
from typing import Optional


def peak_rss_mb() -> Optional[float]:
    """Peak resident set size of THIS process so far, in MB.

    For the embedded Chroma/Qdrant adapters this is a meaningful proxy for the vector DB's
    memory footprint, since they run in-process. For pgvector it only reflects the client, not
    the Postgres server — report that limitation alongside the number, don't hide it.

    `resource` is POSIX-only; on Windows this returns None rather than guessing.
    """
    if sys.platform == "win32":
        return None
    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return usage / (1024 * 1024) if sys.platform == "darwin" else usage / 1024

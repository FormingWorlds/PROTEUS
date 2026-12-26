"""Release of large tables that a run needs only at some steps."""

from __future__ import annotations

import ctypes
import logging
import sys
from contextlib import suppress

log = logging.getLogger('fwl.' + __name__)


def release_mantle_text_tables() -> int:
    """Release the PALEOS text tables that Zalmoxis keeps after it built the P-S tables.

    The initial adiabat and the P-S tables are built from them; a later step that builds P-S
    tables again reads them again. On Linux the C library keeps freed memory for the process,
    so ``malloc_trim`` returns it to the system before the atmosphere loads its own tables.

    Returns
    -------
    int
        Number of tables released.
    """
    from zalmoxis.eos_export import clear_table_cache

    released = clear_table_cache()
    if not released:
        return 0
    log.debug('Released %d mantle EOS text tables', released)
    if sys.platform.startswith('linux'):
        # musl has no malloc_trim (AttributeError); a static Python opens no library (OSError).
        with suppress(AttributeError, OSError):
            ctypes.CDLL(None).malloc_trim(0)
    return released

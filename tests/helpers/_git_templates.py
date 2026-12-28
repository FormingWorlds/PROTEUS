"""Git repositories that many tests start from, built once per test process and then copied."""

from __future__ import annotations

import copy
import functools
import os
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path


@functools.cache
def _store() -> tempfile.TemporaryDirectory:
    """Return the folder of all templates of this process; it is deleted when the process ends."""
    return tempfile.TemporaryDirectory(prefix='proteus-git-templates-')


def _copy_new(source: str, target: str) -> str:
    """Copy one file with its mode and times, and refuse to replace a file."""
    if os.path.lexists(target):
        raise FileExistsError(f'{target} is already there')
    return shutil.copy2(source, target)


def built_once(build: Callable) -> Callable:
    """Make ``build(folder, ...)`` run once for each set of arguments; every call gets a copy.

    The first call runs ``build`` in an empty folder outside every test. Each
    call copies what it made there into its own ``folder``, so a test can change
    its copy. Git writes the absolute path of the source of a clone into text
    files; the copy names its own folder there.

    Parameters
    ----------
    build : callable
        Function that fills the folder of its first argument. Its other
        arguments are hashable. Its result, for example commit hashes, does
        not depend on the path of the folder, and its links are relative.

    Returns
    -------
    callable
        Function with the arguments and the result of ``build``. The folder can
        exist and hold other files. It raises ``shutil.Error`` when a file of
        the template is already there.
    """

    @functools.cache
    def template(*args, **kwargs):
        folder = Path(tempfile.mkdtemp(dir=os.path.realpath(_store().name)))
        result = build(folder, *args, **kwargs)
        files = (Path(top) / name for top, _, names in os.walk(folder) for name in names)
        texts = {f.relative_to(folder): f.read_bytes() for f in files if not f.is_symlink()}
        with_path = [f for f, text in texts.items() if os.fsencode(folder) in text]
        return folder, result, with_path

    @functools.wraps(build)
    def copied(folder: Path, *args, **kwargs):
        source, result, with_path = template(*args, **kwargs)
        shutil.copytree(
            source, folder, symlinks=True, copy_function=_copy_new, dirs_exist_ok=True
        )
        for path in with_path:
            text = (folder / path).read_bytes()
            (folder / path).write_bytes(text.replace(os.fsencode(source), os.fsencode(folder)))
        return copy.deepcopy(result)

    return copied

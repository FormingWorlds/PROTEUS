"""Git repositories that many tests start from, built once per test process and then copied."""

from __future__ import annotations

import copy
import functools
import os
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path

# Made at import, before a test can redirect the temporary folder; deleted when the process ends.
_STORE = tempfile.TemporaryDirectory(prefix='proteus-git-templates-')


def _copy_new(source: str, target: str) -> str:
    """Copy one file with its mode and times, and refuse to replace a file."""
    if os.path.lexists(target):
        raise FileExistsError(f'{target} is already there')
    return shutil.copy2(source, target)


def built_once(build: Callable) -> Callable:
    """Make ``build(folder, ...)`` run once for each set of arguments; every call gets a copy.

    The first call runs ``build`` in an empty folder outside every test. Each
    call copies what it made there into its own ``folder``, so a test can change
    its copy. A file that holds the path of the folder, as git writes it for the
    source of a clone, names the folder of the copy instead.

    Copies of one build have the same commit hashes: pass a name as an argument,
    and commit it, when a test must tell two repositories apart. The files of a
    copy are new to git, so a plain ``git status`` rewrites ``.git/index``.

    Parameters
    ----------
    build : callable
        Function that fills the folder of its first argument. Its other
        arguments are hashable. Its result, for example commit hashes, does
        not depend on the path of the folder, and its links are relative.

    Returns
    -------
    callable
        Function with the arguments and the result of ``build``; the folder is
        positional, and can exist and hold other files. It raises ``shutil.Error`` when a file of
        the template is already there.
    """

    @functools.cache
    def template(*args, **kwargs):
        folder = Path(tempfile.mkdtemp(dir=os.path.realpath(_STORE.name)))
        result = build(folder, *args, **kwargs)
        files = (Path(top) / name for top, _, names in os.walk(folder) for name in names)
        prefix = os.fsencode(folder)
        with_path = [
            file.relative_to(folder)
            for file in files
            if not file.is_symlink() and prefix in file.read_bytes()
        ]
        return folder, result, with_path

    @functools.wraps(build)
    def copied(folder: Path, /, *args, **kwargs):
        source, result, with_path = template(*args, **kwargs)
        shutil.copytree(
            source, folder, symlinks=True, copy_function=_copy_new, dirs_exist_ok=True
        )
        for path in with_path:
            text = (folder / path).read_bytes()
            (folder / path).write_bytes(text.replace(os.fsencode(source), os.fsencode(folder)))
        return copy.deepcopy(result)

    return copied

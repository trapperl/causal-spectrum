"""Stage one explicitly selected, local Hangar demonstration for experiment 140."""

from contextlib import closing
from pathlib import Path
import re
import shutil
import struct
from tempfile import TemporaryDirectory
import zlib

from . import import_stream, record, stream


DECISIONS = 551


def _verify(path, wad):
    # stream checks E1M1, the packet clock, the single terminal and gzip CRC.
    info = stream.header(path)
    if (info.get("wad_sha256") != wad or info.get("mode") not in ("human", "imported")
            or info.get("player", "human") != "human"):
        raise ValueError("Expected a human Hangar demo from this IWAD")
    moved = False
    count, status = 0, None
    for count, (tic, _, action, status) in enumerate(stream.packets(path), 1):
        if count > DECISIONS:
            raise ValueError("Recording is longer than the selected run")
        if (type(tic) is not int or tic < 0 or len(set(action)) != len(action)
                or not set(action).issubset(import_stream._BUTTONS)):
            raise ValueError("Invalid demonstration clock or controls")
        moved |= any(button.startswith("MOVE_") for button in action)
    if count != DECISIONS or status != "exit" or not moved:
        raise ValueError(f"Expected {DECISIONS} decisions with movement and a clean exit")


def prepare_demo(source: Path, output_dir: Path, expected_wad: str) -> Path:
    """Return a validated .av.gz file. Pass its parent as the sole --demos folder.

    Select the owner's run explicitly. Older imported headers omit the player
    field, so length and outcome alone cannot authenticate who played them.
    """
    source, output_dir = Path(source), Path(output_dir)
    if not source.is_file() or not re.fullmatch("[a-f0-9]{64}", expected_wad):
        raise ValueError("Supply one local recording file and the IWAD SHA-256")
    if source.suffix == ".outcome":
        source = source.with_suffix(".stream")
    output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise ValueError("Use an empty demonstration directory")
    dest = output_dir / "human.av.gz"
    with TemporaryDirectory(dir=output_dir) as tmp:
        staged = Path(tmp) / dest.name
        try:
            if source.suffix == ".stream":
                with closing(record.packets(source)) as records:
                    if next(records).get("player") != "human":
                        raise ValueError("Select a human.py recording")
                import_stream.convert(source, staged, expected_wad)
            elif source.name.endswith(".av.gz"):
                shutil.copyfile(source, staged)
            else:
                raise ValueError("Select one .stream, .outcome or .av.gz file")
            _verify(staged, expected_wad)
        except (OSError, EOFError, KeyError, TypeError, AttributeError, struct.error,
                zlib.error):
            raise ValueError("Missing or damaged demonstration data") from None
        staged.rename(dest)
    return dest

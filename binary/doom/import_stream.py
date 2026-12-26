"""Import one original Hangar recording, aligning each decision to earlier sensors."""

from contextlib import closing
import json
from pathlib import Path
import re
import struct
import zlib

import numpy as np

from . import record, stream
from .engine import RGB_SHAPE, PCM_SHAPE


_BUTTONS = set("""ATTACK SPEED STRAFE USE MOVE_RIGHT MOVE_LEFT MOVE_BACKWARD
MOVE_FORWARD TURN_RIGHT TURN_LEFT SELECT_NEXT_WEAPON SELECT_PREV_WEAPON""".split())
_BUTTONS.update(f"SELECT_WEAPON{i}" for i in range(1, 8))


def _check(info, outcomes, wad):
    if not isinstance(info, dict) or not isinstance(outcomes, dict):
        raise ValueError("Invalid stream or outcome header")
    formats = {str(k): v for k, v in record.FORMATS.items()}
    if (info.get("formats") != formats or info.get("campaign") is not True
            or info.get("game") not in record.CAMPAIGN.values()
            or info.get("level") != "E1M1" or info.get("tics") != record.TICS
            or not re.fullmatch("[a-f0-9]{64}", wad) or info.get("sha256") != wad):
        raise ValueError("Expected an original E1M1 recording with the supplied IWAD")
    if (type(info.get("skill")) is not int or not 1 <= info["skill"] <= 5
            or type(info.get("seed")) is not int or not isinstance(info.get("engine"), str)):
        raise ValueError("Missing or invalid recording metadata")
    buttons = info.get("buttons")
    if (not isinstance(buttons, list) or not buttons
            or not all(isinstance(b, str) and b in _BUTTONS for b in buttons)
            or len(buttons) != len(set(buttons))):
        raise ValueError("Invalid recorded button order")
    steps = outcomes.pop("steps", None)
    if outcomes != {k: v for k, v in info.items() if k != "formats"}:
        raise ValueError("Outcome metadata does not match the stream")
    if not isinstance(steps, list) or not steps:
        raise ValueError("No decisions in outcome file")
    return steps


def _packet(records, source, start, end, missing=False):
    packet = next(records, None)
    if packet is None or packet[:4] != (source, start, end, end):
        raise ValueError(f"Missing, late or out-of-order packet for source {source} at {end}")
    raw = packet[4]
    if (raw is None) != missing or (not missing and source in record.SIZES
                                     and len(raw) != record.SIZES[source]):
        raise ValueError(f"Inconsistent sensor or button payload at {end}")
    return raw


def _observation(records, now, terminal=False):
    image = _packet(records, record.SIGHT, now, now, terminal)
    pcm = _packet(records, record.SOUND, max(0, now - record.TICS), now, terminal)
    if terminal:
        return None
    return (np.frombuffer(image, np.uint8).reshape(RGB_SHAPE),
            np.frombuffer(pcm, "<i2").reshape(PCM_SHAPE))


def _ending(row, index, end, final):
    if (not isinstance(row, dict) or type(row.get("step")) is not int
            or row["step"] != index or type(row.get("end")) is not int or row["end"] != end
            or type(row.get("reward")) not in (int, float)):
        raise ValueError("Invalid outcome index, clock or reward")
    status = row.get("ending")
    if (status not in ("running", "death", "timeout", "ambiguous", "exit")
            or (not final and status != "running")
            or row["reward"] != int(status == "exit")
            or (status == "exit" and index == 0)):
        raise ValueError("Inconsistent Hangar terminal event or reward")
    return ("cut" if final else "playing") if status == "running" else status


def convert(source: Path, output: Path, expected_wad: str) -> int:
    """Return the number of actions. Keep both original files for the trailing view.

    The last pair on a capped run has no associated decision. Validate it but
    never feed that later observation to the last recorded action.
    """
    source, output = Path(source), Path(output)
    if source.suffix != ".stream" or not output.name.endswith(".av.gz"):
        raise ValueError("Expected a .stream input and an .av.gz output")
    outcomes = json.loads(source.with_suffix(".outcome").read_text(encoding="utf-8"))
    try:
        with closing(record.packets(source)) as records:
            info = next(records, None)
            steps = _check(info, outcomes, expected_wad)
            buttons = info["buttons"]
            meta = dict(map="E1M1", mode="imported", wad_sha256=expected_wad,
                        seed=info["seed"], skill=info["skill"], version=info["engine"])
            output.parent.mkdir(parents=True, exist_ok=True)
            obs = _observation(records, 0)
            with stream.recording(output, meta) as append:
                for i, row in enumerate(steps):
                    start = i * record.TICS
                    end = start + record.TICS
                    command = _packet(records, record.CONTROL, start, end)
                    if (len(command) != len(buttons) + 1 or command[-1] != record.TICS
                            or any(x > 1 for x in command[:-1])):
                        raise ValueError("Invalid button values or duration")
                    action = tuple(b for b, x in zip(buttons, command[:-1], strict=True) if x)
                    status = _ending(row, i, end, i == len(steps) - 1)
                    append(start, obs, action, status)
                    obs = _observation(records, end, status not in ("playing", "cut"))
                if next(records, None) is not None:
                    raise ValueError("Unexpected packets after final observation")
            return len(steps)
    except (zlib.error, struct.error) as exc:
        raise ValueError("Damaged stream") from exc

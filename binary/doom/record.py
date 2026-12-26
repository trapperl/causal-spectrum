"""Doom adapter and lossless recorder. Everything here is outside the integer model.

A recording is two files. NAME.stream holds only what a player can perceive: one packet per
source and interval, each with its own clock. NAME.outcome holds reward and terminal flags,
which the policy must never read. Raw game files and recordings stay on the owner's machine.
"""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import random
import struct
import zlib

TICS = 4                                     # one decision, about 114 ms at 35 tics per second
WIDTH, HEIGHT, RATE = 320, 240, 22050
SAMPLES = RATE * TICS // 35                  # stereo pairs per decision
SIGHT, SOUND, CONTROL = 1, 2, 3
FORMATS = {SIGHT: f"RGB8 {WIDTH}x{HEIGHT} rows top to bottom", SOUND: f"int16le stereo {RATE} Hz", CONTROL: "one byte per button, then tics held"}
SIZES = {SIGHT: WIDTH * HEIGHT * 3, SOUND: SAMPLES * 4}
HEAD = struct.Struct("<BBIIIII")             # source, valid, start, end, available, bytes, stored bytes
MAGIC = b"CSDOOM1\n"
CAMPAIGN = {                                 # MD5 of original id Software releases containing E1M1, Hangar
    "f0cefca49926d00903cf57551d901abe": "Doom shareware 1.9",
    "1cd63c5ddff1bf8ce844237f580e9cf3": "Doom registered 1.9",
    "c4fe9fd920207691a9f493668e0a2083": "The Ultimate Doom 1.9",
}


def identify(path):
    """Name the game file, or None when it is not a known original release."""
    data = Path(path).resolve(strict=True).read_bytes()
    return CAMPAIGN.get(hashlib.md5(data).hexdigest()), hashlib.sha256(data).hexdigest()


def open_game(iwad=None, level="E1M1", skill=1, seed=1, minutes=10):
    """Open an original campaign level. Without a game file, open an arena for equipment checks only."""
    if iwad:
        name, digest = identify(iwad)
        if not name:
            raise SystemExit("This is not a recognized original Doom game file. Nothing was started.")
    import vizdoom as vzd

    game = vzd.DoomGame()
    scenarios = Path(vzd.scenarios_path)
    game.load_config(str(scenarios / "doom.cfg"))
    info = {"engine": vzd.__version__, "skill": skill, "seed": seed, "tics": TICS}
    if iwad:
        game.set_doom_game_path(str(Path(iwad).resolve()))
        game.set_doom_map(level)
        info.update(campaign=True, game=name, sha256=digest, level=level)
    else:
        game.set_doom_game_path(str(Path(vzd.__file__).parent / "freedoom2.wad"))
        game.set_doom_scenario_path(str(scenarios / "basic_audio.wad"))
        game.set_doom_map("map01")
        info.update(campaign=False, game="equipment check", level="basic_audio")
    game.set_doom_skill(skill)
    game.set_seed(seed)
    game.set_screen_resolution(vzd.ScreenResolution.RES_320X240)
    game.set_screen_format(vzd.ScreenFormat.RGB24)
    game.set_render_hud(True)
    game.set_automap_buffer_enabled(False)
    game.set_labels_buffer_enabled(False)
    game.set_depth_buffer_enabled(False)
    game.set_available_game_variables([])
    game.add_game_args("-nomusic")
    game.set_audio_buffer_enabled(True)
    game.set_audio_sampling_rate(vzd.SamplingRate.SR_22050)
    game.set_audio_buffer_size(TICS)
    game.set_episode_timeout(35 * 60 * minutes)
    game.set_map_exit_reward(1)
    game.set_window_visible(False)
    game.set_mode(vzd.Mode.PLAYER)
    game.init()
    info["buttons"] = [b.name for b in game.get_available_buttons()]
    return game, info


def clean_exit(game):
    return (game.is_episode_finished() and not game.is_player_dead()
            and not game.is_episode_timeout_reached() and game.get_last_reward() == 1)


def ending(game):
    if not game.is_episode_finished():
        return "running"
    if clean_exit(game):
        return "exit"
    if game.is_player_dead():
        return "death"
    return "timeout" if game.is_episode_timeout_reached() else "ambiguous"


class Writer:
    def __init__(self, path, info):
        self.file = open(path, "wb")
        head = json.dumps({**info, "formats": FORMATS}, sort_keys=True).encode()
        self.file.write(MAGIC + struct.pack("<I", len(head)) + head)

    def put(self, source, start, end, available, data):
        """None means the reading is missing. Silence is a valid reading of zeros."""
        raw = b"" if data is None else bytes(data)
        if data is not None and len(raw) != SIZES.get(source, len(raw)):
            raise ValueError(f"source {source} sent {len(raw)} bytes")
        packed = zlib.compress(raw, 1)
        self.file.write(HEAD.pack(source, data is not None, start, end, available, len(raw), len(packed)) + packed)

    def close(self):
        self.file.close()


def packets(path):
    """Yield the header, then (source, start, end, available, bytes or None) in arrival order."""
    with open(path, "rb") as f:
        if f.read(len(MAGIC)) != MAGIC:
            raise ValueError("not a recording")
        yield json.loads(f.read(struct.unpack("<I", f.read(4))[0]))
        while head := f.read(HEAD.size):
            if len(head) != HEAD.size:
                raise ValueError("truncated packet")
            source, valid, start, end, available, size, stored = HEAD.unpack(head)
            packed = f.read(stored)
            if len(packed) != stored:
                raise ValueError("truncated packet")
            raw = zlib.decompress(packed)
            if len(raw) != size:
                raise ValueError("damaged packet")
            yield source, start, end, available, raw if valid else None


def visible(path, now):
    """Readings a player could use at a decision: only packets that have already arrived."""
    rows = packets(path)
    next(rows)
    return [p for p in rows if p[3] <= now]


def observe(game, out, start, now):
    state = game.get_state()
    if state is None:                        # the engine gives no frame after the episode ends
        out.put(SIGHT, now, now, now, None)
        out.put(SOUND, start, now, now, None)
        return None
    sight, sound = state.screen_buffer.tobytes(), state.audio_buffer.astype("<i2").tobytes()
    out.put(SIGHT, now, now, now, sight)
    out.put(SOUND, start, now, now, sound)
    return sight, sound


def play(game, info, name, choose, limit, watch=None):
    """Record one episode. choose(step, sight, sound) returns pressed buttons, or None to stop.

    watch() runs after every tic, so a window can draw. Everyone steps one tic at a time because
    the engine redraws parts of the picture at different moments when it skips tics.
    """
    game.new_episode()
    out, rows = Writer(f"{name}.stream", info), []
    now, seen = 0, None
    try:
        seen = observe(game, out, 0, 0)
        for step in range(limit):
            if game.is_episode_finished():
                break
            press = choose(step, *seen)
            if press is None:
                break
            press = tuple(int(b) for b in press)
            reward = 0
            for _ in range(TICS):
                if not game.is_episode_finished():
                    reward += game.make_action(list(press), 1)
                    if watch:
                        watch()
            start, now = now, now + TICS
            out.put(CONTROL, start, now, now, bytes(press) + bytes([TICS]))
            seen = observe(game, out, start, now)
            rows.append({"step": step, "end": now, "reward": reward, "ending": ending(game)})
    finally:
        out.close()
    Path(f"{name}.outcome").write_text(json.dumps({**info, "steps": rows}) + "\n")
    return rows[-1]["ending"] if rows else "empty"


def explorer(buttons, seed):
    """Scripted exploration: hold a random useful action for a few decisions. Not a trained player."""
    rng, at = random.Random(seed), {b: i for i, b in enumerate(buttons)}
    menu = [("MOVE_FORWARD",)] * 4 + [("TURN_LEFT",), ("TURN_RIGHT",), ("MOVE_FORWARD", "TURN_LEFT"),
            ("MOVE_FORWARD", "TURN_RIGHT"), ("USE",), ("ATTACK",), ("MOVE_LEFT",), ("MOVE_RIGHT",), ("MOVE_BACKWARD",), ()]
    held = [0, ()]

    def choose(step, sight, sound):
        if not held[0]:
            held[:] = [rng.randint(1, 6), rng.choice(menu)]
        held[0] -= 1
        return tuple(int(b in held[1]) for b in at)
    return choose


if __name__ == "__main__":
    ap = ArgumentParser(description="Record scripted exploration of an original Doom level")
    ap.add_argument("name")
    ap.add_argument("--iwad", help="your original Doom game file; omit for an equipment check")
    ap.add_argument("--level", default="E1M1")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=500)
    a = ap.parse_args()
    game, info = open_game(a.iwad, a.level, seed=a.seed)
    try:
        print(play(game, info, a.name, explorer(info["buttons"], a.seed), a.steps))
    finally:
        game.close()

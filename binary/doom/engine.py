"""Local Doom 1 E1M1 adapter. Only RGB and stereo PCM cross into the player."""

import hashlib
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import numpy as np


VERSION = "1.3.3"
TICS = 4
PCM_SHAPE = (22_050 // 35 * TICS, 2)
RGB_SHAPE = (240, 320, 3)


def _check_iwad(path):
    """Reject wrong games or malformed directories. Record the exact local build.

    Directory checks distinguish ordinary IWADs, not arbitrary edited copies.
    Compare the returned SHA-256 with the owner's trusted copy for scored runs.
    """
    if not path.is_file() or any(c in str(path) for c in "\r\n"):
        raise ValueError("Supply a local Doom 1 IWAD file")
    # The engine appends .wad to extensionless paths before searching for IWADs.
    if path.suffix.lower() != ".wad":
        raise ValueError("Use the explicit .wad filename")
    size = path.stat().st_size
    with path.open("rb") as file:
        header = file.read(12)
        if len(header) != 12:
            raise ValueError("Truncated IWAD header")
        magic, count, offset = struct.unpack("<4sII", header)
        if magic != b"IWAD" or offset < 12 or offset + count * 16 > size:
            raise ValueError("Invalid Doom IWAD directory")
        file.seek(offset)
        names = []
        for _ in range(count):
            start, length, name = struct.unpack("<II8s", file.read(16))
            if length and start + length > size:
                raise ValueError("Invalid IWAD lump extent")
            names.append(name.partition(b"\0")[0].upper())
        other_games = {b"FREEDOOM", b"FREEDM", b"MAP01", b"MUS_E1M1", b"BLASPHEM"}
        chex = {b"CYCLA1", b"FLMBA1"}.issubset(names) or {b"W94_1", b"POSSH0M0"}.issubset(names)
        if chex or other_games.intersection(names):
            raise ValueError("This experiment requires the original Doom 1 IWAD")
        for marker in (b"E1M1", b"E1M2", b"E1M8"):
            if names.count(marker) != 1:
                raise ValueError(f"Missing or duplicate Doom map {marker.decode()}")
            first = names.index(marker) + 1
            if names[first:first + 3] != [b"THINGS", b"LINEDEFS", b"SIDEDEFS"]:
                raise ValueError(f"Invalid Doom map directory for {marker.decode()}")
        file.seek(0)
        return hashlib.file_digest(file, "sha256").hexdigest()


def _status(game, reward=None):
    """For stock Doom, only an unshaped +1 on a clean finish is a win."""
    if reward is None:
        reward = game.get_last_reward()
    if not game.is_episode_finished():
        if reward != 0:
            raise RuntimeError("Unexpected reward during unshaped E1M1 play")
        return "playing"
    dead, timeout = game.is_player_dead(), game.is_episode_timeout_reached()
    if not dead and not timeout and reward == 1:
        return "exit"
    if dead != timeout and reward == 0:
        return "death" if dead else "timeout"
    return "ambiguous"


def _observe(game):
    state = game.get_state()
    if state is None:
        raise RuntimeError("No live ViZDoom state")
    rgb, pcm = state.screen_buffer, state.audio_buffer
    if rgb is None or rgb.shape != RGB_SHAPE or rgb.dtype != np.uint8:
        raise RuntimeError("Expected 320x240 RGB24")
    if pcm is None or pcm.shape != PCM_SHAPE or pcm.dtype != np.int16:
        raise RuntimeError("Expected four tics of 22050 Hz stereo PCM. Check OpenAL Soft")
    return rgb.copy(), pcm.copy()


class Engine:
    """Call reset before each episode. legacy_skip reproduces experiment 139's timing.

    For recorder calibration, initial_seed sets the seed before init. The first
    reset must supply the same seed. All subsequent resets seed normally.
    """

    def __init__(self, iwad, *, visible=False, human=False, skill=1, timeout=21000,
                 legacy_skip=False, initial_seed=None):
        if type(skill) is not int or not 1 <= skill <= 5:
            raise ValueError("Doom skill must be 1 through 5")
        if type(timeout) is not int or timeout <= 0:
            raise ValueError("Supply a positive timeout in tics")
        if initial_seed is not None and (type(initial_seed) is not int or initial_seed < 0):
            raise ValueError("initial_seed must be a nonnegative integer")
        self._iwad = Path(iwad).expanduser().resolve(strict=True)
        self._visible = visible or human
        self._human = human
        self._stride = TICS if legacy_skip else 1
        self._skill = skill
        self._timeout = timeout
        self._initial_seed = initial_seed
        self._game = None
        self._active = False

    def __enter__(self):
        if self._game is not None:
            raise RuntimeError("Engine already open")
        self.wad_sha256 = _check_iwad(self._iwad)
        # ViZDoom's init() implicitly loads this after all ordinary settings.
        if Path("_vizdoom.cfg").is_file():
            raise RuntimeError("Run from a directory without _vizdoom.cfg overrides")
        try:
            import vizdoom as vzd
        except ImportError as exc:
            raise RuntimeError(f"Install vizdoom=={VERSION} and OpenAL Soft") from exc
        self.version = vzd.__version__
        if self.version != VERSION:
            raise RuntimeError(f"Expected vizdoom=={VERSION}, found {self.version}")
        game = vzd.DoomGame()
        self._tmp = TemporaryDirectory(prefix="hangar-")
        self._game = game
        try:
            if not game.load_config(str(Path(vzd.scenarios_path) / "doom.cfg")):
                raise RuntimeError("Failed to load ViZDoom's stock doom.cfg")
            # Bypass the CWD executable search and the default autoexec file.
            game.set_vizdoom_path(vzd.exe_path)
            ini = Path(self._tmp.name) / "play.ini"
            ini.write_text("[Doom.AutoExec]\nPath=\n", encoding="ascii")
            game.set_doom_config_path(str(ini))
            game.set_doom_game_path(str(self._iwad))
            game.set_doom_scenario_path("")
            game.set_game_args("-nomusic -noautoload")
            game.set_doom_map("E1M1")
            game.set_doom_skill(self._skill)
            self._pending_seed = self._initial_seed
            if self._pending_seed is not None:
                game.set_seed(self._pending_seed)
            game.set_mode(vzd.Mode.SPECTATOR if self._human else vzd.Mode.PLAYER)
            game.set_window_visible(self._visible)
            game.set_screen_resolution(vzd.ScreenResolution.RES_320X240)
            game.set_screen_format(vzd.ScreenFormat.RGB24)
            game.set_render_hud(True)
            game.set_automap_buffer_enabled(False)
            game.set_labels_buffer_enabled(False)
            game.set_depth_buffer_enabled(False)
            game.set_available_game_variables([])
            game.set_audio_buffer_enabled(True)
            game.set_audio_sampling_rate(vzd.SamplingRate.SR_22050)
            game.set_audio_buffer_size(TICS)
            game.set_episode_timeout(self._timeout)
            game.set_map_exit_reward(1)
            game.init()
            if not game.is_running():
                raise RuntimeError("ViZDoom failed to initialize")
            if (Path(game.get_doom_game_path()).resolve() != self._iwad
                    or game.get_doom_scenario_path()
                    or game.get_doom_map().upper() != "E1M1"):
                raise RuntimeError("Unexpected IWAD, scenario or map")
            self._names = tuple(b.name for b in game.get_available_buttons())
        except BaseException:
            self.close()
            raise
        return self

    def close(self):
        if self._game is not None:
            try:
                self._game.close()
            finally:
                self._active = False
                self._game = None
                self._tmp.cleanup()

    def __exit__(self, *_):
        self.close()

    @property
    def tic(self):
        return self._game.get_episode_time()

    def reset(self, seed):
        self._active = False
        if self._pending_seed is None:
            self._game.set_seed(seed)
        elif type(seed) is not int or seed != self._pending_seed:
            raise ValueError("First reset must match initial_seed")
        # record.open_game seeds before init and record.play just starts the episode.
        self._game.new_episode()
        self._pending_seed = None
        obs = _observe(self._game)
        self._active = True
        return obs

    def step(self, buttons):
        """Hold one decision for up to four tics and report the last actual buttons."""
        if not self._active:
            raise RuntimeError("Call reset before stepping")
        game = self._game
        if not self._human:
            requested = set(buttons)
            unknown = requested.difference(self._names)
            if unknown:
                raise ValueError(f"Unavailable Doom buttons {sorted(unknown)}")
            press = [name in requested for name in self._names]

        # Match record.play: batched tics can redraw parts of the frame differently.
        # Validate the running reward each tic so later rewards can't mask shaping.
        self._active = False
        reward = 0
        for _ in range(0, TICS, self._stride):
            if self._human:
                game.advance_action(self._stride)
            else:
                game.make_action(press, self._stride)
            reward += game.get_last_reward()
            status = _status(game, reward)
            if status != "playing":
                break
        actual = tuple(name for name, down in
                       zip(self._names, game.get_last_action(), strict=True) if down)
        self._active = status == "playing"
        return _observe(game) if self._active else None, actual, status

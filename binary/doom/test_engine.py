"""Adapter contract tests using synthetic headers and mock ViZDoom. No game data."""

import hashlib
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, call, patch

import numpy as np

from .engine import Engine, _check_iwad, _status


def _directory(*extra):
    names = []
    for marker in (b"E1M1", b"E1M2", b"E1M8"):
        names.extend([marker, b"THINGS", b"LINEDEFS", b"SIDEDEFS"])
    names.extend(extra)
    return struct.pack("<4sII", b"IWAD", len(names), 12) + b"".join(
        struct.pack("<II8s", 0, 0, name) for name in names
    )


class HangarTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(directory) / "game with spaces" / "DOOM.WAD"
        self.path.parent.mkdir()
        self.path.write_bytes(_directory())
        self.vzd = MagicMock(__version__="1.3.3", scenarios_path=directory,
                             exe_path=str(Path(directory) / "vizdoom"))
        self.enterContext(patch.dict(sys.modules, {"vizdoom": self.vzd}))
        g = self.game = self.vzd.DoomGame.return_value
        g.init.return_value = None
        g.load_config.return_value = True
        g.get_doom_game_path.return_value = str(self.path)
        g.get_doom_map.return_value = "e1m1"
        g.get_doom_scenario_path.return_value = ""
        g.get_available_buttons.return_value = [
            SimpleNamespace(name=name) for name in ("ATTACK", "USE", "TURN_LEFT")
        ]
        g.get_state.return_value = SimpleNamespace(
            screen_buffer=np.zeros((240, 320, 3), np.uint8),
            audio_buffer=np.zeros((2520, 2), np.int16),
        )
        g.get_episode_time.return_value = 1
        g.get_last_action.return_value = [1, 0, 1]
        g.get_last_reward.return_value = 0
        g.is_episode_finished.return_value = False
        g.is_player_dead.return_value = False
        g.is_episode_timeout_reached.return_value = False

    def test_iwad_checks(self):
        data = _directory()
        self.assertEqual(_check_iwad(self.path), hashlib.sha256(data).hexdigest())
        for bad in (b"", data[:-1], b"PWAD" + data[4:], _directory(b"FREEDOOM"),
                    _directory(b"MAP01"), _directory(b"MUS_E1M1"), data.replace(b"E1M1", b"MAP1"),
                    data.replace(b"THINGS", b"BROKEN"), _directory(b"E1M1")):
            with self.subTest(data=bad), self.assertRaises(ValueError):
                self.path.write_bytes(bad)
                _check_iwad(self.path)

    def test_agent_setup_and_buffer_ownership(self):
        g = self.game
        with Engine(self.path) as engine:
            self.assertEqual(engine.version, "1.3.3")
            self.assertEqual(engine.wad_sha256, hashlib.sha256(_directory()).hexdigest())
            g.set_doom_game_path.assert_called_once_with(str(self.path.resolve()))
            g.set_vizdoom_path.assert_called_once_with(self.vzd.exe_path)
            g.set_doom_scenario_path.assert_called_once_with("")
            ini = Path(g.set_doom_config_path.call_args.args[0])
            self.assertIn("[Doom.AutoExec]", ini.read_text(encoding="ascii"))
            g.set_doom_map.assert_called_once_with("E1M1")
            g.set_doom_skill.assert_called_once_with(1)
            g.set_game_args.assert_called_once_with("-nomusic -noautoload")
            g.set_mode.assert_called_once_with(self.vzd.Mode.PLAYER)
            g.set_episode_timeout.assert_called_once_with(21000)
            g.set_automap_buffer_enabled.assert_called_once_with(False)
            g.set_labels_buffer_enabled.assert_called_once_with(False)
            g.set_depth_buffer_enabled.assert_called_once_with(False)
            g.set_available_game_variables.assert_called_once_with([])
            g.set_audio_buffer_size.assert_called_once_with(4)
            g.set_audio_sampling_rate.assert_called_once_with(self.vzd.SamplingRate.SR_22050)
            with self.assertRaises(RuntimeError):
                engine.step(())
            rgb, pcm = engine.reset(12)
            g.assert_has_calls([call.set_seed(12), call.new_episode(), call.get_state()])
            self.assertEqual(engine.tic, 1)
            g.get_state.return_value.screen_buffer.fill(1)
            g.get_state.return_value.audio_buffer.fill(-2)
            with self.assertRaises(ValueError):
                engine.step(("UNAVAILABLE",))
            obs, actual, status = engine.step(("TURN_LEFT", "ATTACK"))
            self.assertEqual(g.make_action.call_args_list, [call([True, False, True], 1)] * 4)
            self.assertEqual(g.get_state.call_count, 2)  # reset and the decision boundary
            g.get_game_variable.assert_not_called()
            g.is_player_dead.assert_not_called()
            g.is_episode_timeout_reached.assert_not_called()
            self.assertEqual(actual, ("ATTACK", "TURN_LEFT"))
            self.assertEqual(status, "playing")
            self.assertEqual((rgb.max(), pcm.min()), (0, 0))
            self.assertEqual((obs[0].max(), obs[1].min()), (1, -2))
        g.close.assert_called_once()
        self.assertFalse(ini.exists())

    def test_terminal_interrupts_held_action_and_reports_actual_buttons(self):
        g = self.game
        with Engine(self.path) as engine:
            for tic, status, reward in ((1, "death", 0), (2, "timeout", 0),
                                        (3, "exit", 1), (4, "ambiguous", 0)):
                with self.subTest(tic=tic):
                    g.reset_mock()
                    engine.reset(73)
                    g.is_episode_finished.side_effect = [False] * (tic - 1) + [True]
                    g.get_last_reward.side_effect = [0] * (tic - 1) + [reward]
                    g.is_player_dead.return_value = status == "death"
                    g.is_episode_timeout_reached.return_value = status == "timeout"
                    # The engine reports different controls from those requested.
                    self.assertEqual(engine.step(("USE",)), (None, ("ATTACK", "TURN_LEFT"), status))
                    self.assertEqual(g.make_action.call_args_list, [call([False, True, False], 1)] * tic)
                    g.get_last_action.assert_called_once()
                    g.get_state.assert_called_once()
                    with self.assertRaises(RuntimeError):
                        engine.step(())

    def test_mid_decision_reward_cannot_be_hidden_by_later_tics(self):
        g = self.game
        with Engine(self.path) as engine:
            engine.reset(73)
            g.get_last_reward.side_effect = [0, 1, -1, 0]
            with self.assertRaisesRegex(RuntimeError, "Unexpected reward"):
                engine.step(())
            self.assertEqual(g.make_action.call_count, 2)
            with self.assertRaisesRegex(RuntimeError, "reset"):
                engine.step(())

    def test_legacy_timing_for_139(self):
        with Engine(self.path, legacy_skip=True) as engine:
            engine.reset(73)
            engine.step(("ATTACK",))
            self.game.make_action.assert_called_once_with([True, False, False], 4)

    def test_human_reads_actual_action_and_terminal_has_no_frame(self):
        g = self.game
        with Engine(self.path, human=True) as engine:
            g.set_mode.assert_called_once_with(self.vzd.Mode.SPECTATOR)
            g.set_window_visible.assert_called_once_with(True)
            engine.reset(73)
            g.is_episode_finished.side_effect = [False, True]
            g.get_last_reward.side_effect = [0, 1]
            self.assertEqual(engine.step(("USE",)), (None, ("ATTACK", "TURN_LEFT"), "exit"))
            self.assertEqual(g.advance_action.call_args_list, [call(1)] * 2)
            g.make_action.assert_not_called()
            g.get_state.assert_called_once()
            with self.assertRaises(RuntimeError):
                engine.step(())

    def test_terminal_scoring(self):
        g = self.game
        g.is_episode_finished.return_value = True
        outcomes = {(False, False, 1): "exit", (True, False, 0): "death",
                    (False, True, 0): "timeout"}
        for dead in (False, True):
            for timeout in (False, True):
                for reward in (0, 1, -1):
                    g.is_player_dead.return_value = dead
                    g.is_episode_timeout_reached.return_value = timeout
                    g.get_last_reward.return_value = reward
                    case = (dead, timeout, reward)
                    self.assertEqual(_status(g), outcomes.get(case, "ambiguous"), case)
        g.is_episode_finished.return_value = False
        with self.assertRaises(RuntimeError):
            _status(g)

    def test_reject_substitution_and_clean_up(self):
        self.game.get_doom_game_path.return_value = "freedoom1.wad"
        with self.assertRaises(RuntimeError), Engine(self.path):
            self.fail("IWAD substitution accepted")
        self.game.close.assert_called_once()

    def test_seed_before_each_restart(self):
        with Engine(self.path) as engine:
            self.game.set_seed.assert_not_called()
            for seed in (73, 73, 101):
                self.game.reset_mock()
                engine.reset(seed)
                self.game.assert_has_calls([call.set_seed(seed), call.new_episode(),
                                            call.get_state()])

    def test_recorder_seed_before_init_only_for_first_reset_per_open(self):
        g = self.game
        adapter = Engine(self.path, initial_seed=73)
        for _ in range(2):
            g.reset_mock()
            with adapter as engine:
                self.assertLess(g.method_calls.index(call.set_seed(73)),
                                g.method_calls.index(call.init()))
                engine.reset(73)
                g.set_seed.assert_called_once_with(73)
                g.new_episode.assert_called_once_with()
                g.assert_has_calls([call.new_episode(), call.get_state()])
                for seed in (73, 101):
                    g.reset_mock()
                    engine.reset(seed)
                    self.assertEqual(g.method_calls, [call.set_seed(seed), call.new_episode(),
                                                      call.get_state()])

    def test_initial_seed_mismatch_does_not_consume_calibration(self):
        g = self.game
        with Engine(self.path, initial_seed=0) as engine:
            for wrong in (1, False):
                with self.assertRaisesRegex(ValueError, "initial_seed"):
                    engine.reset(wrong)
            g.new_episode.assert_not_called()
            g.get_state.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, "reset"):
                engine.step(())
            engine.reset(0)
            g.set_seed.assert_called_once_with(0)
            g.new_episode.assert_called_once_with()

    def test_invalid_initial_seed(self):
        for wrong in (-1, 1.0, True):
            with self.subTest(seed=wrong), self.assertRaisesRegex(ValueError, "initial_seed"):
                Engine(self.path, initial_seed=wrong)

    def test_reject_wrong_version(self):
        self.vzd.__version__ = "1.2.4"
        with self.assertRaisesRegex(RuntimeError, "1.3.3"), Engine(self.path):
            self.fail("Unexpected ViZDoom version accepted")
        self.vzd.DoomGame.assert_not_called()

    def test_reject_missing_or_wrong_sensor_buffers(self):
        with Engine(self.path) as engine:
            state = self.game.get_state.return_value
            state.screen_buffer = np.zeros((3, 240, 320), np.uint8)
            with self.assertRaisesRegex(RuntimeError, "RGB"):
                engine.reset(1)
            state.screen_buffer = np.zeros((240, 320, 3), np.uint8)
            state.audio_buffer = None
            with self.assertRaisesRegex(RuntimeError, "stereo"):
                engine.reset(2)


if __name__ == "__main__":
    unittest.main()

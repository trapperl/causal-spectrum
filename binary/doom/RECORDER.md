# Doom adapter and recorder

[`record.py`](record.py) opens an original Doom level through ViZDoom 1.3.3 and records what a player could see, hear and press, four game tics (about 114 ms) at a time. It contains no learned model. **It runs on the original E1M1, Hangar, from Doom shareware 1.9.** No player has finished a level. The [training experiment](README.md) can import these recordings.

~~~sh
python3 -m venv doom-env
doom-env/bin/pip install vizdoom==1.3.3     # also needs the OpenAL library, libopenal1 on Ubuntu
cd binary/doom
python -m unittest test_record              # equipment checks
DOOM_IWAD=doom.wad python -m unittest test_record
python record.py hangar-1 --iwad doom.wad   # scripted exploration of E1M1, not a trained player
~~~

- **Game file.** The shareware release contains all of Episode 1. On Ubuntu and Debian it is in the package `doom-wad-shareware`. Accepted by fingerprint: Doom shareware 1.9, registered 1.9 and The Ultimate Doom 1.9. Anything else is refused, including other games with a map named E1M1. Never commit a game file or a recording.
- **Play it yourself.** `python human.py recordings --iwad doom.wad` opens a window and saves every run. Move with W and S, sidestep with A and D, turn with the arrow keys, fire with Space, open doors with E, run with Shift, stop with Esc.
- **`NAME.stream`** holds separate packets for sight (RGB, 320 × 240), sound (16-bit stereo, 22,050 Hz) and controls. Each has a start, an end, the time it became available and a validity flag. Missing sound differs from recorded silence. Use `visible(path, now)` to get only what had arrived by a decision.
- **`NAME.outcome`** holds rewards and how the episode ended. The policy must not read it.
- **Endings** are exit, death, timeout, ambiguous or running. An exit needs a living player, no timeout and a final reward of 1.

The checks cover missing, silent and late readings, damaged files, all five endings, both sound channels, and identical bytes from two runs with the same buttons. On Hangar, the engine gave a timeout, a death and a level exit, and each was scored correctly. The death and the exit were forced with console commands. Reaching the exit by playing is still untested. A console level change also earns the exit reward, so a player must only ever be given buttons.

On the test machine a decision took about 4 ms to run and record, and recordings took about 0.3 MB per game second. Everyone steps one tic at a time, so a person and a model see identical pictures.

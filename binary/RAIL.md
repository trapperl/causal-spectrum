# Chess in the dark

[Blackout results](../results/spectrum/rail/report.md) · [Alternative move selector](RAIL-CHOICE.md) · [Frozen protocol](RAIL-PROTOCOL.md) · [Roadmap](../ROADMAP.md#where-we-are)

**Can the chess model follow a game without a move record?** It followed human games through a simulated overhead camera and three microphones. With the camera off for four moves by each side, it reconstructed all eight moves in order in **231 of 256 games** before seeing another image. The muted model got one.

## Watch and listen

From the repository root, build the offline page with Python 3.12, NumPy 2.3.5, Pillow 13 and DejaVu Sans. No PGN, microphone hardware or engine install is needed for the replay. Open the resulting HTML in a browser.

~~~sh
python binary/rail_build.py Chess-in-the-Dark.html
node binary/rail_ui_check.js Chess-in-the-Dark.html
~~~

- **A second thought.** Press **Play**, then **Reveal moves**. The fourth guess changes while the camera remains off. The model initially thinks the c-pawn moved. When a knight lands on b7, Black's b-pawn must have left. The model revises the earlier move to b7–b6.
- **Eight in a row.** Switch between three microphones and muted at the same step. The hidden images remain unavailable to the tracker even when you reveal them in the player.
- **The camera returns.** Watch a mistake on the eighth hidden turn. The next image distinguishes two pieces that could have reached d6.
- **A crowded square.** Several moves end on c6. Try turning off the third microphone or adding an unrelated knock.
- **An impossible call.** Compare the two selectors on a promotion. The promoted piece was captured before a camera could distinguish a rook from a queen. Both stories fit all the available evidence.

These five examples were selected after scoring to illustrate different behaviors. The scores cover all 256 previously unused games. The page plays actual stored decisions and a stereo mix of the simulated taps. The tracker used the original unmixed samples. The camera and audio are simulations of physical cues. The games are human move records from the same [pinned Lichess sample](BOARD-PROTOCOL.md).

## Run the observer on files

The [native observer](rail.cpp) runs on CPU. Use Linux x86-64 with GCC 14, GNU binutils and Node.js 24 for the following commands. The [file reader](rail_follow.py) accepts one session of numbered grayscale PNGs and three-channel WAV clips. The example prepares a directory of sensor readings. The watch command uses that directory and the stored memories. No game ID or move data goes to the observer.

~~~sh
mkdir -p rail-run
g++ -std=c++17 -O3 -mgeneral-regs-only binary/rail.cpp -o rail-run/rail
python binary/rail_follow.py example rail-run/session --index 9
python binary/rail_follow.py watch rail-run/rail rail-run/session
python binary/rail_follow.py watch rail-run/rail rail-run/session --mode muted
~~~

Each output row gives a turn number, estimated coordinate move, the current reconstruction of the missing sequence, the estimated 64 tiles and whether a visual correction replaced an inconsistent board. A later row can revise an earlier guess. Positive tiles are White and a1 is first. Use `--mode grouped` to test the alternative selector, `stereo` for the two front microphones or `flat` for no move preference during the interruption.

The reader expects a standard starting board and consecutive files beginning with `0001.wav` and `0001.png`. Each WAV has three channels, 4,096 samples per channel, 24 kHz, 16-bit little-endian PCM. Each image is 192×192, grayscale, with a8 at top left. Omit eight consecutive PNGs and keep the corresponding WAVs, then include up to four returning frames. A recording can also end partway through the interruption. Other camera styles, board angles, unknown turn boundaries and live room acoustics require new calibration or further work.

## What is shared

The observer loads the exact [practiced Spectrum Chess state](../results/spectrum/echo/model.json). Its learned transition classes propose changes to the grid. Both the original choice tree and the [new contextual selector](RAIL-CHOICE.md) use the same candidate features, prior experience and learned edits. The observer also loads a [sensor memory](../results/spectrum/rail/sensors.txt) and the [alternative selector](../results/spectrum/rail/choice.txt). This is an extension to the saved model. The original state did not have a camera or microphones.

The camera learns centered templates from two known layouts under changing lighting, grain, focus and registration. In training, high-confidence changes between pictures tell the sound learner where to associate two impacts. At test time it scores locations using learned lag distributions. The observer starts with known chess geometry and standard placement. It considers only actions on its own estimated boards, forecasts their effects and checks which fit the incoming evidence. The model keeps up to 12 candidate histories so that new evidence can revise earlier decisions.

The sensor code follows the [binary memory work](SENSES.md) in retaining past events across gaps. It uses a specialized image reader, a sound localization table and a beam of chess histories. The earlier Boolean sensor learner and pendulum weights are not loaded. Generalizing across machines remains a roadmap goal.

## Reproduce the controls

Use the same dependencies as above. The committed [game key](../results/spectrum/rail/games.json) lets the rig recreate the test. The observer receives serialized camera and audio packets only. The scorer joins estimates to the key afterward. Use a new directory with about 5 GB of free space. Rendering and audit tools are external to model arithmetic.

~~~sh
mkdir -p rail-run/out
cp results/spectrum/rail/{sensors.txt,choice.txt,games.json} rail-run/out/
python binary/rail_rig.py film rail-run/out/games.json rail-run/film
for run in full gap; do
  python binary/rail_rig.py "$run" rail-run/film "rail-run/$run.bin"
  rail-run/rail "$run" rail-run/out < "rail-run/$run.bin" > "rail-run/$run.trace"
done
python binary/rail_score.py rail-run rail-run/out
python binary/rail_verify.py --out rail-run/out --isolate rail-run/rail rail-run
python binary/rail_build.py rail-run/replay.html --save-clips rail-run --out rail-run/out
python -m unittest discover -s binary -p 'test_rail*.py' -v
python binary/rail_audit.py --binary rail-run/rail
python binary/rail_choice_check.py
~~~

To rebuild the key and the sensor checkpoint from scratch, obtain the same [original PGN](ECHO.md#reproduce-on-cpu) through line 157,000. Prepare the original split and training rows first. The [move-selector instructions](RAIL-CHOICE.md#reproduce) cover its independent refit, the two 512-game comparisons and the local-count control.

~~~sh
python binary/board_data.py lichess_sample.pgn rail-run/data
node binary/echo_ref.js export rail-run/data rail-run/train.txt
python binary/rail_games.py lichess_sample.pgn rail-run/games.json
cmp results/spectrum/rail/games.json rail-run/games.json
python binary/rail_rig.py fit rail-run/train.txt rail-run/fit.bin
rail-run/rail fit rail-run/out < rail-run/fit.bin
cmp results/spectrum/rail/sensors.txt rail-run/out/sensors.txt
python binary/rail_audit.py --binary rail-run/rail --training-rows rail-run/train.txt
~~~

The [independent audit](rail_audit.py) inspects the observer and selector arithmetic, reconstructs the empirical outcome counts when training rows are available, and compares the menus against a separate referee. The [verification script](rail_verify.py) recomputes per-game counts and checks the indistinguishable promotion histories. Its optional isolation test removes all returning frames and all alternate audio banks from the actual sensor stream before repeating the missing-turn estimates.

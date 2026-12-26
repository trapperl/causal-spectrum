"""Play an original Doom level in a window while record.py saves the run."""
from argparse import ArgumentParser
import os
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame

if __package__:
    from . import record as R
else:
    import record as R

KEYS = {pygame.K_w: "MOVE_FORWARD", pygame.K_UP: "MOVE_FORWARD", pygame.K_s: "MOVE_BACKWARD", pygame.K_DOWN: "MOVE_BACKWARD",
        pygame.K_a: "MOVE_LEFT", pygame.K_d: "MOVE_RIGHT", pygame.K_LEFT: "TURN_LEFT", pygame.K_RIGHT: "TURN_RIGHT",
        pygame.K_SPACE: "ATTACK", pygame.K_LCTRL: "ATTACK", pygame.K_RCTRL: "ATTACK", pygame.K_e: "USE", pygame.K_RETURN: "USE",
        pygame.K_LSHIFT: "SPEED", pygame.K_RSHIFT: "SPEED", **{pygame.K_1 + i: f"SELECT_WEAPON{i + 1}" for i in range(7)}}
HELP = "W/S move   A/D sidestep   Left/Right turn   Space fire   E open   Shift run   1-7 weapon   Esc stop"


class Player:
    def __init__(self, game, buttons, scale=3, pace=True):
        self.game, self.buttons, self.pace = game, buttons, pace
        pygame.mixer.pre_init(R.RATE, -16, 2, 512, allowedchanges=0)
        pygame.init()
        self.window = pygame.display.set_mode((R.WIDTH * scale, R.HEIGHT * scale))
        pygame.display.set_caption(HELP)
        self.clock = pygame.time.Clock()
        ready = pygame.mixer.get_init() == (R.RATE, -16, 2)
        self.speaker = pygame.mixer.Channel(0) if ready else None   # the recording has sound either way
        self.held, self.stop = set(), False

    def choose(self, step, sight, sound):
        if self.speaker and sound:
            self.speaker.queue(pygame.mixer.Sound(buffer=sound))
        now = set(self.held)
        for e in pygame.event.get():         # a quick tap between decisions still counts
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                self.stop = True
            elif e.type == pygame.KEYDOWN and e.key in KEYS:
                self.held.add(e.key)
                now.add(e.key)
            elif e.type == pygame.KEYUP:
                self.held.discard(e.key)
            elif e.type == pygame.WINDOWFOCUSLOST:
                self.held.clear()
        names = {KEYS[k] for k in now}
        return None if self.stop else [b in names for b in self.buttons]

    def draw(self):
        state = self.game.get_state()
        if state is not None:
            frame = pygame.image.frombuffer(state.screen_buffer.tobytes(), (R.WIDTH, R.HEIGHT), "RGB").convert()
            pygame.transform.scale(frame, self.window.get_size(), self.window)
            pygame.display.flip()

    def watch(self):
        self.draw()
        if self.pace:
            self.clock.tick(35)


def main():
    ap = ArgumentParser(description=HELP)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--iwad", required=True)
    ap.add_argument("--level", default="E1M1")
    ap.add_argument("--skill", type=int, default=1)
    a = ap.parse_args()
    a.folder.mkdir(parents=True, exist_ok=True)
    while True:
        n = 1 + max([int(p.stem.rsplit("-", 1)[1]) for p in a.folder.glob(f"{a.level}-*.stream")], default=0)
        game, info = R.open_game(a.iwad, a.level, a.skill, seed=n)
        try:
            player = Player(game, info["buttons"])
            end = R.play(game, {**info, "player": "human"}, a.folder / f"{a.level}-{n:03d}", player.choose, 10 ** 6, player.watch)
        finally:
            game.close()
        print(f"Run {n}: {'stopped early' if end == 'running' else end}. Saved.", flush=True)
        if player.stop:
            break


if __name__ == "__main__":
    main()

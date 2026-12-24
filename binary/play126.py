"""Try a saved 126 model on a fresh synthetic world using ordinary CPU RAM."""
import argparse
import json
import numpy as np

import limits126
import network126 as net
import train126 as train
import world126 as world


def load(name):
    out = limits126.OUT
    summary = json.loads((out/'summary.json').read_bytes())
    path = out/(name+'.pt')
    if (summary['status'] != 'complete' or summary['settings'] != train.settings()
            or train.fingerprint(path) != summary['training'][name]['sha256']):
        raise ValueError('Expected a completed 126 export')
    artifact = net.torch.load(path, map_location='cpu', weights_only=True)
    if (artifact['commit'] != summary['commit'] or artifact['name'] != name
            or artifact['step'] != train.STEPS):
        raise ValueError('Wrong checkpoint')
    model = net.build(name)
    model.load_state_dict(artifact['weights'])
    model.eval()
    def predict(context):
        with net.torch.inference_mode():
            return model(net.torch.from_numpy(context).float()).sigmoid().numpy()
    return predict


def demo(predict, index):
    # Keep demonstration indices clear of the reserved test streams.
    if not 0 <= index < 1_000_000:
        raise ValueError('Choose a demo number between 0 and 999999')
    e = world.episode('smoke', 1_000_000+index, 1)
    prior = predict(e.context)
    choice = world.choose(e.context, e.panels, prior)['active']
    after = predict(world.reveal(e, choice))
    def show(board):
        return [''.join('●' if g else '·' for g in row) for row in board]
    goal = world.execute(e.start, e.labels, e.commands[:, :4])
    def measure(p):
        metrics = world.score(e, p)
        word, guess = world.plan(e.start, p >= .5, goal)
        commands = [int(b) for b in format(int(word[0]), '04b')]
        actual = world.execute(e.start, e.labels, np.array([commands]))
        return dict(links=float(metrics['links'][0]), motion=float(metrics['motion'][0]),
                    commands=commands, forecast_errors=int((guess != actual).sum()),
                    goal_errors=int((goal != actual).sum()))
    return dict(demo=index, command=int(choice[0]//4), selected_panel=int(choice[0]),
                grains=world.GRAINS, panel=show(e.panels[0, choice[0]]),
                before=measure(prior), after=measure(after))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=net.NAMES, default='large')
    parser.add_argument('--example', type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(demo(load(args.model), args.example), ensure_ascii=False, indent=2))

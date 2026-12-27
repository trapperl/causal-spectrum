"""Experiment 152. Locally rate 140 anonymous drawings and score after lock."""

from binary.rate151 import cli, local_server, render
from binary.session152 import Session


def page():
    return render(152, Session.total,
                  [("draft", "Untouched drafts"), ("surrounding", "Revised drawings")],
                  "Revised drawings vs. untouched drafts",
                  "These results describe the drawings you saw in this session.",
                  "You recognized more revised drawings.", "You recognized more untouched drafts.")


def make_server(folder, port=15252):
    return local_server(Session(folder), page(), port)


if __name__ == "__main__":
    cli(__doc__, Session, make_server, 15252)

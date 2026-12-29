"""Draw a clip on a 2D pitch."""

import matplotlib
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.figure import Figure
from matplotlib.patches import Arc, Circle, Rectangle

from .schema import Clip

matplotlib.use("Agg")

COLOURS = {"Home": "#1f5fbf", "Away": "#d9541e"}
GRASS, LINES = "#f4f7f2", "#8a978a"


def draw_pitch(length: float, width: float) -> tuple[Figure, matplotlib.axes.Axes]:
    """An empty pitch in our coordinates: metres, centre spot at (0, 0)."""
    figure = Figure(figsize=(10.5, 7.4), dpi=100)
    axes = figure.add_axes([0.01, 0.05, 0.98, 0.87])
    x, y = length / 2, width / 2
    style = {"fill": False, "edgecolor": LINES, "linewidth": 1.2, "zorder": 1}
    axes.add_patch(Rectangle((-x, -y), length, width, **style | {"fill": True, "facecolor": GRASS}))
    axes.plot([0, 0], [-y, y], color=LINES, linewidth=1.2, zorder=1)
    axes.add_patch(Circle((0, 0), 9.15, **style))
    for side in (-1, 1):
        for depth, half_width in ((16.5, 20.16), (5.5, 9.16), (-2, 3.66)):  # areas, then the goal
            left = min(side * x, side * (x - depth))
            axes.add_patch(Rectangle((left, -half_width), abs(depth), 2 * half_width, **style))
        spot = side * (x - 11)
        axes.plot(spot, 0, ".", color=LINES, markersize=4, zorder=1)
        middle = 180 if side == 1 else 0
        arc = {"theta1": middle - 53.1, "theta2": middle + 53.1, "edgecolor": LINES, "linewidth": 1.2}
        axes.add_patch(Arc((spot, 0), 18.3, 18.3, zorder=1, **arc))
    axes.set(xlim=(-x - 4, x + 4), ylim=(-y - 3, y + 3), aspect="equal")
    axes.axis("off")
    return figure, axes


def draw_frame(axes, clip: Clip, frame: int) -> list:
    """Draw everyone, the ball, and any pass in progress. Returns what was drawn."""
    now = clip.tracking[clip.tracking["frame"] == frame]
    drawn = []
    for person in now[now["team"] != ""].itertuples():
        edge = "black" if person.role == "goalkeeper" else "white"
        drawn += axes.plot(
            person.x, person.y, "o", ms=17, color=COLOURS[person.team], mec=edge, mew=1.5, zorder=3
        )
        label = {"color": "white", "fontsize": 8, "ha": "center", "va": "center", "weight": "bold"}
        drawn.append(axes.text(person.x, person.y, person.track_id[1:], zorder=4, **label))
    for ball in now[now["role"] == "ball"].itertuples():
        drawn += axes.plot(ball.x, ball.y, "o", ms=8, color="#ffd400", mec="black", mew=1.2, zorder=5)

    events = clip.events
    for event in events[(events["start_frame"] <= frame) & (events["end_frame"] > frame)].itertuples():
        passer = _position(clip.tracking, event.start_frame, event.from_id)
        if passer is not None:
            line = "-" if event.completed else "--"
            ends = [passer[0], event.end_x], [passer[1], event.end_y]
            drawn += axes.plot(*ends, line, color=COLOURS[event.team], linewidth=2, zorder=2)

    seconds = frame / clip.info.fps
    title = f"{seconds:4.1f} s   Home (blue) attacks right, Away (orange) attacks left"
    drawn.append(axes.set_title(title, fontsize=11))
    return drawn


def save_image(clip: Clip, frame: int, path) -> None:
    figure, axes = draw_pitch(clip.info.pitch_length, clip.info.pitch_width)
    draw_frame(axes, clip, frame)
    _credit(figure, clip)
    figure.savefig(path)


def save_animation(clip: Clip, path, step: int = 5) -> None:
    """A GIF in real time that shows every `step`-th frame."""
    figure, axes = draw_pitch(clip.info.pitch_length, clip.info.pitch_width)
    figure.set_dpi(70)
    _credit(figure, clip)
    drawn = []

    def update(frame):
        for item in drawn:
            if item is not axes.title:
                item.remove()
        drawn[:] = draw_frame(axes, clip, frame)
        return drawn

    frames = sorted(clip.tracking["frame"].unique())[::step]
    animation = FuncAnimation(figure, update, frames=frames, init_func=lambda: [])
    animation.save(path, writer=PillowWriter(fps=clip.info.fps / step))


def _credit(figure, clip: Clip) -> None:
    figure.text(0.02, 0.015, f"Data: {clip.info.credit}", fontsize=8, color="#555555")


def _position(tracking: pd.DataFrame, frame: int, track_id: str):
    row = tracking[(tracking["frame"] == frame) & (tracking["track_id"] == track_id)]
    return None if row.empty else (row["x"].iloc[0], row["y"].iloc[0])

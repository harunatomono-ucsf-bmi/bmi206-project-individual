"""
animation: the cascade algorithm on the toy network of cascade.m (lock node 1, count the nodes that lose all their in-coming arcs)

render (from the project folder, mp4 on the slide background):
  pixi run manim -r 1920,1080 --fps 30 code/animations/cascade_demo.py CascadeDemo --media_dir results/animations
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent)) # code/cascade.py, to check the animation against the real implementation
from style import *
import cascade

# toy network from the header of cascade.m (nodes numbered from 1)
EDGES = [(1, 2), (1, 3), (1, 4), (2, 4), (3, 4), (4, 5), (5, 6), (6, 7), (7, 6)]
POSITIONS = {1: (-5.2, 0.4), 2: (-2.9, 1.7), 3: (-2.9, -0.9), 4: (-0.6, 0.4), 5: (1.8, 0.4), 6: (4.4, 1.0), 7: (4.4, -1.2)}
START = 1
R = 0.38 # node radius


def trace(edges, start):
    """steps of the algorithm, in the order of the recursion in cascade.m: (node, arcs removed, nodes that became blocked)"""
    arcs = set(edges)
    steps = []

    def process(node):
        out = sorted(a for a in arcs if a[0] == node)
        if not out:
            return
        arcs.difference_update(out)
        blocked = sorted(t for _, t in out if not any(b == t for _, b in arcs))
        steps.append((node, out, blocked))
        for b in blocked:
            process(b)

    process(start)
    return steps


def nodes_text(nodes):
    return ' and '.join(str(n) for n in nodes) if len(nodes) < 3 else ', '.join(str(n) for n in nodes[:-1]) + f' and {nodes[-1]}'


class CascadeDemo(Slide):
    def build(self):
        steps = trace(EDGES, START)
        cascade_set = sorted({b for _, _, blocked in steps for b in blocked})
        A = np.zeros((7, 7), dtype=int)
        for i, j in EDGES:
            A[i - 1, j - 1] = 1
        assert cascade_set == [n + 1 for n in cascade.cascade_set(A, START - 1)], 'animation differs from cascade.py'

        pos = {n: np.array([x, y, 0]) for n, (x, y) in POSITIONS.items()}
        circles = {n: Circle(radius=R, color=TEXT_COLOR, stroke_width=3, fill_color=LIGHT_GREY, fill_opacity=1).move_to(pos[n]) for n in pos}
        numbers = {n: plot_text(str(n), 26).move_to(pos[n]) for n in pos}
        arrows = {}
        for a, b in EDGES:
            offset = np.zeros(3)
            if (b, a) in EDGES: # 6 <-> 7, draw the two arcs side by side
                offset = np.array([0.2, 0, 0]) * (1 if a < b else -1)
            arrows[(a, b)] = Arrow(pos[a] + offset, pos[b] + offset, buff=R + 0.02, color=TEXT_COLOR, stroke_width=4, max_tip_length_to_length_ratio=0.2, max_stroke_width_to_length_ratio=8)

        state = {'affected': []}
        title_cn = annot('cascade number', 22)
        counter_title = title_cn.move_to([4.9, 3.3, 0])
        counter = always_redraw(lambda: plot_text(str(len(state['affected'])), 56).next_to(counter_title, DOWN, buff=0.25))
        set_text = always_redraw(lambda: plot_text('cascade set: {' + ', '.join(map(str, sorted(state['affected']))) + '}', 20).next_to(counter, DOWN, buff=0.25))

        def note(text):
            return annot(text, 22).move_to([0, -3.0, 0])

        self.play(FadeIn(VGroup(*circles.values(), *numbers.values())), run_time=1)
        self.play(*[Create(a) for a in arrows.values()], run_time=1.5)
        current = note('a node is blocked when it loses all of its in-coming arcs')
        self.play(FadeIn(current, counter_title))
        self.add(counter, set_text)
        self.wait(2.5)

        def swap(text):
            nonlocal current
            new = note(text)
            self.play(FadeOut(current), FadeIn(new), run_time=0.6)
            current = new

        for k, (node, removed, blocked) in enumerate(steps):
            swap(f'lock node {node}: remove its out-going arcs' if k == 0 else f'node {node} is blocked, so remove its out-going arcs')
            self.play(circles[node].animate.set_fill(TEXT_COLOR).set_stroke(TEXT_COLOR), numbers[node].animate.set_color(LIGHT_GREY) if node == START else Indicate(circles[node], color=TEXT_COLOR, scale_factor=1.2), run_time=1)
            self.play(*[a.animate.set_color(GREY).set_opacity(0.5) for a in (arrows[e] for e in removed)], run_time=0.5)
            self.play(*[FadeOut(arrows[e]) for e in removed], run_time=0.8)
            if blocked:
                swap(f'node{"s" if len(blocked) > 1 else ""} {nodes_text(blocked)} {"have" if len(blocked) > 1 else "has"} no in-coming arcs left: blocked')
                state['affected'] = state['affected'] + blocked
                self.play(*[circles[b].animate.set_fill(CASCADE_COLOR).set_stroke(CASCADE_COLOR) for b in blocked], run_time=1)
                self.wait(1.5)
            else:
                targets = sorted({t for _, t in removed})
                swap(f'node{"s" if len(targets) > 1 else ""} {nodes_text(targets)} still {"have" if len(targets) > 1 else "has"} another input: not blocked')
                self.wait(2)

        swap('nodes 6 and 7 feed each other, so they stay alive. cascade number of node 1 = 4')
        self.play(*[Indicate(circles[n], color=TEXT_COLOR, scale_factor=1.15) for n in (6, 7)], run_time=1.5)
        self.wait(3)

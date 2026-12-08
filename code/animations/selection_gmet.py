"""
animation: forward and backward selection by AIC in G. metallireducens (in- and out-degree always kept)

render (from the project folder, mp4 on the slide background):
  pixi run manim -r 1920,1080 --fps 30 code/animations/selection_gmet.py SelectionGmet --media_dir results/animations
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).parent))
from style import *

TERMS = {'cascade_number': 'CN', 'bridging_centrality': 'BrC', 'betweenness': 'BC', 'clustering': 'CC'} # abbreviations (cascade number, bridging centrality, betweenness centrality, clustering coefficient)
DEGREE = ['in_deg', 'out_deg']


def load_gmet():
    """G. metallireducens reactions with z-scored predictors (log1p except clustering), as in the notebook"""
    d = pd.read_csv('results/reaction_table.csv')
    d = d[d.species == 'gmet'].reset_index(drop=True)
    for col in DEGREE + list(TERMS):
        x = d[col] if col == 'clustering' else np.log1p(d[col])
        d['z_' + col] = (x - x.mean()) / x.std()
    return d


def search(d, direction):
    """forward or backward selection by AIC, returns the rounds: (model before, aic before, {candidate: aic}, chosen or None)"""
    def aic(metrics):
        cols = ['z_' + c for c in DEGREE + list(metrics)]
        return sm.Logit(d.essential, sm.add_constant(d[cols])).fit(disp=0).aic

    selected = [] if direction == 'forward' else list(TERMS)
    current, rounds = aic(selected), []
    while True:
        if direction == 'forward':
            options = {c: aic(selected + [c]) for c in TERMS if c not in selected}
        else:
            options = {c: aic([s for s in selected if s != c]) for c in selected}
        if not options:
            break
        best = min(options, key=options.get)
        chosen = best if options[best] < current else None
        rounds.append((list(selected), current, options, chosen))
        if chosen is None:
            break
        selected = selected + [chosen] if direction == 'forward' else [s for s in selected if s != chosen]
        current = options[chosen]
    return rounds, selected, current


def model_text(metrics):
    return 'in-degree + out-degree' + ''.join(f' + {TERMS[m]}' for m in TERMS if m in metrics)


class SelectionGmet(Slide):
    def build(self):
        d = load_gmet()
        panels = {'forward': -3.55, 'backward': 3.55} # x of the panel centers
        searches = {k: search(d, k) for k in panels}
        LABEL_X, ZERO_X, DELTA_X, HALF = -3.15, -0.15, 3.0, 1.9 # offsets from the panel center

        def header(direction):
            return annot(f'{direction} selection', 26).move_to([panels[direction], 3.3, 0])

        def model_block(direction, metrics, aic):
            cx = panels[direction]
            text = annot(model_text(metrics), 16).move_to([cx, 2.55, 0])
            value = VGroup(annot('AIC', 18), plot_text(f'{aic:.1f}', 30)).arrange(RIGHT, buff=0.2).move_to([cx, 2.0, 0])
            return VGroup(text, value)

        def round_block(direction, rnd):
            """rows of candidates: bar = AIC of the candidate minus the AIC of the current model"""
            cx = panels[direction]
            before, current, options, chosen = rnd
            deltas = {c: v - current for c, v in options.items()}
            scale = HALF / max(abs(v) for v in deltas.values())
            group = VGroup()
            group.add(Line([cx + ZERO_X, 1.3, 0], [cx + ZERO_X, 1.3 - 0.6 * len(deltas) - 0.1, 0], color=TEXT_COLOR, stroke_width=2))
            for i, (c, v) in enumerate(deltas.items()):
                y = 1.0 - 0.6 * i
                name = ('+ ' if direction == 'forward' else '− ') + TERMS[c]
                label = plot_text(name, 20).move_to([cx + LABEL_X, y, 0], aligned_edge=LEFT)
                length = max(abs(v) * scale, 0.03)
                bar = Rectangle(width=length, height=0.34, fill_opacity=1, stroke_width=0, color=BEST_COLOR if c == chosen else GREY)
                bar.move_to([cx + ZERO_X, y, 0], aligned_edge=LEFT if v > 0 else RIGHT)
                value = plot_text(f'{v:+.1f}'.replace('-', '−'), 20).move_to([cx + DELTA_X, y, 0], aligned_edge=RIGHT)
                group.add(label, bar, value)
            group.add(annot('← lowers AIC     raises AIC →', 14, LIGHT_TEXT_COLOR).move_to([cx + ZERO_X, 1.3 - 0.6 * len(deltas) - 0.45, 0]))
            return group

        def note(direction, rnd):
            _, current, options, chosen = rnd
            if chosen is None:
                text = 'no change lowers the AIC: stop'
            else:
                verb = 'add' if direction == 'forward' else 'drop'
                text = f'{verb} {TERMS[chosen]}  (ΔAIC {options[chosen] - current:+.1f})'.replace('-', '−')
            return annot(text, 20, BEST_COLOR if chosen is None else TEXT_COLOR).move_to([panels[direction], -2.35, 0])

        # intro: both searches at their starting model
        shown = {}
        for direction, (rounds, _, _) in searches.items():
            first_models = rounds[0][0]
            shown[direction] = {'header': header(direction), 'model': model_block(direction, first_models, rounds[0][1])}
        self.play(FadeIn(*[g for s in shown.values() for g in s.values()]), run_time=1.2)
        self.wait(1)

        n_rounds = max(len(r) for r, _, _ in searches.values())
        for i in range(n_rounds):
            anims_in, anims_out = [], []
            for direction, (rounds, _, _) in searches.items():
                if i >= len(rounds):
                    continue
                state = shown[direction]
                if i > 0: # model after the previous round
                    prev = rounds[i - 1]
                    new_model = model_block(direction, rounds[i][0], rounds[i][1])
                    anims_out += [FadeOut(state['model']), FadeOut(state['round']), FadeOut(state['note'])]
                    anims_in.append(FadeIn(new_model))
                    state['model'] = new_model
                state['round'] = round_block(direction, rounds[i])
                state['note'] = note(direction, rounds[i])
                anims_in.append(FadeIn(state['round']))
            if anims_out:
                self.play(*anims_out, run_time=0.7)
            self.play(*anims_in, run_time=1.2)
            self.wait(1.2)
            self.play(*[FadeIn(shown[k]['note']) for k, (r, _, _) in searches.items() if i < len(r)], run_time=0.8)
            self.wait(2.2)

        results = [searches[k][1] for k in panels]
        final = annot('both searches end at ' + model_text(results[0]) + f' (AIC {searches["forward"][2]:.1f})' if set(results[0]) == set(results[1]) else 'the two searches end at different models', 22)
        final.move_to([0, -3.3, 0])
        self.play(FadeIn(final))
        self.wait(3.5)

"""
animation: how adding terms to the logistic regression changes the fit and the AIC in G. metallireducens

render (from the project folder, mp4 on the slide background):
  pixi run manim -r 1920,1080 --fps 30 code/animations/gmet_regression.py GmetRegression --media_dir results/animations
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
ROW_COLORS = {'deg': DEG_COLOR, 'other': GREY, 'paper': PAPER_COLOR, 'best': BEST_COLOR} # same as fig_aic

# the models shown, in order: (metrics added to degree, row type, caption)
MODELS = [([], 'deg', 'in- and out-degree only'),
          (['cascade_number'], 'other', 'cascade number alone helps, but only a little'),
          (['bridging_centrality'], 'other', 'bridging centrality alone helps much more'),
          (['betweenness'], 'other', 'betweenness alone is even better'),
          (['bridging_centrality', 'cascade_number'], 'paper', "the paper's pair: bridging centrality + cascade number"),
          (['betweenness', 'cascade_number'], 'other', 'betweenness + cascade number has a very low AIC'),
          (['betweenness', 'cascade_number', 'clustering'], 'best', 'clustering adds nothing (AIC change of 0.1)')]


def load_gmet():
    """G. metallireducens reactions with z-scored predictors (log1p except clustering), as in the notebook"""
    d = pd.read_csv('results/reaction_table.csv')
    d = d[d.species == 'gmet'].reset_index(drop=True)
    for col in DEGREE + list(TERMS):
        x = d[col] if col == 'clustering' else np.log1p(d[col])
        d['z_' + col] = (x - x.mean()) / x.std()
    return d


def fit_models(d, bins=10):
    """for every model: AIC, linear predictor of each reaction, and the observed fraction essential in equal-count bins of it"""
    out = []
    for metrics, kind, caption in MODELS:
        cols = ['z_' + c for c in DEGREE + metrics]
        res = sm.Logit(d.essential, sm.add_constant(d[cols])).fit(disp=0)
        eta = np.asarray(sm.add_constant(d[cols]) @ res.params)
        group = pd.qcut(eta, bins, labels=False)
        binned = pd.DataFrame({'eta': eta, 'y': d.essential, 'g': group}).groupby('g').mean()
        out.append({'metrics': metrics, 'kind': kind, 'caption': caption, 'aic': res.aic, 'eta': eta,
                    'bin_x': binned.eta.values, 'bin_y': binned.y.values})
    return out


def formula(metrics, font_size=22):
    """'essential ~ in-degree + out-degree + CN + ...'"""
    return annot('essential ~ in-degree + out-degree' + ''.join(f' + {TERMS[m]}' for m in metrics), font_size)


class GmetRegression(Slide):
    def build(self):
        d = load_gmet()
        models = fit_models(d)
        essential = d.essential.values
        rng = np.random.default_rng(0)
        jitter = rng.uniform(0, 0.05, len(d))

        # left: logistic curve, every reaction at its linear predictor (x) and outcome (y)
        X_MIN, X_MAX = -4.5, 3
        axes = Axes(x_range=[X_MIN, X_MAX, 1], y_range=[0, 1, 0.5], x_length=6.8, y_length=3.3, tips=False).move_to([-2.9, -0.35, 0]) # only used for the coordinates, the axis lines are drawn below
        x_ticks = VGroup(*[plot_text(str(t), 16).next_to(axes.c2p(t, 0), DOWN, buff=0.12) for t in range(-4, 4, 2)])
        y_ticks = VGroup(*[plot_text(str(t), 16).next_to(axes.c2p(X_MIN, t), LEFT, buff=0.12) for t in (0, 0.5, 1)])
        x_label = plot_text('fitted log-odds of being essential', 18).next_to(axes, DOWN, buff=0.45)
        y_label = plot_text('essential fraction', 18).rotate(PI / 2).next_to(axes, LEFT, buff=0.55)
        axis_lines = VGroup(Line(axes.c2p(X_MIN, 0), axes.c2p(X_MAX, 0)), Line(axes.c2p(X_MIN, 0), axes.c2p(X_MIN, 1)),
                            *[Line(axes.c2p(t, 0), axes.c2p(t, 0) + DOWN * 0.08) for t in range(-4, 4, 2)],
                            *[Line(axes.c2p(X_MIN, t), axes.c2p(X_MIN, t) + LEFT * 0.08) for t in (0, 0.5, 1)]).set_color(TEXT_COLOR).set_stroke(width=2)
        curve = axes.plot(lambda x: 1 / (1 + np.exp(-x)), x_range=[X_MIN, X_MAX], color=LIGHT_TEXT_COLOR, stroke_width=3)

        def place(x, y):
            return axes.c2p(np.clip(x, X_MIN + 0.05, X_MAX - 0.05), y)

        y_pos = np.where(essential == 1, 1 - jitter, jitter)
        dots = VGroup(*[Dot(radius=0.028, fill_opacity=0.6, stroke_width=0,
                            color=ESSENTIAL_COLOR if e else NONESSENTIAL_COLOR) for e in essential])
        bins = VGroup(*[Circle(radius=0.1, color=TEXT_COLOR, stroke_width=3, fill_opacity=0) for _ in range(len(models[0]['bin_x']))])

        # state of the current transition
        state = {'a': models[0], 'b': models[0]}
        alpha = ValueTracker(0)

        def mix(key):
            t = alpha.get_value()
            return state['a'][key] * (1 - t) + state['b'][key] * t

        def update_dots(_):
            for dot, x, y in zip(dots, mix('eta'), y_pos):
                dot.move_to(place(x, y))

        def update_bins(_):
            for b, x, y in zip(bins, mix('bin_x'), mix('bin_y')):
                b.move_to(place(x, y))

        dots.add_updater(update_dots)
        bins.add_updater(update_bins)

        legend = VGroup(VGroup(Dot(color=ESSENTIAL_COLOR, radius=0.07), annot('essential reaction', 16)).arrange(RIGHT, buff=0.12),
                        VGroup(Dot(color=NONESSENTIAL_COLOR, radius=0.07), annot('non-essential reaction', 16)).arrange(RIGHT, buff=0.12),
                        VGroup(Circle(radius=0.08, color=TEXT_COLOR, stroke_width=3), annot('observed fraction essential, 10 bins', 16)).arrange(RIGHT, buff=0.12),
                        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([-3.6, 2.35, 0])
        legend.align_to(axes, LEFT).shift(RIGHT * 0.2)

        # right: AIC of every model, bars show the improvement over degree only
        base_aic = models[0]['aic']
        BAR_X0, BAR_MAX, PITCH = 3.55, 2.3, 0.5
        max_gain = base_aic - min(m['aic'] for m in models)
        rows = []
        for i, m in enumerate(models):
            y = 1.75 - i * PITCH
            names = '(degree only)' if not m['metrics'] else ' '.join('+ ' + TERMS[k] for k in TERMS if k in m['metrics'])
            label = plot_text(names, 17).move_to([BAR_X0 - 0.15, y, 0], aligned_edge=RIGHT)
            width = max((base_aic - m['aic']) / max_gain * BAR_MAX, 0.04)
            bar = Rectangle(width=width, height=0.3, color=ROW_COLORS[m['kind']], fill_opacity=1, stroke_width=0).move_to([BAR_X0, y, 0], aligned_edge=LEFT)
            value = plot_text(f"{m['aic']:.1f}", 17).next_to(bar, RIGHT, buff=0.1)
            rows.append(VGroup(label, bar, value))
        marker = Triangle(color=TEXT_COLOR, fill_opacity=1, stroke_width=0).scale(0.09).rotate(-PI / 2).move_to([1.2, rows[0][0].get_y(), 0]) # marks the current model

        aic_name = annot('AIC', 24).move_to([-1.2, 2.55, 0])
        aic_readout = always_redraw(lambda: plot_text(f"{mix('aic'):.1f}", 40).next_to(aic_name, RIGHT, buff=0.25))

        # ----- timeline
        self.play(Create(axis_lines), FadeIn(x_ticks, y_ticks, x_label, y_label), run_time=1)
        self.play(Create(curve), FadeIn(legend), run_time=0.7)
        self.add(dots, bins)
        update_dots(None), update_bins(None)
        self.play(FadeIn(dots), FadeIn(bins), run_time=1)

        current_formula = formula([]).move_to([-3.6, -3.1, 0]).align_to(axes, LEFT)
        self.play(FadeIn(rows[0], marker, current_formula, aic_name), run_time=0.7)
        self.add(aic_readout)
        self.wait(1)

        for i in range(1, len(models)):
            state['a'], state['b'] = models[i - 1], models[i]
            alpha.set_value(0)
            new_formula = formula(models[i]['metrics']).move_to(current_formula, aligned_edge=LEFT)
            self.play(alpha.animate.set_value(1), FadeIn(rows[i], shift=RIGHT * 0.3), marker.animate.set_y(rows[i][0].get_y()),
                      FadeOut(current_formula), FadeIn(new_formula), run_time=1.8, rate_func=smoothstep)
            current_formula = new_formula
            state['a'] = models[i]
            alpha.set_value(0)
            self.wait(0.5)
        self.wait(1.5)

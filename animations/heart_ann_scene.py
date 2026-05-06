# from manim import *
# import math


# class HeartDiseaseANNScene(Scene):
#     def construct(self):
#         self.camera.background_color = "#070B1A"

#         title = Text(
#             "Heart Disease Prediction",
#             font_size=46
#         ).set_color_by_gradient("#7AA2FF", "#B66DFF")

#         subtitle = Text(
#             "Artificial Neural Network from Raw Python",
#             font_size=24,
#             color=GRAY_B
#         ).next_to(title, DOWN, buff=0.3)

#         self.play(Write(title), FadeIn(subtitle, shift=DOWN), run_time=1.5)
#         self.wait(0.8)
#         self.play(FadeOut(title), FadeOut(subtitle), run_time=0.8)

#         self.show_dataset_features()
#         self.show_normalization()
#         self.show_neural_network()
#         self.show_forward_propagation()
#         self.show_sigmoid_decision()
#         self.show_training_loop()
#         self.show_final_prediction()

#     def make_heading(self, text):
#         heading = Text(
#             text,
#             font_size=32,
#             color=BLUE_B
#         )
#         heading.to_edge(UP)
#         heading.shift(DOWN * 0.45)
#         return heading

#     def make_card(self, width, height, color=BLUE_C):
#         return RoundedRectangle(
#             corner_radius=0.2,
#             width=width,
#             height=height,
#             stroke_color=color,
#             stroke_width=2,
#             fill_color="#111A33",
#             fill_opacity=0.9
#         )

#     def show_dataset_features(self):
#         heading = self.make_heading("Patient Health Features")

#         features = [
#             "Age",
#             "Sex",
#             "Chest Pain Type",
#             "Blood Pressure",
#             "Cholesterol",
#             "Fasting Blood Sugar",
#             "ECG Result",
#             "Max Heart Rate",
#             "Exercise Angina",
#             "Oldpeak",
#             "ST Slope",
#             "Major Vessels",
#             "Thal"
#         ]

#         feature_group = VGroup()

#         for i, feature in enumerate(features):
#             box = self.make_card(3.1, 0.45, BLUE_C)
#             label = Text(feature, font_size=17, color=WHITE)
#             label.move_to(box.get_center())

#             item = VGroup(box, label)

#             row = i // 3
#             col = i % 3

#             x = -3.6 + col * 3.6
#             y = 1.65 - row * 0.65

#             item.move_to([x, y, 0])
#             feature_group.add(item)

#         self.play(FadeIn(heading), run_time=0.6)

#         self.play(
#             LaggedStart(
#                 *[FadeIn(item, scale=0.85) for item in feature_group],
#                 lag_ratio=0.06
#             ),
#             run_time=2
#         )

#         self.wait(1)

#         self.play(
#             FadeOut(feature_group),
#             FadeOut(heading),
#             run_time=0.8
#         )

#     def show_normalization(self):
#         heading = self.make_heading("Step 1: Normalize Medical Values")

#         equation_box = self.make_card(8.2, 0.9, PURPLE_B)
#         equation_text = Text(
#             "x_norm = (x - x_min) / (x_max - x_min)",
#             font_size=28,
#             color=WHITE
#         )
#         equation = VGroup(equation_box, equation_text)
#         equation_text.move_to(equation_box.get_center())
#         equation.shift(UP * 1.7)

#         raw_box = self.make_card(3.4, 1.25, BLUE_C)
#         raw_box.shift(LEFT * 3)

#         raw_text = VGroup(
#             Text("Blood Pressure", font_size=22, color=GRAY_A),
#             Text("145 mmHg", font_size=32, color=BLUE_B)
#         ).arrange(DOWN, buff=0.15)
#         raw_text.move_to(raw_box)

#         norm_box = self.make_card(3.4, 1.25, GREEN_C)
#         norm_box.shift(RIGHT * 3)

#         norm_text = VGroup(
#             Text("Normalized", font_size=22, color=GRAY_A),
#             Text("0.62", font_size=32, color=GREEN_B)
#         ).arrange(DOWN, buff=0.15)
#         norm_text.move_to(norm_box)

#         arrow = Arrow(
#             raw_box.get_right(),
#             norm_box.get_left(),
#             buff=0.25,
#             color=BLUE_B,
#             stroke_width=5
#         )

#         self.play(FadeIn(heading), run_time=0.6)
#         self.play(FadeIn(equation, shift=DOWN), run_time=0.8)
#         self.play(
#             FadeIn(raw_box),
#             FadeIn(raw_text),
#             GrowArrow(arrow),
#             FadeIn(norm_box),
#             FadeIn(norm_text),
#             run_time=1.4
#         )

#         self.wait(1.2)

#         self.play(
#             FadeOut(heading),
#             FadeOut(equation),
#             FadeOut(raw_box),
#             FadeOut(raw_text),
#             FadeOut(norm_box),
#             FadeOut(norm_text),
#             FadeOut(arrow),
#             run_time=0.8
#         )

#     def create_neural_network_visual(self):
#         layer_sizes = [7, 8, 5, 1]
#         layer_names = [
#             "Input Layer\n13 features",
#             "Hidden Layer 1\nReLU",
#             "Hidden Layer 2\nReLU",
#             "Output\nSigmoid"
#         ]

#         x_positions = [-5.2, -1.8, 1.8, 5.0]

#         layers = []
#         all_neurons = VGroup()

#         for layer_index, size in enumerate(layer_sizes):
#             layer = VGroup()

#             for i in range(size):
#                 neuron = Circle(
#                     radius=0.18,
#                     stroke_color=BLUE_B,
#                     stroke_width=2,
#                     fill_color="#111A33",
#                     fill_opacity=1
#                 )

#                 y_gap = 0.52
#                 y = ((size - 1) / 2 - i) * y_gap
#                 neuron.move_to([x_positions[layer_index], y, 0])
#                 layer.add(neuron)

#             layers.append(layer)
#             all_neurons.add(layer)

#         edges = VGroup()

#         for i in range(len(layers) - 1):
#             for neuron_a in layers[i]:
#                 for neuron_b in layers[i + 1]:
#                     line = Line(
#                         neuron_a.get_center(),
#                         neuron_b.get_center(),
#                         color=BLUE_E,
#                         stroke_opacity=0.25,
#                         stroke_width=1
#                     )
#                     edges.add(line)

#         labels = VGroup()

#         for i, name in enumerate(layer_names):
#             label = Text(
#                 name,
#                 font_size=20,
#                 color=GRAY_A,
#                 line_spacing=0.8
#             )
#             label.next_to(layers[i], DOWN, buff=0.35)
#             labels.add(label)

#         input_note = Text(
#             "Only 7 input dots shown visually; actual input vector has 13 medical features.",
#             font_size=20,
#             color=GRAY_B
#         )
#         input_note.to_edge(DOWN)

#         return all_neurons, layers, edges, labels, input_note

#     def show_neural_network(self):
#         heading = self.make_heading("Step 2: Neural Network Architecture")

#         network, layers, edges, labels, input_note = self.create_neural_network_visual()

#         self.play(FadeIn(heading), run_time=0.6)
#         self.play(Create(edges), run_time=1.8)
#         self.play(
#             LaggedStart(
#                 *[FadeIn(layer, scale=0.85) for layer in layers],
#                 lag_ratio=0.15
#             ),
#             run_time=1.4
#         )
#         self.play(FadeIn(labels), FadeIn(input_note), run_time=0.8)

#         self.wait(1.2)

#         self.network_heading = heading
#         self.network = network
#         self.layers = layers
#         self.edges = edges
#         self.labels = labels
#         self.input_note = input_note

#     def show_forward_propagation(self):
#         new_heading = self.make_heading("Step 3: Forward Propagation")

#         self.play(
#             FadeOut(self.network_heading),
#             FadeIn(new_heading),
#             run_time=0.6
#         )

#         self.network_heading = new_heading

#         formula_box_1 = self.make_card(5.8, 0.55, PURPLE_B)
#         formula_1 = Text(
#             "z = w1*x1 + w2*x2 + ... + b",
#             font_size=23,
#             color=WHITE
#         )
#         formula_1.move_to(formula_box_1)

#         formula_box_2 = self.make_card(3.2, 0.55, GREEN_C)
#         formula_2 = Text(
#             "a = ReLU(z)",
#             font_size=23,
#             color=WHITE
#         )
#         formula_2.move_to(formula_box_2)

#         formulas = VGroup(
#             VGroup(formula_box_1, formula_1),
#             VGroup(formula_box_2, formula_2)
#         ).arrange(DOWN, buff=0.25)

#         formulas.to_edge(DOWN)
#         formulas.shift(UP * 0.15)

#         self.play(FadeOut(self.input_note), FadeIn(formulas), run_time=0.8)

#         for layer in self.layers:
#             glow_anims = []
#             reset_anims = []

#             for neuron in layer:
#                 glow_anims.append(
#                     neuron.animate.set_fill(BLUE_D, opacity=1).set_stroke(BLUE_A, width=4)
#                 )

#                 reset_anims.append(
#                     neuron.animate.set_fill("#111A33", opacity=1).set_stroke(BLUE_B, width=2)
#                 )

#             self.play(*glow_anims, run_time=0.35)
#             self.play(*reset_anims, run_time=0.2)

#         self.wait(0.8)

#         self.play(FadeOut(formulas), run_time=0.6)

#     def show_sigmoid_decision(self):
#         new_heading = self.make_heading("Step 4: Convert Output Into Risk Probability")

#         self.play(
#             FadeOut(self.network_heading),
#             FadeIn(new_heading),
#             FadeOut(self.edges),
#             FadeOut(self.network),
#             FadeOut(self.labels),
#             run_time=0.8
#         )

#         self.network_heading = new_heading

#         formula_box = self.make_card(5.3, 0.75, PURPLE_B)
#         formula_text = Text(
#             "sigmoid(z) = 1 / (1 + e^(-z))",
#             font_size=25,
#             color=WHITE
#         )
#         formula_text.move_to(formula_box)
#         formula = VGroup(formula_box, formula_text)
#         formula.shift(UP * 1.8)

#         axes = Axes(
#             x_range=[-6, 6, 2],
#             y_range=[0, 1, 0.25],
#             x_length=6.2,
#             y_length=3.0,
#             axis_config={
#                 "color": GRAY_B,
#                 "stroke_width": 2
#             }
#         )
#         axes.shift(DOWN * 0.5)

#         curve = axes.plot(
#             lambda x: 1 / (1 + math.exp(-x)),
#             color=BLUE_B,
#             stroke_width=4
#         )

#         low_label = Text("Low Risk", font_size=22, color=GREEN_B)
#         low_label.next_to(axes, LEFT, buff=0.35)

#         high_label = Text("High Risk", font_size=22, color=RED_B)
#         high_label.next_to(axes, RIGHT, buff=0.35)

#         threshold = DashedLine(
#             axes.c2p(0, 0),
#             axes.c2p(0, 1),
#             color=YELLOW,
#             stroke_width=3
#         )

#         threshold_text = Text("decision boundary", font_size=18, color=YELLOW)
#         threshold_text.next_to(threshold, UP, buff=0.15)

#         self.play(FadeIn(formula, shift=DOWN), run_time=0.8)
#         self.play(Create(axes), Create(curve), run_time=1.5)
#         self.play(
#             FadeIn(low_label),
#             FadeIn(high_label),
#             Create(threshold),
#             FadeIn(threshold_text),
#             run_time=0.9
#         )

#         self.wait(1.2)

#         self.play(
#             FadeOut(formula),
#             FadeOut(axes),
#             FadeOut(curve),
#             FadeOut(low_label),
#             FadeOut(high_label),
#             FadeOut(threshold),
#             FadeOut(threshold_text),
#             run_time=0.8
#         )

#     def show_training_loop(self):
#         new_heading = self.make_heading("Step 5: Training Learns Better Weights")

#         self.play(
#             FadeOut(self.network_heading),
#             FadeIn(new_heading),
#             run_time=0.6
#         )

#         self.network_heading = new_heading

#         steps = [
#             ("Forward Pass", BLUE_B),
#             ("Calculate Error", RED_B),
#             ("Backpropagation", PURPLE_B),
#             ("Update Weights", GREEN_B)
#         ]

#         positions = [
#             [-3.1, 1.15, 0],
#             [3.1, 1.15, 0],
#             [3.1, -1.15, 0],
#             [-3.1, -1.15, 0]
#         ]

#         boxes = VGroup()

#         for i, pair in enumerate(steps):
#             text, color = pair

#             box = self.make_card(3.2, 0.85, color)
#             box.move_to(positions[i])

#             label = Text(text, font_size=23, color=WHITE)
#             label.move_to(box.get_center())

#             item = VGroup(box, label)
#             boxes.add(item)

#         arrows = VGroup(
#             Arrow(boxes[0].get_right(), boxes[1].get_left(), buff=0.25, color=BLUE_B),
#             Arrow(boxes[1].get_bottom(), boxes[2].get_top(), buff=0.25, color=RED_B),
#             Arrow(boxes[2].get_left(), boxes[3].get_right(), buff=0.25, color=PURPLE_B),
#             Arrow(boxes[3].get_top(), boxes[0].get_bottom(), buff=0.25, color=GREEN_B)
#         )

#         loss_box = self.make_card(7.8, 0.65, YELLOW)
#         loss_text = Text(
#             "Loss = difference between predicted risk and actual label",
#             font_size=22,
#             color=WHITE
#         )
#         loss_text.move_to(loss_box)
#         loss = VGroup(loss_box, loss_text)
#         loss.to_edge(DOWN)
#         loss.shift(UP * 0.25)

#         self.play(
#             LaggedStart(
#                 *[FadeIn(box, scale=0.85) for box in boxes],
#                 lag_ratio=0.15
#             ),
#             run_time=1.2
#         )

#         self.play(
#             LaggedStart(
#                 *[GrowArrow(arrow) for arrow in arrows],
#                 lag_ratio=0.15
#             ),
#             run_time=1.0
#         )

#         self.play(FadeIn(loss), run_time=0.8)

#         for _ in range(2):
#             for box in boxes:
#                 self.play(box.animate.scale(1.07), run_time=0.14)
#                 self.play(box.animate.scale(1 / 1.07), run_time=0.14)

#         self.wait(0.8)

#         self.play(
#             FadeOut(boxes),
#             FadeOut(arrows),
#             FadeOut(loss),
#             run_time=0.8
#         )

#     def show_final_prediction(self):
#         new_heading = self.make_heading("Final Prediction")

#         self.play(
#             FadeOut(self.network_heading),
#             FadeIn(new_heading),
#             run_time=0.6
#         )

#         patient_card = self.make_card(5.0, 3.4, BLUE_C)
#         patient_card.shift(LEFT * 3)

#         patient_title = Text("Patient Input", font_size=26, color=BLUE_B)

#         patient_values = VGroup(
#             Text("Age: 52", font_size=20, color=WHITE),
#             Text("BP: 125", font_size=20, color=WHITE),
#             Text("Cholesterol: 212", font_size=20, color=WHITE),
#             Text("Max Heart Rate: 168", font_size=20, color=WHITE),
#             Text("Chest Pain Type: 0", font_size=20, color=WHITE)
#         ).arrange(DOWN, aligned_edge=LEFT, buff=0.18)

#         patient_content = VGroup(patient_title, patient_values)
#         patient_content.arrange(DOWN, buff=0.35)
#         patient_content.move_to(patient_card)

#         result_card = self.make_card(4.3, 2.45, GREEN_C)
#         result_card.shift(RIGHT * 3)

#         result_content = VGroup(
#             Text("Risk Probability", font_size=24, color=GRAY_A),
#             Text("73.4%", font_size=44, color=RED_B),
#             Text("High Risk", font_size=30, color=RED_B)
#         ).arrange(DOWN, buff=0.22)

#         result_content.move_to(result_card)

#         arrow = Arrow(
#             patient_card.get_right(),
#             result_card.get_left(),
#             buff=0.3,
#             color=BLUE_B,
#             stroke_width=5
#         )

#         note = Text(
#             "Educational decision-support model, not a medical diagnosis.",
#             font_size=21,
#             color=GRAY_B
#         )
#         note.to_edge(DOWN)

#         self.play(
#             FadeIn(patient_card),
#             FadeIn(patient_content),
#             run_time=0.9
#         )

#         self.play(GrowArrow(arrow), run_time=0.6)

#         self.play(
#             FadeIn(result_card),
#             FadeIn(result_content, scale=0.85),
#             run_time=1
#         )

#         self.play(FadeIn(note), run_time=0.6)

#         self.wait(1.8)

#         self.play(
#             FadeOut(patient_card),
#             FadeOut(patient_content),
#             FadeOut(result_card),
#             FadeOut(result_content),
#             FadeOut(arrow),
#             FadeOut(note),
#             FadeOut(new_heading),
#             run_time=0.9
#         )

#         final = VGroup(
#             Text("Heart Disease Prediction", font_size=42, color=BLUE_B),
#             Text("Raw Python ANN + Manim Visualization", font_size=26, color=GRAY_A)
#         ).arrange(DOWN, buff=0.35)

#         self.play(FadeIn(final, scale=0.9), run_time=1.1)
#         self.wait(1.5)


from manim import *
import math
import numpy as np


# ─── Palette ────────────────────────────────────────────────────────────────
BG       = "#04091A"
CARD_BG  = "#0B1530"
ACCENT   = "#4F8EF7"
ACCENT2  = "#9B59FF"
ACCENT3  = "#00D4B4"
WARN     = "#FF4B6B"
GOLD     = "#F5C842"
SOFT     = "#8FA3C8"
WHITE    = "#F0F4FF"


def ease_in_out_sine(t):
    return -(math.cos(math.pi * t) - 1) / 2


# ─── Helpers ────────────────────────────────────────────────────────────────
def glow_circle(radius=0.22, base_color=ACCENT, fill_color=CARD_BG):
    outer = Circle(radius=radius + 0.08, stroke_color=base_color,
                   stroke_width=1, stroke_opacity=0.25, fill_opacity=0)
    inner = Circle(radius=radius, stroke_color=base_color,
                   stroke_width=2, fill_color=fill_color, fill_opacity=1)
    return VGroup(outer, inner)


def glass_card(w, h, border=ACCENT, opacity=0.92):
    rect = RoundedRectangle(corner_radius=0.22, width=w, height=h,
                            stroke_color=border, stroke_width=1.8,
                            fill_color=CARD_BG, fill_opacity=opacity)
    sheen = RoundedRectangle(corner_radius=0.22, width=w * 0.96, height=h * 0.12,
                             stroke_width=0, fill_color=WHITE, fill_opacity=0.04)
    sheen.align_to(rect, UP).shift(DOWN * 0.1)
    return VGroup(rect, sheen)


def pill(text_str, color=ACCENT, font_size=18):
    t = Text(text_str, font_size=font_size, color=WHITE)
    bg = RoundedRectangle(corner_radius=0.18,
                          width=t.width + 0.45, height=t.height + 0.28,
                          stroke_color=color, stroke_width=1.5,
                          fill_color=color, fill_opacity=0.18)
    t.move_to(bg)
    return VGroup(bg, t)


# ════════════════════════════════════════════════════════════════════════════
class HeartDiseaseANNScene(Scene):

    def construct(self):
        self.camera.background_color = BG
        self._title_scene()
        self._features_scene()
        self._normalization_scene()
        self._network_scene()
        self._forward_prop_scene()
        self._sigmoid_scene()
        self._training_scene()
        self._prediction_scene()
        self._outro_scene()

    # ── Reusable heading ────────────────────────────────────────────────────
    def _heading(self, text, color=ACCENT):
        h = Text(text, font_size=34, color=color)
        h.to_edge(UP).shift(DOWN * 0.5)
        sep = Line(LEFT * 6.8, RIGHT * 6.8,
                   stroke_color=color, stroke_width=1, stroke_opacity=0.35)
        sep.next_to(h, DOWN, buff=0.12)
        return VGroup(h, sep)

    def _fade_heading(self, old, new_text, color=ACCENT, run_time=0.55):
        new = self._heading(new_text, color)
        self.play(FadeOut(old, shift=UP * 0.18),
                  FadeIn(new, shift=DOWN * 0.18), run_time=run_time)
        return new

    # ════════════════════════════════════════════════════════════════════════
    def _title_scene(self):
        # Animated background grid
        grid_lines = VGroup()
        for x in np.arange(-7, 7.5, 1.4):
            grid_lines.add(Line([x, -5, 0], [x, 5, 0],
                                stroke_color=ACCENT, stroke_opacity=0.06, stroke_width=1))
        for y in np.arange(-4.5, 5, 1.4):
            grid_lines.add(Line([-8, y, 0], [8, y, 0],
                                stroke_color=ACCENT, stroke_opacity=0.06, stroke_width=1))

        # Subtle pulse rings
        ring1 = Circle(radius=2.2, stroke_color=ACCENT2,
                       stroke_width=1.2, stroke_opacity=0.18, fill_opacity=0)
        ring2 = Circle(radius=3.6, stroke_color=ACCENT,
                       stroke_width=0.8, stroke_opacity=0.10, fill_opacity=0)

        title = Text("Heart Disease Prediction",
                     font_size=52, color=WHITE)
        title.set_color_by_gradient(ACCENT, ACCENT2)

        subtitle = Text("Artificial Neural Network · Visualized",
                        font_size=22, color=SOFT)
        subtitle.next_to(title, DOWN, buff=0.45)

        badge = pill("Educational Model", ACCENT3, 18)
        badge.next_to(subtitle, DOWN, buff=0.5)

        self.play(FadeIn(grid_lines, run_time=0.6))
        self.play(GrowFromCenter(ring1), GrowFromCenter(ring2), run_time=0.7)
        self.play(Write(title, run_time=1.3),
                  FadeIn(subtitle, shift=DOWN * 0.3, run_time=0.9))
        self.play(FadeIn(badge, scale=0.9), run_time=0.5)
        self.wait(0.9)
        self.play(FadeOut(VGroup(grid_lines, ring1, ring2, title, subtitle, badge),
                          run_time=0.7))

    # ════════════════════════════════════════════════════════════════════════
    def _features_scene(self):
        hg = self._heading("Patient Health Features · 13 Clinical Variables")
        self.play(FadeIn(hg, shift=DOWN * 0.15), run_time=0.55)

        features = [
            ("Age",               ACCENT),
            ("Sex",               ACCENT2),
            ("Chest Pain Type",   WARN),
            ("Blood Pressure",    ACCENT3),
            ("Cholesterol",       GOLD),
            ("Fasting Blood Sugar", ACCENT),
            ("ECG Result",        ACCENT2),
            ("Max Heart Rate",    WARN),
            ("Exercise Angina",   ACCENT3),
            ("Oldpeak",           GOLD),
            ("ST Slope",          ACCENT),
            ("Major Vessels",     ACCENT2),
            ("Thal",              WARN),
        ]

        cards = VGroup()
        for i, (name, col) in enumerate(features):
            c = glass_card(3.1, 0.48, col, 0.88)
            dot = Circle(radius=0.06, fill_color=col, fill_opacity=1,
                         stroke_width=0)
            lbl = Text(name, font_size=17, color=WHITE)
            dot.next_to(lbl, LEFT, buff=0.14)
            grp = VGroup(dot, lbl).arrange(RIGHT, buff=0.14)
            grp.move_to(c)
            cards.add(VGroup(c, grp))

        cols, rows = 3, 5
        for idx, card in enumerate(cards):
            r, co = divmod(idx, cols)
            card.move_to([(-3.5 + co * 3.5), (1.75 - r * 0.72), 0])

        self.play(
            LaggedStart(*[FadeIn(c, scale=0.82, shift=UP * 0.08)
                          for c in cards], lag_ratio=0.055),
            run_time=1.9
        )
        self.wait(0.9)
        self.play(FadeOut(VGroup(hg, cards), run_time=0.65))

    # ════════════════════════════════════════════════════════════════════════
    def _normalization_scene(self):
        hg = self._heading("Step 1 — Normalize All Features to [0, 1]", ACCENT3)
        self.play(FadeIn(hg, shift=DOWN * 0.15), run_time=0.55)

        # Formula card
        fc = glass_card(7.6, 0.82, ACCENT2, 0.9)
        ft = Text("x_norm  =  (x − x_min) / (x_max − x_min)",
                  font_size=26, color=WHITE)
        ft.move_to(fc)
        formula = VGroup(fc, ft).shift(UP * 1.9)

        # Raw value
        raw_c = glass_card(3.2, 1.3, ACCENT, 0.9)
        raw_c.shift(LEFT * 3.2)
        raw_label = Text("Blood Pressure", font_size=20, color=SOFT)
        raw_val   = Text("145 mmHg", font_size=36, color=ACCENT)
        raw_val.set_color_by_gradient(ACCENT, ACCENT2)
        VGroup(raw_label, raw_val).arrange(DOWN, buff=0.18).move_to(raw_c)

        # Arrow
        arr = Arrow(raw_c.get_right(), [0.6, raw_c.get_center()[1], 0],
                    buff=0.2, color=ACCENT2, stroke_width=4,
                    max_tip_length_to_length_ratio=0.18)

        # Norm value
        norm_c = glass_card(3.2, 1.3, ACCENT3, 0.9)
        norm_c.shift(RIGHT * 3.2)
        norm_label = Text("Normalized", font_size=20, color=SOFT)
        norm_val   = Text("0.62", font_size=42, color=ACCENT3)
        VGroup(norm_label, norm_val).arrange(DOWN, buff=0.18).move_to(norm_c)

        self.play(FadeIn(formula, shift=DOWN * 0.2), run_time=0.7)
        self.play(FadeIn(raw_c), FadeIn(raw_label), FadeIn(raw_val), run_time=0.6)
        self.play(GrowArrow(arr), run_time=0.5)
        self.play(FadeIn(norm_c), FadeIn(norm_label), FadeIn(norm_val), run_time=0.6)

        # Animate norm value counting up (decorative)
        for v in ["0.18", "0.35", "0.49", "0.62"]:
            new_v = Text(v, font_size=42, color=ACCENT3).move_to(norm_val)
            self.play(Transform(norm_val, new_v), run_time=0.22)

        self.wait(0.9)
        self.play(FadeOut(VGroup(hg, formula, raw_c, raw_label, raw_val,
                                 arr, norm_c, norm_label, norm_val), run_time=0.65))

    # ════════════════════════════════════════════════════════════════════════
    def _build_network(self):
        """Return (layers_vgroup, edges_vgroup, label_vgroup, layer_list)."""
        layer_sizes = [6, 8, 6, 1]
        x_pos       = [-5.0, -1.7, 1.7, 5.0]
        layer_names = [
            "Input Layer\n13 features",
            "Hidden 1\nReLU",
            "Hidden 2\nReLU",
            "Output\nSigmoid",
        ]
        colors = [ACCENT, ACCENT2, ACCENT2, WARN]

        all_layers = []
        all_neurons = VGroup()

        for li, size in enumerate(layer_sizes):
            layer = VGroup()
            y_gap = 0.6
            for i in range(size):
                n = glow_circle(0.20, colors[li])
                n.move_to([x_pos[li], ((size - 1) / 2 - i) * y_gap, 0])
                layer.add(n)
            all_layers.append(layer)
            all_neurons.add(layer)

        edges = VGroup()
        for i in range(len(all_layers) - 1):
            for na in all_layers[i]:
                for nb in all_layers[i + 1]:
                    e = Line(na.get_center(), nb.get_center(),
                             stroke_color=ACCENT, stroke_opacity=0.15,
                             stroke_width=0.9)
                    edges.add(e)

        labels = VGroup()
        for i, name in enumerate(layer_names):
            lbl = Text(name, font_size=18, color=SOFT, line_spacing=0.85)
            lbl.next_to(all_layers[i], DOWN, buff=0.38)
            labels.add(lbl)

        return all_neurons, edges, labels, all_layers

    def _network_scene(self):
        hg = self._heading("Step 2 — Neural Network Architecture", ACCENT2)
        self.play(FadeIn(hg, shift=DOWN * 0.15), run_time=0.55)

        network, edges, labels, layer_list = self._build_network()

        self.play(Create(edges, run_time=1.6, lag_ratio=0.002))
        self.play(
            LaggedStart(*[GrowFromCenter(layer) for layer in layer_list],
                        lag_ratio=0.18),
            run_time=1.3
        )
        self.play(FadeIn(labels, lag_ratio=0.12), run_time=0.7)

        # Small architecture note
        note = Text("Neurons shown are representative — actual input has 13 features.",
                    font_size=17, color=SOFT)
        note.to_edge(DOWN).shift(UP * 0.25)
        self.play(FadeIn(note, run_time=0.5))
        self.wait(1.0)

        # Store for next scene
        self._net = (network, edges, labels, layer_list, note)
        self._hg_net = hg

    # ════════════════════════════════════════════════════════════════════════
    def _forward_prop_scene(self):
        network, edges, labels, layer_list, note = self._net
        hg = self._fade_heading(self._hg_net,
                                "Step 3 — Forward Propagation", ACCENT)

        # Formula strip
        f1c = glass_card(5.6, 0.55, ACCENT2)
        f1t = Text("z  =  w₁x₁ + w₂x₂ + … + wₙxₙ + b",
                   font_size=21, color=WHITE).move_to(f1c)
        f2c = glass_card(3.2, 0.55, ACCENT3)
        f2t = Text("a  =  ReLU(z)  =  max(0, z)",
                   font_size=21, color=WHITE).move_to(f2c)
        fstrip = VGroup(
            VGroup(f1c, f1t), VGroup(f2c, f2t)
        ).arrange(DOWN, buff=0.22)
        fstrip.to_edge(DOWN).shift(UP * 0.18)

        self.play(FadeOut(note), FadeIn(fstrip, shift=UP * 0.18), run_time=0.7)

        # Pulse signal across layers
        for li, layer in enumerate(layer_list):
            glows, resets = [], []
            col = [ACCENT, ACCENT2, ACCENT2, WARN][li]
            for n in layer:
                inner = n[1]
                glows.append(inner.animate.set_fill(col, 1)
                                         .set_stroke(WHITE, 3))
                resets.append(inner.animate.set_fill(CARD_BG, 1)
                                           .set_stroke(col, 2))
            self.play(*glows, run_time=0.3)
            self.play(*resets, run_time=0.22)

        # Signal travelling dots (decorative)
        for i in range(len(layer_list) - 1):
            src = layer_list[i][len(layer_list[i]) // 2].get_center()
            dst = layer_list[i + 1][len(layer_list[i + 1]) // 2].get_center()
            dot = Dot(point=src, radius=0.09, color=GOLD)
            self.play(FadeIn(dot, run_time=0.1))
            self.play(dot.animate.move_to(dst), run_time=0.32)
            self.play(FadeOut(dot, run_time=0.12))

        self.wait(0.6)
        self.play(FadeOut(fstrip), run_time=0.5)
        self._net_state = (network, edges, labels, layer_list, hg)

    # ════════════════════════════════════════════════════════════════════════
    def _sigmoid_scene(self):
        network, edges, labels, layer_list, prev_hg = self._net_state
        hg = self._fade_heading(prev_hg,
                                "Step 4 — Sigmoid: Probability Output", WARN)

        # Fade out network
        self.play(FadeOut(network), FadeOut(edges), FadeOut(labels), run_time=0.6)

        # Formula
        fc = glass_card(5.4, 0.72, ACCENT2, 0.9)
        ft = Text("σ(z)  =  1 / (1 + e^(−z))",
                  font_size=26, color=WHITE).move_to(fc)
        formula = VGroup(fc, ft).shift(UP * 1.95)

        # Axes
        ax = Axes(x_range=[-6, 6, 2], y_range=[0, 1, 0.25],
                  x_length=6.5, y_length=2.9,
                  axis_config={"color": SOFT, "stroke_width": 1.5,
                               "include_tip": True, "tip_length": 0.18})
        ax.shift(DOWN * 0.55)

        curve = ax.plot(lambda x: 1 / (1 + math.exp(-x)),
                        color=ACCENT, stroke_width=4)
        curve.set_color_by_gradient(ACCENT3, ACCENT, WARN)

        threshold = DashedLine(ax.c2p(0, 0), ax.c2p(0, 1),
                               color=GOLD, stroke_width=2.5, dash_length=0.15)
        thresh_lbl = Text("p = 0.5", font_size=17, color=GOLD)
        thresh_lbl.next_to(threshold, RIGHT, buff=0.12).shift(DOWN * 0.2)

        # Zone labels
        low  = Text("Low Risk  ←", font_size=20, color=ACCENT3)
        high = Text("→  High Risk", font_size=20, color=WARN)
        low.next_to(ax, LEFT, buff=0.4)
        high.next_to(ax, RIGHT, buff=0.4)

        # Shaded zones
        zone_lo = ax.get_area(curve, x_range=[-6, 0], color=ACCENT3, opacity=0.10)
        zone_hi = ax.get_area(curve, x_range=[0, 6],  color=WARN,    opacity=0.10)

        self.play(FadeIn(formula, shift=DOWN * 0.2), run_time=0.65)
        self.play(Create(ax), run_time=0.8)
        self.play(Create(curve), run_time=1.1)
        self.play(FadeIn(zone_lo), FadeIn(zone_hi), run_time=0.5)
        self.play(Create(threshold), FadeIn(thresh_lbl),
                  FadeIn(low), FadeIn(high), run_time=0.7)

        # Animated dot sliding along curve
        t_val = ValueTracker(-5.5)
        dot = always_redraw(
            lambda: Dot(ax.c2p(t_val.get_value(),
                               1 / (1 + math.exp(-t_val.get_value()))),
                        radius=0.12, color=GOLD))
        self.play(FadeIn(dot))
        self.play(t_val.animate.set_value(5.5), run_time=2.2,
                  rate_func=smooth)
        self.play(FadeOut(dot), run_time=0.25)

        self.wait(0.7)
        self.play(FadeOut(VGroup(hg, formula, ax, curve, threshold, thresh_lbl,
                                 zone_lo, zone_hi, low, high)), run_time=0.7)

    # ════════════════════════════════════════════════════════════════════════
    def _training_scene(self):
        hg = self._heading("Step 5 — Training via Backpropagation", ACCENT2)
        self.play(FadeIn(hg, shift=DOWN * 0.15), run_time=0.55)

        steps = [
            ("Forward Pass",      ACCENT,  [-3.2,  1.3, 0]),
            ("Compute Loss",      WARN,    [ 3.2,  1.3, 0]),
            ("Backpropagate",     ACCENT2, [ 3.2, -1.1, 0]),
            ("Update Weights",    ACCENT3, [-3.2, -1.1, 0]),
        ]

        boxes = []
        for name, col, pos in steps:
            c = glass_card(3.0, 0.88, col, 0.9)
            c.move_to(pos)
            t = Text(name, font_size=22, color=WHITE).move_to(c)
            num = Circle(radius=0.22, fill_color=col, fill_opacity=0.85,
                         stroke_width=0)
            idx_t = Text(str(len(boxes) + 1), font_size=16, color=WHITE,
                         weight=BOLD).move_to(num)
            num.move_to(c.get_corner(UL) + RIGHT * 0.28 + DOWN * 0.22)
            idx_t.move_to(num)
            boxes.append(VGroup(c, t, num, idx_t))

        arrows = VGroup(
            Arrow(boxes[0].get_right(),  boxes[1].get_left(),  buff=0.22, color=ACCENT,  stroke_width=3),
            Arrow(boxes[1].get_bottom(), boxes[2].get_top(),   buff=0.22, color=WARN,    stroke_width=3),
            Arrow(boxes[2].get_left(),   boxes[3].get_right(), buff=0.22, color=ACCENT2, stroke_width=3),
            Arrow(boxes[3].get_top(),    boxes[0].get_bottom(),buff=0.22, color=ACCENT3, stroke_width=3),
        )

        loss_c = glass_card(7.8, 0.62, GOLD, 0.9)
        loss_t = Text("Binary Cross-Entropy Loss  =  −[y·log(ŷ) + (1−y)·log(1−ŷ)]",
                      font_size=19, color=WHITE).move_to(loss_c)
        loss_card = VGroup(loss_c, loss_t).to_edge(DOWN).shift(UP * 0.28)

        self.play(
            LaggedStart(*[FadeIn(b, scale=0.84) for b in boxes], lag_ratio=0.14),
            run_time=1.2
        )
        self.play(
            LaggedStart(*[GrowArrow(a) for a in arrows], lag_ratio=0.12),
            run_time=0.9
        )
        self.play(FadeIn(loss_card, shift=UP * 0.12), run_time=0.6)

        # Pulse the loop twice
        for _ in range(2):
            for b in boxes:
                self.play(b.animate.scale(1.06), run_time=0.13)
                self.play(b.animate.scale(1 / 1.06), run_time=0.13)

        self.wait(0.8)
        self.play(FadeOut(VGroup(*boxes, arrows, loss_card, hg)), run_time=0.65)

    # ════════════════════════════════════════════════════════════════════════
    def _prediction_scene(self):
        hg = self._heading("Final Prediction — Patient Risk Assessment", WARN)
        self.play(FadeIn(hg, shift=DOWN * 0.15), run_time=0.55)

        # Patient card
        pc = glass_card(4.8, 3.6, ACCENT, 0.92)
        pc.shift(LEFT * 3.0)
        pt = Text("Patient Input", font_size=24, color=ACCENT)
        vals = VGroup(
            Text("Age               52 yrs",     font_size=18, color=WHITE),
            Text("Blood Pressure    125 mmHg",   font_size=18, color=WHITE),
            Text("Cholesterol       212 mg/dL",  font_size=18, color=WHITE),
            Text("Max Heart Rate    168 bpm",    font_size=18, color=WHITE),
            Text("Chest Pain Type   0",          font_size=18, color=WHITE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        patient_grp = VGroup(pt, vals).arrange(DOWN, buff=0.3).move_to(pc)

        # Arrow
        arr = Arrow(pc.get_right(), [0.5, pc.get_center()[1], 0],
                    buff=0.22, color=ACCENT2, stroke_width=4,
                    max_tip_length_to_length_ratio=0.18)

        # Result card
        rc = glass_card(4.2, 2.8, WARN, 0.92)
        rc.shift(RIGHT * 3.1)
        r_lbl = Text("Risk Probability", font_size=22, color=SOFT)
        r_val  = Text("73.4 %", font_size=52, color=WARN)
        r_val.set_color_by_gradient(GOLD, WARN)
        r_tag  = pill("HIGH RISK", WARN, 22)
        result_grp = VGroup(r_lbl, r_val, r_tag).arrange(DOWN, buff=0.28).move_to(rc)

        note = Text("⚠  Educational model only — not a clinical diagnosis.",
                    font_size=18, color=SOFT)
        note.to_edge(DOWN).shift(UP * 0.25)

        self.play(FadeIn(pc), FadeIn(patient_grp), run_time=0.8)
        self.play(GrowArrow(arr), run_time=0.55)
        self.play(FadeIn(rc), FadeIn(result_grp, scale=0.82), run_time=0.8)
        self.play(FadeIn(note), run_time=0.5)

        # Pulse risk badge
        for _ in range(2):
            self.play(r_val.animate.scale(1.08), run_time=0.2)
            self.play(r_val.animate.scale(1 / 1.08), run_time=0.2)

        self.wait(1.6)
        self.play(FadeOut(VGroup(hg, pc, patient_grp, arr, rc, result_grp, note)),
                  run_time=0.7)

    # ════════════════════════════════════════════════════════════════════════
    def _outro_scene(self):
        ring = Circle(radius=2.6, stroke_color=ACCENT2,
                      stroke_width=1, stroke_opacity=0.2, fill_opacity=0)

        title = Text("Heart Disease ANN", font_size=50, color=WHITE)
        title.set_color_by_gradient(ACCENT, ACCENT2, WARN)

        tags = VGroup(
            pill("13 Features",       ACCENT,  20),
            pill("2 Hidden Layers",   ACCENT2, 20),
            pill("ReLU + Sigmoid",    ACCENT3, 20),
            pill("Raw Python",        GOLD,    20),
        ).arrange(RIGHT, buff=0.35)
        tags.next_to(title, DOWN, buff=0.55)

        self.play(GrowFromCenter(ring), run_time=0.6)
        self.play(Write(title, run_time=1.1))
        self.play(
            LaggedStart(*[FadeIn(t, scale=0.85) for t in tags], lag_ratio=0.12),
            run_time=0.9
        )
        self.wait(2.0)
        self.play(FadeOut(VGroup(ring, title, tags)), run_time=0.8)
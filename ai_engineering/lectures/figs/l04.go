package main

import (
	"fmt"
	"math"

	"algorithms_and_data_structures/ai_engineering/autograd"
	"algorithms_and_data_structures/ai_engineering/tensor"
)

// Extra colors for L04: five activations need five lines.
const (
	green  = "#059669"
	purple = "#7c3aed"
)

// activation is one curve of the L04 figures: the autograd op and how it is drawn.
type activation struct {
	name  string
	op    func(*autograd.Var) *autograd.Var
	color string
	dash  bool
}

var l04Activations = []activation{
	{"ReLU", autograd.ReLU, ink, false},
	{"tanh", autograd.Tanh, blue, false},
	{"sigmoid σ", autograd.Sigmoid, orange, true},
	{"GELU", autograd.GELU, red, false},
	{"SiLU", autograd.SiLU, green, true},
}

// activationCurve evaluates op and its derivative at every z by one forward and one backward:
// the loss is Σ φ(zᵢ), so ∂loss/∂zᵢ = φ′(zᵢ).
func activationCurve(op func(*autograd.Var) *autograd.Var, zs []float64) (ys, ds []float64) {
	in := make([]float32, len(zs))
	for i, z := range zs {
		in[i] = float32(z)
	}
	z := autograd.Param(tensor.FromSlice(in, len(in)))
	y := op(z)
	autograd.Sum(y).Backward()
	return floats(y.Data.Data()), floats(z.Grad.Data())
}

// l04Activations draws the five activations of section 3 (left) and their derivatives (right),
// both computed by autograd, with the three effects the section discusses marked on the right.
func l04ActivationsFig() *canvas {
	const (
		top, pw, ph = 56.0, 300.0, 260.0
		zlo, zhi    = -3.0, 3.0
		n           = 600
	)
	zs := make([]float64, n+1)
	for k := range zs {
		zs[k] = zlo + (zhi-zlo)*float64(k)/n
	}
	c := newCanvas(760, 440)

	type frame struct {
		left     float64
		flo, fhi float64
	}
	px := func(fr frame, z float64) float64 { return fr.left + (z-zlo)/(zhi-zlo)*pw }
	py := func(fr frame, f float64) float64 { return top + (fr.fhi-f)/(fr.fhi-fr.flo)*ph }
	axes := func(left, flo, fhi, fstep float64, title, ylabel string) frame {
		fr := frame{left, flo, fhi}
		for v := zlo; v <= zhi+1e-9; v++ {
			c.line(px(fr, v), top, px(fr, v), top+ph, pen{color: "#f3f4f6", width: 1})
			c.text(px(fr, v), top+ph+16, minus("%g", v), font{anchor: "middle", size: 11, color: muted})
		}
		for k := math.Ceil(flo / fstep); k*fstep <= fhi+1e-9; k++ {
			v := round2(k * fstep)
			c.line(left, py(fr, v), left+pw, py(fr, v), pen{color: "#f3f4f6", width: 1})
			c.text(left-6, py(fr, v)+4, minus("%g", v), font{anchor: "end", size: 11, color: muted})
		}
		c.line(left, py(fr, 0), left+pw, py(fr, 0), pen{color: cellLine, width: 1})
		c.line(px(fr, 0), top, px(fr, 0), top+ph, pen{color: cellLine, width: 1})
		c.rect(left, top, pw, ph, pen{color: cellLine, width: 1})
		c.text(left, top-24, title, font{size: 13, bold: true})
		c.text(left+pw/2, top+ph+34, "z", font{anchor: "middle", size: 14, bold: true})
		c.textRotated(left-34, top+ph/2, -90, ylabel, font{anchor: "middle", size: 13, bold: true})
		return fr
	}
	plot := func(fr frame, ys []float64, p pen) {
		var seg [][2]float64
		flush := func() {
			if len(seg) > 1 {
				c.polyline(seg, p)
			}
			seg = nil
		}
		for k, z := range zs {
			if ys[k] < fr.flo || ys[k] > fr.fhi {
				flush()
				continue
			}
			seg = append(seg, [2]float64{px(fr, z), py(fr, ys[k])})
		}
		flush()
	}

	left := axes(60, -1.5, 3, 0.5, "Функции φ(z)", "φ(z)")
	right := axes(440, -0.25, 1.25, 0.25, "Производные φ′(z): множитель градиента", "φ′(z)")

	// Saturation bands |z| ≥ 2 on the derivative panel, drawn under the curves.
	for _, band := range [][2]float64{{zlo, -2}, {2, zhi}} {
		c.rect(px(right, band[0]), top, px(right, band[1])-px(right, band[0]), ph, pen{color: "none", width: 0, fill: "#f3f4f6"})
	}
	c.text(px(right, 2.45), top+ph-22, "насыщение", font{anchor: "middle", size: 11, color: muted})
	c.text(px(right, 2.45), top+ph-8, "tanh, σ", font{anchor: "middle", size: 11, color: muted})
	c.rect(60, top, pw, ph, pen{color: cellLine, width: 1})
	c.rect(440, top, pw, ph, pen{color: cellLine, width: 1})

	curves := make(map[string][2][]float64)
	for _, a := range l04Activations {
		ys, ds := activationCurve(a.op, zs)
		curves[a.name] = [2][]float64{ys, ds}
		p := pen{color: a.color, width: 2.2, dash: a.dash}
		plot(left, ys, p)
		plot(right, ds, p)
	}
	at := func(name string, z float64, deriv bool) float64 {
		k := int(math.Round((z - zlo) / (zhi - zlo) * n))
		if deriv {
			return curves[name][1][k]
		}
		return curves[name][0][k]
	}

	// tanh′(2): the number the text quotes for saturation.
	t2 := at("tanh", 2, true)
	c.dot(px(right, 2), py(right, t2), 4.5, blue)
	c.text(px(right, 2)-6, py(right, t2)-10, fmt.Sprintf("tanh′(2) = %.3f", t2), font{anchor: "end", size: 11, color: blue, bold: true})

	// ReLU: derivative exactly 0 for z < 0.
	c.text(px(right, -2.9), py(right, 1.1), "ReLU′ = 0 при z < 0:", font{size: 11, color: ink, bold: true})
	c.text(px(right, -2.9), py(right, 1.1)+15, "градиент не проходит", font{size: 11, color: ink, bold: true})
	c.arrow(px(right, -1.9), py(right, 0.95), px(right, -0.5), py(right, 0.02), pen{color: ink, width: 1.2})

	// GELU′ and SiLU′ dip below zero: a little gradient for z < 0.
	gmin, zmin := 1.0, 0.0
	for k, z := range zs {
		if d := curves["GELU"][1][k]; d < gmin {
			gmin, zmin = d, z
		}
	}
	c.dot(px(right, zmin), py(right, gmin), 4, red)
	c.text(px(right, zmin)-4, py(right, gmin)+18, minus("min GELU′ = %.2f", gmin), font{anchor: "middle", size: 11, color: red, bold: true})

	// Left panel: values at z = 1 from the table of section 3.
	for _, name := range []string{"ReLU", "GELU", "tanh"} {
		c.dot(px(left, 1), py(left, at(name, 1, false)), 3.5, colorOf(name))
	}
	c.text(px(left, 0.15), py(left, -0.9), "точки в z = 1 (таблица ниже):", font{size: 11, color: muted})
	c.text(px(left, 0.15), py(left, -0.9)+15, fmt.Sprintf("ReLU %.0f, GELU %.3f, tanh %.3f",
		at("ReLU", 1, false), at("GELU", 1, false), at("tanh", 1, false)), font{size: 11, color: muted})

	// Legend: one colored span per activation.
	parts := []span{}
	for i, a := range l04Activations {
		if i > 0 {
			parts = append(parts, span{"   ", ""})
		}
		style := "—"
		if a.dash {
			style = "- -"
		}
		parts = append(parts, span{style + " " + a.name, a.color})
	}
	c.spans(60, top+ph+62, font{size: 13, bold: true}, parts...)
	c.text(60, top+ph+82, "Все кривые посчитаны autograd: φ′(z) — градиент Σφ(zᵢ) по zᵢ. Серые полосы — |z| ≥ 2.", font{size: 12, color: muted})
	return c
}

func colorOf(name string) string {
	for _, a := range l04Activations {
		if a.name == name {
			return a.color
		}
	}
	return ink
}

// circle draws a node of a network diagram: a stroked circle with a label in the middle.
func (c *canvas) circle(x, y, r float64, p pen, label string, f font) {
	c.emit(`<circle cx="%.1f" cy="%.1f" r="%.1f" %s/>`, x, y, r, p.attrs())
	if f.anchor == "" {
		f.anchor = "middle"
	}
	c.text(x, y+5, label, f)
}

// l04SectionTwoNumbers runs the example of section 2 through autograd: x = [1, 2],
// W = [[0.5, 1], [−0.3, 1]] (column j = weights of neuron j), b = [0.2, 0], φ = ReLU.
func l04SectionTwoNumbers() (x []float64, w [][]float64, b, z, y []float64) {
	xv := autograd.NewVar(tensor.FromSlice([]float32{1, 2}, 1, 2))
	wv := autograd.NewVar(tensor.FromSlice([]float32{0.5, 1, -0.3, 1}, 2, 2))
	bv := autograd.NewVar(tensor.FromSlice([]float32{0.2, 0}, 2))
	zv := autograd.Add(autograd.MatMul(xv, wv), bv)
	yv := autograd.ReLU(zv)
	return floats(xv.Data.Data()), rows(wv.Data), floats(bv.Data.Data()), floats(zv.Data.Data()), floats(yv.Data.Data())
}

// num formats a figure value with a typographic minus and no float32 noise: 0.1, −0.3.
func num(v float64) string { return minus("%g", math.Round(v*1000)/1000) }

// l04Neuron draws the first neuron of section 2 with every part labeled: input x, weights w,
// bias b, pre-activation z, activation φ, output y.
func l04Neuron() *canvas {
	x, w, b, z, y := l04SectionTwoNumbers()
	c := newCanvas(760, 330)
	node := pen{color: muted, width: 1.4, fill: "white"}
	const sx, sy, sr = 330.0, 160.0, 32.0

	// Inputs and weighted edges into the sum node.
	ins := []float64{100, 220}
	for i, iy := range ins {
		c.circle(80, iy, 26, pen{color: blue, width: 1.6, fill: "#eff6ff"}, fmt.Sprintf("x%s = %s", sub(i+1), num(x[i])), font{size: 12, bold: true, color: blue})
		x2, y2 := sx-sr-2, sy+(iy-sy)*0.25
		c.arrow(106, iy, x2, y2, pen{color: orange, width: 1.8})
		// The label sits above the upper edge and below the lower one, at x = 200.
		ly, dy := iy+(y2-iy)*(200-106)/(x2-106), -12.0
		if i == 1 {
			dy = 24
		}
		c.text(200, ly+dy, fmt.Sprintf("w%s = %s", sub(i+1), num(w[i][0])), font{size: 12, bold: true, color: orange, anchor: "middle"})
	}
	c.text(80, 50, "вход x", font{anchor: "middle", bold: true, color: blue})
	c.text(80, 66, "n чисел", font{anchor: "middle", size: 11, color: muted})
	c.text(200, 50, "веса w", font{anchor: "middle", bold: true, color: orange})
	c.text(200, 66, "по одному на вход", font{anchor: "middle", size: 11, color: muted})

	// Bias from above, the sum node.
	c.rect(sx-42, 40, 84, 30, pen{color: green, width: 1.4, fill: "#ecfdf5", rx: 6})
	c.text(sx, 60, "b = "+num(b[0]), font{anchor: "middle", bold: true, color: green})
	c.text(sx+50, 60, "смещение b", font{size: 11, color: green})
	c.arrow(sx, 70, sx, sy-sr-2, pen{color: green, width: 1.8})
	c.circle(sx, sy, sr, node, "Σ", font{size: 20, bold: true})
	c.text(sx, sy+sr+18, "сумма", font{anchor: "middle", size: 11, color: muted})

	// z, activation, output.
	c.arrow(sx+sr, sy, 470, sy, pen{color: ink, width: 1.8})
	c.text((sx+sr+470)/2, sy-10, "z = "+num(z[0]), font{anchor: "middle", bold: true})
	c.text((sx+sr+470)/2, sy+20, "предактивация", font{anchor: "middle", size: 11, color: muted})
	c.rect(470, sy-24, 100, 48, pen{color: purple, width: 1.4, fill: "#f5f3ff", rx: 8})
	c.text(520, sy-2, "φ(z)", font{anchor: "middle", bold: true, size: 15, color: purple})
	c.text(520, sy+15, "здесь ReLU", font{anchor: "middle", size: 11, color: purple})
	c.text(520, sy-34, "активация φ", font{anchor: "middle", size: 11, color: purple})
	c.arrow(570, sy, 640, sy, pen{color: ink, width: 1.8})
	c.circle(680, sy, 30, pen{color: red, width: 1.6, fill: "#fef2f2"}, "y = "+num(y[0]), font{size: 12, bold: true, color: red})
	c.text(680, sy+48, "выход y", font{anchor: "middle", bold: true, color: red})
	c.text(680, sy+64, "одно число", font{anchor: "middle", size: 11, color: muted})

	c.spans(40, 282, font{size: 13},
		span{"z = ", ""}, span{"x₁", blue}, span{"·", ""}, span{"w₁", orange}, span{" + ", ""}, span{"x₂", blue}, span{"·", ""}, span{"w₂", orange},
		span{" + ", ""}, span{"b", green}, span{fmt.Sprintf(" = %s·%s + %s·(%s) + %s = %s,   y = ReLU(%s) = %s",
			num(x[0]), num(w[0][0]), num(x[1]), num(w[1][0]), num(b[0]), num(z[0]), num(z[0]), num(y[0])), ""})
	c.text(40, 306, "Все числа посчитаны autograd. Выход y идёт на вход нейронов следующего слоя.", font{size: 12, color: muted})
	return c
}

// l04Layer draws the two neurons of section 2 as one layer: column j of W holds the weights of
// neuron j, and the outputs y of this layer are the inputs x of the next one.
func l04Layer() *canvas {
	x, w, b, z, y := l04SectionTwoNumbers()
	c := newCanvas(760, 360)
	colors := []string{orange, green}
	const ix, nx, ox = 80.0, 320.0, 480.0
	ys := []float64{110, 240}

	for i, iy := range ys {
		c.circle(ix, iy, 26, pen{color: blue, width: 1.6, fill: "#eff6ff"}, fmt.Sprintf("x%s = %s", sub(i+1), num(x[i])), font{size: 12, bold: true, color: blue})
	}
	// Edge from input i to neuron j carries W[i][j]; labels sit a quarter of the way along.
	for j, jy := range ys {
		for i, iy := range ys {
			x1, y1, x2, y2 := ix+26, iy, nx-30, jy
			c.arrow(x1, y1, x2, y2, pen{color: colors[j], width: 1.6})
			t := 0.3
			if i == j {
				t = 0.5
			}
			lx, ly := x1+(x2-x1)*t, y1+(y2-y1)*t
			dy := -8.0
			if i == j && i == 1 {
				dy = 18
			}
			if i != j {
				dy = 4
				lx += 22
			}
			c.text(lx, ly+dy, num(w[i][j]), font{size: 12, bold: true, color: colors[j], anchor: "middle"})
		}
		c.circle(nx, jy, 30, pen{color: colors[j], width: 1.6, fill: "white"}, "Σ, φ", font{size: 13, bold: true})
		c.text(nx, jy-40, fmt.Sprintf("нейрон %d, b = %s", j+1, num(b[j])), font{size: 12, color: colors[j], anchor: "middle", bold: true})
		c.arrow(nx+30, jy, ox-28, jy, pen{color: ink, width: 1.6})
		c.text((nx+30+ox-28)/2, jy-8, "z = "+num(z[j]), font{size: 11, anchor: "middle", color: muted})
		c.circle(ox, jy, 26, pen{color: red, width: 1.6, fill: "#fef2f2"}, fmt.Sprintf("y%s = %s", sub(j+1), num(y[j])), font{size: 12, bold: true, color: red})
	}
	c.text(ix, 50, "вход x", font{anchor: "middle", bold: true, color: blue})
	c.text(ox, 50, "выход y", font{anchor: "middle", bold: true, color: red})

	// The next layer takes y as its x.
	c.rect(600, 70, 130, 210, pen{color: cellLine, width: 1.4, rx: 8, dash: true})
	c.text(665, 160, "следующий", font{anchor: "middle", bold: true})
	c.text(665, 177, "слой", font{anchor: "middle", bold: true})
	c.text(665, 200, "его вход x =", font{anchor: "middle", size: 11, color: muted})
	c.text(665, 215, "выход y этого", font{anchor: "middle", size: 11, color: muted})
	for _, jy := range ys {
		c.arrow(ox+26, jy, 600, jy, pen{color: red, width: 1.6, dash: true})
	}

	c.spans(40, 312, font{size: 13},
		span{"[x₁, x₂]", blue}, span{"·W + b = [1, 2]·[[", ""},
		span{num(w[0][0]), orange}, span{", ", ""}, span{num(w[0][1]), green}, span{"], [", ""},
		span{num(w[1][0]), orange}, span{", ", ""}, span{num(w[1][1]), green}, span{"]] + [", ""},
		span{num(b[0]), orange}, span{", ", ""}, span{num(b[1]), green}, span{"] = [" + num(z[0]) + ", " + num(z[1]) + "]", ""})
	c.text(40, 336, "Столбец W того же цвета — веса одного нейрона. Все числа посчитаны autograd, φ = ReLU.", font{size: 12, color: muted})
	return c
}

// sub renders a small positive integer as a subscript: 1 → "₁".
func sub(k int) string { return string(rune('₀' + k)) }

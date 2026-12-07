package main

import (
	"fmt"
	"math"

	"algorithms_and_data_structures/ai_engineering/autograd"
	"algorithms_and_data_structures/ai_engineering/tensor"
)

// l03LMHeadGraph: the last layer of a language model as a graph — forward values left to right,
// gradients right to left, labelled with the formulas of section 5.
func l03LMHeadGraph() *canvas {
	c := newCanvas(680, 330)
	c.arrow(20, 22, 52, 22, pen{color: blue, width: 2})
	c.text(60, 26, "forward: значения", font{color: blue})
	c.arrow(220, 22, 252, 22, pen{color: red, width: 2})
	c.text(260, 26, "backward: градиенты", font{color: red})

	const top, h = 130.0, 54.0
	mid := top + h/2
	node := func(x, w float64, title, sub, fill string) {
		c.rect(x, top, w, h, pen{color: muted, width: 1.2, fill: fill, rx: 6})
		if sub == "" {
			c.text(x+w/2, mid+5, title, font{anchor: "middle", bold: true, size: 15})
			return
		}
		c.text(x+w/2, mid-3, title, font{anchor: "middle", bold: true, size: 15})
		c.text(x+w/2, mid+15, sub, font{anchor: "middle", size: 11, color: muted})
	}
	node(20, 110, "X", "активации n×C", "white")
	node(175, 90, "MatMul", "", "#f3f4f6")
	node(310, 110, "Z", "логиты n×V", "white")
	node(465, 120, "softmax → P", "+ CE, среднее по n", "#f3f4f6")
	node(615, 40, "L", "", "white")

	// W enters MatMul from above.
	c.rect(175, 55, 90, 40, pen{color: muted, width: 1.2, fill: "white", rx: 6})
	c.text(220, 73, "W", font{anchor: "middle", bold: true, size: 15})
	c.text(220, 88, "веса C×V", font{anchor: "middle", size: 11, color: muted})

	fwd := pen{color: blue, width: 2}
	c.arrow(130, mid, 175, mid, fwd)
	c.arrow(265, mid, 310, mid, fwd)
	c.arrow(420, mid, 465, mid, fwd)
	c.arrow(585, mid, 615, mid, fwd)
	c.arrow(205, 95, 205, top, fwd)

	bwd := pen{color: red, width: 2}
	c.arrow(235, top, 235, 95, bwd)
	c.text(245, 116, "∂L/∂W = Xᵀ·G   (C×V)", font{color: red})

	bottom := top + h
	c.text(670, 206, "∂L/∂L = 1", font{color: red, size: 11, anchor: "end"})
	c.curveArrow(635, bottom, 495, 262, 365, bottom, bwd)
	c.text(495, 243, "∂L/∂Z = G = (P − Y)/n", font{color: red, anchor: "middle"})
	c.text(495, 260, "форма n×V, как у Z", font{color: muted, anchor: "middle", size: 11})
	c.curveArrow(365, bottom, 220, 262, 75, bottom, bwd)
	c.text(220, 243, "∂L/∂X = G·Wᵀ", font{color: red, anchor: "middle"})
	c.text(220, 260, "n×C → в предыдущий слой", font{color: muted, anchor: "middle", size: 11})

	c.text(20, 298, "Backward начинается с ∂L/∂L = 1 и идёт справа налево: формулы раздела 5 по очереди.", font{size: 12, color: muted})
	c.text(20, 316, "Y — one-hot правильных токенов, n = батч·позиции.", font{size: 12, color: muted})
	return c
}

// l03MatMulGrad: the 2×2 example of section 5 — where the 11 in ∂L/∂X comes from and how
// the formula G·Wᵀ is recovered from shapes. All numbers come from autograd.MatMul.
func l03MatMulGrad() *canvas {
	a := autograd.Param(tensor.FromSlice([]float32{1, 2, 3, 4}, 2, 2))
	b := autograd.Param(tensor.FromSlice([]float32{5, 6, 7, 8}, 2, 2))
	prod := autograd.MatMul(a, b)
	autograd.Sum(prod).Backward()
	A, B, C, dA := rows(a.Data), rows(b.Data), rows(prod.Data), rows(a.Grad)
	G := [][]float64{{1, 1}, {1, 1}}
	Bt := [][]float64{{B[0][0], B[1][0]}, {B[0][1], B[1][1]}}

	const (
		s                   = 40.0
		xA, xB, xC          = 40.0, 170.0, 300.0
		y1, y2              = 90.0, 230.0
		strong, light       = "#fde68a", "#fef3c7"
		strongRed, lightRed = "#fecaca", "#fee2e2"
	)
	c := newCanvas(680, 430)

	// Forward row: x₁₁ feeds z₁₁ (times w₁₁) and z₁₂ (times w₁₂).
	c.matrix(xA, y1, s, A, func(i, j int) string { return pick(i == 0 && j == 0, strong) })
	c.matrix(xB, y1, s, B, func(i, j int) string { return pick(i == 0, light) })
	c.matrix(xC, y1, s, C, func(i, j int) string { return pick(i == 0, light) })
	c.text(150, y1+s+5, "·", font{anchor: "middle", size: 20})
	c.text(282, y1+s+6, "=", font{anchor: "middle", size: 18})
	c.text(xA+s, y1+2*s+22, "X", font{anchor: "middle", bold: true})
	c.text(xB+s, y1+2*s+22, "W", font{anchor: "middle", bold: true})
	c.text(xC+s, y1+2*s+22, "Z = X·W", font{anchor: "middle", bold: true})
	arc := pen{color: orange, width: 1.8}
	c.curveArrow(xA+s/2, y1, 190, 20, xC+s/2, y1, arc)
	c.curveArrow(xA+s/2, y1, 210, -6, xC+1.5*s, y1, arc)
	c.text(190, 76, fmt.Sprintf("×w₁₁ = %g", B[0][0]), font{anchor: "middle", color: orange})
	c.text(210, 34, fmt.Sprintf("×w₁₂ = %g", B[0][1]), font{anchor: "middle", color: orange})

	tx := 420.0
	c.text(tx, 100, "Forward", font{bold: true})
	c.text(tx, 122, fmt.Sprintf("x₁₁ входит в z₁₁ (×%g) и в z₁₂ (×%g).", B[0][0], B[0][1]), font{size: 12})
	c.text(tx, 142, "L = сумма Z ⇒ G = ∂L/∂Z — все единицы.", font{size: 12})
	c.text(tx, 164, fmt.Sprintf("∂L/∂x₁₁ = 1·%g + 1·%g = %g", B[0][0], B[0][1], dA[0][0]), font{bold: true, color: orange})

	// Backward row: the same 11 as (row 1 of G) · (column 1 of Wᵀ).
	c.matrix(xA, y2, s, G, func(i, j int) string { return pick(i == 0, lightRed) })
	c.matrix(xB, y2, s, Bt, func(i, j int) string { return pick(j == 0, lightRed) })
	c.matrix(xC, y2, s, dA, func(i, j int) string { return pick(i == 0 && j == 0, strongRed) })
	c.text(150, y2+s+5, "·", font{anchor: "middle", size: 20})
	c.text(282, y2+s+6, "=", font{anchor: "middle", size: 18})
	c.text(xA+s, y2+2*s+22, "G = ∂L/∂Z", font{anchor: "middle", bold: true})
	c.text(xB+s, y2+2*s+22, "Wᵀ", font{anchor: "middle", bold: true})
	c.text(xC+s, y2+2*s+22, "∂L/∂X = G·Wᵀ", font{anchor: "middle", bold: true})

	c.text(tx, 240, "Backward", font{bold: true})
	c.text(tx, 262, "(G·Wᵀ)₁₁ = строка 1 из G", font{size: 12})
	c.text(tx, 280, fmt.Sprintf("· столбец 1 из Wᵀ = 1·%g + 1·%g = %g ✓", Bt[0][0], Bt[1][0], dA[0][0]), font{size: 12, color: red})
	c.text(tx, 302, "Столбец 1 из Wᵀ — это строка 1 из W:", font{size: 12, color: muted})
	c.text(tx, 320, "те же множители, что на стрелках сверху.", font{size: 12, color: muted})

	// Shapes: the inner dimensions (orange) must match and cancel.
	f := font{size: 14}
	c.text(40, 376, "Формы:", f)
	c.spans(100, 376, f, span{"∂L/∂X = G·Wᵀ = (n×", ""}, span{"p", orange}, span{")·(", ""}, span{"p", orange}, span{"×k) = n×k — как у X ✓", ""})
	c.spans(100, 398, f, span{"∂L/∂W = Xᵀ·G = (k×", ""}, span{"n", orange}, span{")·(", ""}, span{"n", orange}, span{"×p) = k×p — как у W ✓", ""})
	c.text(40, 420, "Внутренние размеры (оранжевые) обязаны совпасть — так формулу восстанавливают по формам.", font{size: 12, color: muted})
	return c
}

// l03SoftmaxCEStep: what the gradient p − y does — probabilities before and after one step
// z ← z − (p − y) on the example z = [2, 1, 0.1], correct token 0.
func l03SoftmaxCEStep() *canvas {
	z := []float32{2, 1, 0.1}
	p, g, loss := ceStep(z)
	z2 := make([]float32, len(z))
	for i := range z {
		z2[i] = z[i] - float32(g[i])
	}
	p2, _, loss2 := ceStep(z2)
	y := []float64{1, 0, 0}

	c := newCanvas(680, 380)
	const (
		zero, scale = 270.0, 170.0
		panelW      = 280.0
		barW        = 44.0
	)
	yOf := func(v float64) float64 { return zero - v*scale }
	panel := func(x0 float64, title, sub string, probs, ghost []float64, arrows bool, third func(i int) (string, string)) {
		c.text(x0+panelW/2, 30, title, font{anchor: "middle", bold: true, size: 14})
		c.text(x0+panelW/2, 52, sub, font{anchor: "middle", color: muted, size: 12})
		for _, v := range []float64{0, 0.5, 1} {
			c.line(x0, yOf(v), x0+panelW, yOf(v), pen{color: gridLine, width: 1})
			c.text(x0-6, yOf(v)+4, fmt.Sprintf("%g", v), font{anchor: "end", size: 11, color: muted})
		}
		for i, pv := range probs {
			cx := x0 + panelW*(float64(i)+0.5)/3
			if y[i] > 0 {
				c.rect(cx-barW/2, yOf(y[i]), barW, y[i]*scale, pen{color: muted, width: 1.2, dash: true})
			}
			c.rect(cx-barW/2, yOf(pv), barW, pv*scale, pen{color: blue, width: 1.2, fill: "#bfdbfe"})
			if ghost != nil {
				c.rect(cx-barW/2, yOf(ghost[i]), barW, ghost[i]*scale, pen{color: blue, width: 1.2, dash: true})
			}
			if arrows {
				c.arrow(cx, yOf(pv), cx, yOf(y[i])+2*sign(y[i]-pv), pen{color: red, width: 2})
			}
			name := fmt.Sprintf("токен %d", i)
			if i == 0 {
				name += " · верный"
			}
			c.text(cx, 292, name, font{anchor: "middle", size: 12})
			c.text(cx, 310, fmt.Sprintf("p = %.3f", pv), font{anchor: "middle", size: 12, color: blue})
			text, color := third(i)
			c.text(cx, 328, text, font{anchor: "middle", size: 12, color: color})
		}
	}
	panel(50, "До шага",
		fmt.Sprintf("z = [%g, %g, %g],  L = %.3f", z[0], z[1], z[2], loss),
		p, nil, true,
		func(i int) (string, string) { return "p − y = " + minus("%+.3f", g[i]), red })
	panel(380, "После шага z ← z − (p − y)",
		fmt.Sprintf("z = [%.3f, %.3f, %.3f],  L = %.3f", z2[0], z2[1], z2[2], loss2),
		p2, p, false,
		func(i int) (string, string) { return fmt.Sprintf("было %.3f", p[i]), muted })

	c.rect(50, 350, 14, 14, pen{color: blue, width: 1.2, fill: "#bfdbfe"})
	c.text(70, 362, "p — вероятности модели", font{size: 12})
	c.rect(230, 350, 14, 14, pen{color: muted, width: 1.2, dash: true})
	c.text(250, 362, "y — правильный ответ", font{size: 12})
	c.arrow(410, 364, 410, 348, pen{color: red, width: 2})
	c.text(422, 362, "куда тянет шаг −(p − y)", font{size: 12})
	return c
}

// ceStep returns softmax(z), the gradient p − y of cross-entropy with target 0, and the loss.
func ceStep(z []float32) (p, g []float64, loss float64) {
	v := autograd.Param(tensor.FromSlice(append([]float32(nil), z...), 1, len(z)))
	l := autograd.CrossEntropy(v, []int{0})
	l.Backward()
	return floats(autograd.Softmax(v).Data.Data()), floats(v.Grad.Data()), float64(l.Item())
}

// l03GradCheckEps: relative error of the central difference against the analytic gradient as a
// function of ε, for the cross-entropy example — float32 (autograd.Var + GradCheck, as in the
// tests) and float64 (autograd.Scalar). Truncation error grows as ε², rounding error as 1/ε.
func l03GradCheckEps() *canvas {
	z32 := autograd.Param(tensor.FromSlice([]float32{2, 1, 0.1}, 1, 3))
	f32 := func() *autograd.Var { return autograd.CrossEntropy(z32, []int{0}) }

	type point struct{ eps, rel float64 }
	var c32, c64 []point
	for k := -64; k <= 0; k++ {
		eps := math.Pow(10, float64(k)/8)
		rel32, _ := autograd.GradCheck(f32, []*autograd.Var{z32}, eps)
		c32 = append(c32, point{eps, rel32})
		c64 = append(c64, point{eps, gradCheck64([3]float64{2, 1, 0.1}, eps)})
	}

	const (
		left, right = 80.0, 640.0
		top, bottom = 60.0, 340.0
		decX, decY  = 8.0, 12.0
	)
	xOf := func(eps float64) float64 { return left + (math.Log10(eps)+decX)/decX*(right-left) }
	yOf := func(rel float64) float64 {
		rel = min(max(rel, 1e-12), 1)
		return top - math.Log10(rel)/decY*(bottom-top)
	}

	c := newCanvas(680, 430)
	c.text(340, 24, "Gradient check: ошибка центральной разности в зависимости от ε", font{anchor: "middle", bold: true, size: 14})
	c.text(340, 44, "cross-entropy для z = [2, 1, 0.1]; максимум относительной ошибки по трём логитам", font{anchor: "middle", size: 12, color: muted})
	for k := -8; k <= 0; k++ {
		x := xOf(math.Pow(10, float64(k)))
		c.line(x, top, x, bottom, pen{color: gridLine, width: 1})
		c.text(x, bottom+18, pow10(k), font{anchor: "middle", size: 11, color: muted})
	}
	for k := -12; k <= 0; k += 2 {
		y := yOf(math.Pow(10, float64(k)))
		c.line(left, y, right, y, pen{color: gridLine, width: 1})
		c.text(left-6, y+4, pow10(k), font{anchor: "end", size: 11, color: muted})
	}
	c.rect(left, top, right-left, bottom-top, pen{color: cellLine, width: 1})
	c.text((left+right)/2, bottom+38, "ε — шаг конечной разности", font{anchor: "middle", size: 12})
	c.textRotated(24, (top+bottom)/2, -90, "относительная ошибка rel", font{anchor: "middle", size: 12})

	// Test settings: ε = 10⁻² and the failure threshold of TestGradCheckOps.
	c.line(xOf(1e-2), top, xOf(1e-2), bottom, pen{color: muted, width: 1.2, dash: true})
	c.text(xOf(1e-2)-4, bottom-8, "ε = 10⁻² в тестах", font{anchor: "end", size: 11, color: muted})
	c.line(left, yOf(5e-2), right, yOf(5e-2), pen{color: red, width: 1.2, dash: true})
	c.text(right-4, yOf(5e-2)-6, "порог TestGradCheckOps: 5·10⁻²", font{anchor: "end", size: 11, color: red})

	curve := func(pts []point, color string) point {
		xy := make([][2]float64, len(pts))
		best := pts[0]
		for i, p := range pts {
			xy[i] = [2]float64{xOf(p.eps), yOf(p.rel)}
			if p.rel < best.rel {
				best = p
			}
		}
		c.polyline(xy, pen{color: color, width: 2})
		c.dot(xOf(best.eps), yOf(best.rel), 4.5, color)
		return best
	}
	b32 := curve(c32, orange)
	b64 := curve(c64, blue)
	c.text(xOf(b32.eps)-8, yOf(b32.rel)+18, fmt.Sprintf("минимум: ε ≈ %s, rel ≈ %s", sci(b32.eps), sci(b32.rel)), font{size: 11, color: orange, anchor: "end"})
	c.text(xOf(b64.eps), yOf(b64.rel)+20, fmt.Sprintf("минимум: ε ≈ %s, rel ≈ %s", sci(b64.eps), sci(b64.rel)), font{size: 11, color: blue, anchor: "middle"})

	c.text(xOf(3e-8), yOf(gradCheck64([3]float64{2, 1, 0.1}, 3e-8))-12, "округление ∝ 1/ε", font{size: 12, color: blue})
	c.text(xOf(1.5e-2), yOf(2e-6), "усечение ∝ ε²", font{size: 12, color: blue})

	c.line(150, 410, 178, 410, pen{color: orange, width: 2})
	c.text(184, 414, "float32: autograd.Var + GradCheck (как в тестах)", font{size: 12})
	c.line(470, 410, 498, 410, pen{color: blue, width: 2})
	c.text(504, 414, "float64: autograd.Scalar", font{size: 12})
	return c
}

// gradCheck64 is GradCheck in float64 on Scalar nodes: L = ln Σ e^{zⱼ} − z₀.
func gradCheck64(z [3]float64, eps float64) float64 {
	ce := func(z [3]float64) (float64, [3]float64) {
		n := [3]*autograd.Scalar{autograd.S(z[0]), autograd.S(z[1]), autograd.S(z[2])}
		l := n[0].Exp().Add(n[1].Exp()).Add(n[2].Exp()).Log().Sub(n[0])
		l.Backward()
		return l.Data, [3]float64{n[0].Grad, n[1].Grad, n[2].Grad}
	}
	_, an := ce(z)
	var worst float64
	for i := range z {
		zp, zm := z, z
		zp[i] += eps
		zm[i] -= eps
		lp, _ := ce(zp)
		lm, _ := ce(zm)
		num := (lp - lm) / (2 * eps)
		worst = max(worst, math.Abs(an[i]-num)/math.Max(math.Abs(an[i])+math.Abs(num), 1e-3))
	}
	return worst
}

// l03GradDescentSteps: gradient descent on f = x² + 2y² from (1, 1) with η = 0.1 (section 3.3).
// At the start a fan of directions shows that ∇f gives the fastest growth; each step goes the other way.
func l03GradDescentSteps() *canvas {
	const eta = 0.1
	type point struct{ x, y, f, gx, gy float64 }
	var path []point
	x, y := 1.0, 1.0
	for range 25 {
		f, gx, gy := quadBowl(x, y)
		path = append(path, point{x, y, f, gx, gy})
		x, y = x-eta*gx, y-eta*gy
	}

	const (
		left, top, size = 60.0, 30.0, 340.0
		lo, hi          = -0.2, 1.5
	)
	px := func(x float64) float64 { return left + (x-lo)/(hi-lo)*size }
	py := func(y float64) float64 { return top + (hi-y)/(hi-lo)*size }
	inside := func(x, y float64) bool { return x >= lo && x <= hi && y >= lo && y <= hi }

	c := newCanvas(740, 430)
	for v := 0.0; v <= 1.41; v += 0.2 {
		c.line(px(v), top, px(v), top+size, pen{color: "#f3f4f6", width: 1})
		c.line(left, py(v), left+size, py(v), pen{color: "#f3f4f6", width: 1})
		c.text(px(v), top+size+16, fmt.Sprintf("%.1f", v), font{anchor: "middle", size: 11, color: muted})
		c.text(left-6, py(v)+4, fmt.Sprintf("%.1f", v), font{anchor: "end", size: 11, color: muted})
	}
	c.rect(left, top, size, size, pen{color: cellLine, width: 1})
	c.text(left+size/2, top+size+36, "x", font{anchor: "middle", size: 14, bold: true})
	c.text(22, top+size/2+4, "y", font{anchor: "middle", size: 14, bold: true})

	// Level lines x² + 2y² = f through the first four points, clipped to the plot.
	for _, p := range path[:4] {
		var seg [][2]float64
		flush := func() {
			if len(seg) > 1 {
				c.polyline(seg, pen{color: cellLine, width: 1, dash: true})
			}
			seg = nil
		}
		for k := 0; k <= 360; k++ {
			t := float64(k) * math.Pi / 180
			ex, ey := math.Sqrt(p.f)*math.Cos(t), math.Sqrt(p.f/2)*math.Sin(t)
			if !inside(ex, ey) {
				flush()
				continue
			}
			seg = append(seg, [2]float64{px(ex), py(ey)})
		}
		flush()
	}

	// Fan at the start: how much f grows after a 0.01 move along each unit direction.
	p0 := path[0]
	norm := math.Hypot(p0.gx, p0.gy)
	fan := []struct {
		ux, uy  float64
		dx, dy  float64 // label offset from the arrow tip, px
		anchor  string
		color   string
		gradDir bool
	}{
		{1, 0, 0, -7, "end", muted, false},
		{math.Sqrt2 / 2, math.Sqrt2 / 2, 6, 4, "start", muted, false},
		{0, 1, -6, 0, "end", muted, false},
		{p0.gx / norm, p0.gy / norm, 0, -8, "middle", red, true},
	}
	const reach = 0.42
	for _, d := range fan {
		f, _, _ := quadBowl(p0.x+0.01*d.ux, p0.y+0.01*d.uy)
		tx, ty := px(p0.x+reach*d.ux), py(p0.y+reach*d.uy)
		width := 1.3
		if d.gradDir {
			width = 2.5
		}
		c.arrow(px(p0.x), py(p0.y), tx, ty, pen{color: d.color, width: width})
		c.text(tx+d.dx, ty+d.dy, fmt.Sprintf("+%.4f", f-p0.f), font{anchor: d.anchor, size: 11, color: d.color, bold: d.gradDir})
	}

	// Descent: the steps −η∇f, the first three labelled, the rest fading towards the minimum.
	for i := 1; i < len(path); i++ {
		a, b := path[i-1], path[i]
		if i <= 3 {
			c.arrow(px(a.x), py(a.y), px(b.x), py(b.y), pen{color: blue, width: 2.2})
		} else {
			c.line(px(a.x), py(a.y), px(b.x), py(b.y), pen{color: blue, width: 1, dash: true})
		}
	}
	for i := len(path) - 1; i >= 0; i-- {
		p := path[i]
		r, color := 4.5, blue
		if i > 3 {
			r = 2.5
		}
		c.dot(px(p.x), py(p.y), r, color)
		if i <= 3 {
			c.text(px(p.x)+8, py(p.y)+16, fmt.Sprintf("%d: f = %.3g", i, p.f), font{size: 11, bold: true})
		}
	}
	c.dot(px(0), py(0), 5, ink)
	c.text(px(0)+8, py(0)+18, "минимум f = 0", font{size: 11})

	legend := []struct{ text, color string }{
		{"f(x, y) = x² + 2y², шаг η = 0.1", ink},
		{"Пунктир: линии уровня через точки 0–3.", muted},
		{"", ""},
		{"Из точки 0 сдвигаемся на 0.01 в разные", ink},
		{"стороны; числа — насколько выросла f.", ink},
		{"Серые: оси x, y и диагональ.", muted},
		{fmt.Sprintf("Красная: ∇f = (%g, %g), рост максимален.", p0.gx, p0.gy), red},
		{"", ""},
		{"Синие: шаги −η·∇f, против градиента,", blue},
		{"туда, где f убывает быстрее всего.", blue},
		{"В каждой точке градиент новый, и шаг", ink},
		{"снова идёт поперёк линии уровня.", ink},
		{"", ""},
		{"Шаги укорачиваются сами: у минимума", ink},
		{"‖∇f‖ → 0. По y путь сходится быстрее", ink},
		{"(×0.6 за шаг против ×0.8 по x).", ink},
	}
	for i, l := range legend {
		f := font{size: 12, color: l.color}
		if i == 0 {
			f.bold = true
		}
		c.text(450, 50+float64(i)*19, l.text, f)
	}
	return c
}

// l03GDTaylor: one GD step on f(w) = (w − 3)² from w = 0 (section 6.1). The tangent at w = 0 predicts
// f − η·g²; the parabola bends up by Δ² on top of it. For η = 0.1 the bend is small, for η = 1.1 it wins.
func l03GDTaylor() *canvas {
	f0, g := parabola(0)
	tangent := func(w float64) float64 { return f0 + g*w }
	curve := func(w float64) float64 { f, _ := parabola(w); return f }

	const top, pw, ph = 56.0, 300.0, 260.0
	c := newCanvas(760, 410)

	type frame struct {
		px, py             func(float64) float64
		wlo, whi, flo, fhi float64
	}
	axes := func(left, wlo, whi, flo, fhi, wstep, fstep float64) frame {
		fr := frame{
			px:  func(w float64) float64 { return left + (w-wlo)/(whi-wlo)*pw },
			py:  func(f float64) float64 { return top + (fhi-f)/(fhi-flo)*ph },
			wlo: wlo, whi: whi, flo: flo, fhi: fhi,
		}
		for k := math.Ceil(wlo / wstep); k*wstep <= whi+1e-9; k++ {
			v := round2(k * wstep)
			c.line(fr.px(v), top, fr.px(v), top+ph, pen{color: "#f3f4f6", width: 1})
			c.text(fr.px(v), top+ph+16, fmt.Sprintf("%g", v), font{anchor: "middle", size: 11, color: muted})
		}
		for k := math.Ceil(flo / fstep); k*fstep <= fhi+1e-9; k++ {
			v := round2(k * fstep)
			c.line(left, fr.py(v), left+pw, fr.py(v), pen{color: "#f3f4f6", width: 1})
			c.text(left-6, fr.py(v)+4, minus("%g", v), font{anchor: "end", size: 11, color: muted})
		}
		if flo < 0 {
			c.line(left, fr.py(0), left+pw, fr.py(0), pen{color: cellLine, width: 1})
		}
		c.rect(left, top, pw, ph, pen{color: cellLine, width: 1})
		c.text(left+pw/2, top+ph+34, "w", font{anchor: "middle", size: 14, bold: true})
		return fr
	}
	// plot draws fn over the frame, cutting the line where it leaves the plot.
	plot := func(fr frame, fn func(float64) float64, p pen) {
		var seg [][2]float64
		flush := func() {
			if len(seg) > 1 {
				c.polyline(seg, p)
			}
			seg = nil
		}
		for k := 0; k <= 300; k++ {
			w := fr.wlo + (fr.whi-fr.wlo)*float64(k)/300
			f := fn(w)
			if f < fr.flo || f > fr.fhi {
				flush()
				continue
			}
			seg = append(seg, [2]float64{fr.px(w), fr.py(f)})
		}
		flush()
	}

	// Left: η = 0.1. The step lands a little above the tangent.
	{
		const eta = 0.1
		d := -eta * g
		f1, lin := curve(d), tangent(d)
		fr := axes(60, -0.1, 1.4, 2, 10, 0.2, 1)
		c.text(60, top-24, fmt.Sprintf("η = %g: шаг маленький, касательная почти права", eta), font{size: 13, bold: true})
		plot(fr, tangent, pen{color: orange, width: 1.6})
		plot(fr, curve, pen{color: blue, width: 2.2})
		x0, x1 := fr.px(0), fr.px(d)
		c.line(x0, fr.py(f0), x1+40, fr.py(f0), pen{color: muted, width: 1, dash: true})
		c.text(x1+44, fr.py(f0)+4, fmt.Sprintf("старт: f = %g", f0), font{size: 11, color: muted})

		bx := x1 + 10
		c.line(bx, fr.py(f0), bx, fr.py(lin), pen{color: orange, width: 2})
		c.text(bx+6, fr.py((f0+lin)/2)-6, "касательная:", font{size: 11, color: orange})
		c.text(bx+6, fr.py((f0+lin)/2)+9, minus("−η·g² = %g", round2(lin-f0)), font{size: 11, color: orange, bold: true})
		c.line(x1-10, fr.py(lin), x1-10, fr.py(f1), pen{color: red, width: 2.5})
		c.text(x1-14, fr.py(lin)+20, fmt.Sprintf("изгиб: +Δ² = +%.2f", f1-lin), font{size: 11, color: red, anchor: "end", bold: true})

		c.dot(x0, fr.py(f0), 4.5, blue)
		c.dot(x1, fr.py(lin), 4, orange)
		c.dot(x1, fr.py(f1), 4.5, blue)
		c.text(x1+8, fr.py(lin)+16, fmt.Sprintf("прогноз %g", round2(lin)), font{size: 11, color: orange})
		c.text(x1+8, fr.py(f1)-6, fmt.Sprintf("на деле %.2f", f1), font{size: 11, color: blue, bold: true})

		ay := fr.py(2.6)
		c.arrow(x0, ay, x1, ay, pen{color: ink, width: 1.6})
		c.text((x0+x1)/2, ay-7, fmt.Sprintf("Δ = −η·g = %g", round2(d)), font{size: 11, anchor: "middle"})
	}

	// Right: η = 1.1. The tangent promises a negative loss, the parabola ends higher than it started.
	{
		const eta = 1.1
		d := -eta * g
		f1, lin := curve(d), tangent(d)
		fr := axes(440, -0.5, 7.5, -10, 22, 1, 5)
		c.text(440, top-24, fmt.Sprintf("η = %g: шаг большой, изгиб перевешивает", eta), font{size: 13, bold: true})
		plot(fr, tangent, pen{color: orange, width: 1.6})
		plot(fr, curve, pen{color: blue, width: 2.2})
		x0, x1 := fr.px(0), fr.px(d)
		c.line(x0, fr.py(f0), fr.px(7.5), fr.py(f0), pen{color: muted, width: 1, dash: true})
		c.text(x0+6, fr.py(f0)-6, fmt.Sprintf("старт: f = %g", f0), font{size: 11, color: muted})

		c.arrow(x1, fr.py(f1), x1, fr.py(fr.flo)-2, pen{color: red, width: 2, dash: true})
		c.text(x1-6, fr.py(-3), fmt.Sprintf("касательная: %s", minus("%g", round2(lin))), font{size: 11, color: orange, anchor: "end", bold: true})
		c.text(x1-6, fr.py(-3)+15, "(ниже графика)", font{size: 11, color: orange, anchor: "end"})
		c.text(x1-6, fr.py(-6.5)+4, fmt.Sprintf("изгиб: +Δ² = +%.2f", f1-lin), font{size: 11, color: red, anchor: "end", bold: true})

		f3, _ := parabola(3)
		c.dot(fr.px(3), fr.py(f3), 4, ink)
		c.text(fr.px(3), fr.py(f3)+16, "минимум", font{size: 11, anchor: "middle"})
		c.dot(x0, fr.py(f0), 4.5, blue)
		c.dot(x1, fr.py(f1), 4.5, red)
		c.text(x1-8, fr.py(f1)-8, fmt.Sprintf("на деле %.2f > %g", f1, f0), font{size: 11, color: red, anchor: "end", bold: true})

		ay := fr.py(19)
		c.arrow(x0, ay, x1, ay, pen{color: ink, width: 1.6})
		c.text((x0+x1)/2, ay-7, fmt.Sprintf("Δ = −η·g = %g", round2(d)), font{size: 11, anchor: "middle"})
	}

	legend := []struct{ text, color string }{
		{fmt.Sprintf("Синяя: f(w) = (w − 3)². Оранжевая: касательная в w = 0, f ≈ %g − %g·w (наклон g = %s).", f0, -g, minus("%g", g)), ink},
		{"Касательная обещает −η·g²; парабола добавляет Δ² = η²·g². Масштабы панелей разные.", muted},
	}
	for i, l := range legend {
		c.text(60, top+ph+62+float64(i)*19, l.text, font{size: 12, color: l.color})
	}
	return c
}

// parabola returns f = (w − 3)² and its derivative, computed by autograd.
func parabola(w float64) (f, g float64) {
	ws := autograd.S(w)
	out := ws.Sub(autograd.S(3)).Pow(2)
	out.Backward()
	return out.Data, ws.Grad
}

// round2 hides float noise such as 0.6000000000000001; adding 0 turns −0 into 0.
func round2(v float64) float64 { return math.Round(v*100)/100 + 0 }

// quadBowl returns f = x² + 2y² and its gradient, computed by autograd.
func quadBowl(x, y float64) (f, gx, gy float64) {
	xs, ys := autograd.S(x), autograd.S(y)
	out := xs.Pow(2).Add(autograd.S(2).Mul(ys.Pow(2)))
	out.Backward()
	return out.Data, xs.Grad, ys.Grad
}

func rows(t *tensor.Tensor) [][]float64 {
	s := t.Shape()
	out := make([][]float64, s[0])
	for i := range out {
		out[i] = make([]float64, s[1])
		for j := range out[i] {
			out[i][j] = float64(t.At(i, j))
		}
	}
	return out
}

func floats(xs []float32) []float64 {
	out := make([]float64, len(xs))
	for i, x := range xs {
		out[i] = float64(x)
	}
	return out
}

func pick(cond bool, color string) string {
	if cond {
		return color
	}
	return ""
}

func sign(v float64) float64 {
	if v < 0 {
		return -1
	}
	return 1
}

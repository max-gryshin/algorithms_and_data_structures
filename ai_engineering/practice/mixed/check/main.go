// Command check пересчитывает числовые ответы и контрольные точки из
// ai_engineering/practice/mixed/solutions.md.
//
// Запуск из корня репозитория:
//
//	go run ./ai_engineering/practice/mixed/check
package main

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
)

var total, failed int

// check сравнивает вычисленное значение got с числом want из solutions.md.
func check(id string, got, want, tol float64) {
	total++
	if math.Abs(got-want) <= tol {
		fmt.Printf("OK   %s\n", id)
		return
	}
	failed++
	fmt.Printf("FAIL %s got=%.6g want=%.6g\n", id, got, want)
}

func checkVec(id string, got, want []float64, tol float64) {
	if len(got) != len(want) {
		total++
		failed++
		fmt.Printf("FAIL %s len got=%d want=%d\n", id, len(got), len(want))
		return
	}
	for i := range got {
		check(fmt.Sprintf("%s[%d]", id, i), got[i], want[i], tol)
	}
}

func checkMat(id string, got, want [][]float64, tol float64) {
	if len(got) != len(want) {
		total++
		failed++
		fmt.Printf("FAIL %s rows got=%d want=%d\n", id, len(got), len(want))
		return
	}
	for i := range want {
		checkVec(fmt.Sprintf("%s[%d]", id, i), got[i], want[i], tol)
	}
}

func relu(z float64) float64 { return math.Max(0, z) }

func sigmoid(z float64) float64 { return 1 / (1 + math.Exp(-z)) }

func dot(a, b []float64) float64 {
	s := 0.0
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}

func matMul(a, b [][]float64) [][]float64 {
	out := make([][]float64, len(a))
	for i := range a {
		out[i] = make([]float64, len(b[0]))
		for j := range b[0] {
			for l := range b {
				out[i][j] += a[i][l] * b[l][j]
			}
		}
	}
	return out
}

func transpose(a [][]float64) [][]float64 {
	out := make([][]float64, len(a[0]))
	for j := range out {
		out[j] = make([]float64, len(a))
		for i := range a {
			out[j][i] = a[i][j]
		}
	}
	return out
}

func softmax(z []float64) []float64 {
	m := z[0]
	for _, v := range z {
		m = math.Max(m, v)
	}
	out := make([]float64, len(z))
	s := 0.0
	for i, v := range z {
		out[i] = math.Exp(v - m)
		s += out[i]
	}
	for i := range out {
		out[i] /= s
	}
	return out
}

func entropy(p []float64) float64 {
	h := 0.0
	for _, v := range p {
		if v > 0 {
			h -= v * math.Log(v)
		}
	}
	return h
}

func frob(a [][]float64) float64 {
	s := 0.0
	for _, r := range a {
		for _, v := range r {
			s += v * v
		}
	}
	return math.Sqrt(s)
}

// roundBF16 округляет x к ближайшему числу с 7 битами мантиссы (bf16), к чётному при равенстве.
func roundBF16(x float64) float64 {
	bits := math.Float32bits(float32(x))
	lsb := (bits >> 16) & 1
	bits += 0x7FFF + lsb
	bits &^= 0xFFFF
	return float64(math.Float32frombits(bits))
}

func m01() {
	W1 := [][]float64{{1, -1, -1}, {0, 0, 1}}
	W2 := []float64{1, -1, 1}
	g := func(a, b float64) ([]float64, float64) {
		z := matMul([][]float64{{a, b}}, W1)[0]
		h := make([]float64, 3)
		for i := range z {
			h[i] = relu(z[i])
		}
		return h, dot(h, W2)
	}
	check("M-01 тождество (3,5)", 3+relu(5-3), 5, 0)
	check("M-01 тождество (4,-1)", 4+relu(-1-4), 4, 0)
	cases := []struct {
		a, b float64
		h    []float64
		out  float64
	}{
		{3, 5, []float64{3, 0, 2}, 5},
		{-2, -6, []float64{0, 2, 0}, -2},
		{4, -1, []float64{4, 0, 0}, 4},
	}
	for _, c := range cases {
		h, out := g(c.a, c.b)
		checkVec(fmt.Sprintf("M-01 h(%g,%g)", c.a, c.b), h, c.h, 0)
		check(fmt.Sprintf("M-01 g(%g,%g)", c.a, c.b), out, math.Max(c.a, c.b), 0)
		check(fmt.Sprintf("M-01 g(%g,%g) ответ", c.a, c.b), out, c.out, 0)
	}
	check("M-01 max(1,0)+max(-1,0)", math.Max(1, 0)+math.Max(-1, 0), 1, 0)
}

func m02() {
	bitsBefore := (1000*math.Log2(4) + 3000*math.Log2(16)) / 4000
	check("M-02 loss до, бит", bitsBefore, 3.5, 1e-12)
	check("M-02 loss до, нат", bitsBefore*math.Ln2, 2.426, 1e-3)
	check("M-02 PPL до", math.Pow(2, bitsBefore), 11.31, 0.01)
	check("M-02 PPL до через e", math.Exp(bitsBefore*math.Ln2), 11.31, 0.01)
	bitsAfter := (1000*math.Log2(2) + 3000*math.Log2(16)) / 4000
	check("M-02 loss после, бит", bitsAfter, 3.25, 1e-12)
	check("M-02 PPL после", math.Pow(2, bitsAfter), 9.51, 0.01)
	check("M-02 студент до", (1000*4+3000*16)/4000.0, 13, 0)
	check("M-02 студент после", (1000*2+3000*16)/4000.0, 12.5, 0)
	check("M-02 улучшение %", (1-math.Pow(2, bitsAfter)/math.Pow(2, bitsBefore))*100, 16, 0.5)
	check("M-02 улучшение студента %", (1-12.5/13)*100, 4, 0.2)
}

func m03() {
	rows, n, m := 8.0*64, 256.0, 1024.0
	fwd := 2 * rows * n * m
	check("M-03 строк", rows, 512, 0)
	check("M-03 forward", fwd, 268435456, 0)
	check("M-03 dX", 2*rows*m*n, 268435456, 0)
	check("M-03 dW", 2*n*rows*m, 268435456, 0)
	bwd := 2 * fwd
	check("M-03 backward", bwd, 536870912, 0)
	check("M-03 всего", fwd+bwd, 805306368, 0)
	check("M-03 отношение", (fwd+bwd)/fwd, 3, 0)
	bias := (rows - 1) * m
	check("M-03 сложений db", bias, 523264, 0)
	check("M-03 доля db", bias/bwd, 0.00097, 0.00001)
	check("M-03 на вес и токен", (fwd+bwd)/(n*m*rows), 6, 0)
	check("M-03 весов", n*m, 262144, 0)
	check("M-03 байт X", rows*n*4, 524288, 0)
	check("M-03 без dX", (fwd+2*n*rows*m)/fwd, 2, 0)
}

func m04() {
	lr := 0.9 / 0.1 / (0.5 / 0.5)
	check("M-04 отношение правдоподобий", lr, 9, 1e-9)
	odds := lr * 0.02 / 0.98
	check("M-04 шансы прод", odds, 9.0/49, 1e-12)
	p := odds / (1 + odds)
	check("M-04 p прод", p, 9.0/58, 1e-12)
	check("M-04 p прод число", p, 0.155, 0.001)
	check("M-04 через логит", sigmoid(math.Log(9)-math.Log(49)), 0.155, 0.001)
	check("M-04 ln49", 2*1.946, 3.892, 1e-9)
	check("M-04 ln49 точно", math.Log(49), 3.892, 0.001)
	check("M-04 p train для 0.5", sigmoid(math.Log(49)), 0.98, 1e-9)
}

func m05() {
	beta := 0.5
	g := []float64{4, 2, 6}
	m, v := 0.0, 0.0
	wantM := []float64{2, 2, 4}
	wantHat := []float64{4, 8.0 / 3, 32.0 / 7}
	for t := 1; t <= 3; t++ {
		m = beta*m + (1-beta)*g[t-1]
		v = beta*v + g[t-1]
		check(fmt.Sprintf("M-05 m%d", t), m, wantM[t-1], 1e-12)
		check(fmt.Sprintf("M-05 m̂%d", t), m/(1-math.Pow(beta, float64(t))), wantHat[t-1], 1e-12)
	}
	check("M-05 m̂3 число", 32.0/7, 4.571, 0.001)
	check("M-05 m̂2 число", 8.0/3, 2.667, 0.001)
	w := []float64{0, 0, 0}
	sum, avg := 0.0, 0.0
	for i := 1; i <= 3; i++ {
		w[i-1] = (1 - beta) * math.Pow(beta, float64(3-i))
		sum += w[i-1]
	}
	checkVec("M-05 веса", w, []float64{0.125, 0.25, 0.5}, 1e-12)
	check("M-05 сумма весов", sum, 1-math.Pow(beta, 3), 1e-12)
	check("M-05 сумма весов число", sum, 0.875, 1e-12)
	for i := range w {
		avg += w[i] / sum * g[i]
	}
	check("M-05 m̂3 по весам", avg, 32.0/7, 1e-12)
	check("M-05 вес 1/7", w[0]/sum, 1.0/7, 1e-12)
	check("M-05 v3 momentum", v, 8, 1e-12)
	check("M-05 v3 = m3/(1-β)", m/(1-beta), 8, 1e-12)
	// постоянный градиент
	mc := 0.0
	for t := 1; t <= 5; t++ {
		mc = 0.9*mc + 0.1*7
		check(fmt.Sprintf("M-05 m̂ при g=7, t=%d", t), mc/(1-math.Pow(0.9, float64(t))), 7, 1e-12)
	}
}

func m06() {
	H, V := 128.0, 64.0
	eh2 := 0.5
	s2 := []float64{H * (2 / H) * eh2, H * (1 / H) * eh2, H * (2 / H) * eh2 * 0.01}
	checkVec("M-06 s²", s2, []float64{1, 0.5, 0.01}, 1e-12)
	check("M-06 ln64", 6*0.693, 4.158, 1e-9)
	check("M-06 ln64 точно", math.Log(V), 4.159, 0.001)
	want := []float64{4.659, 4.409, 4.164}
	for i, s := range s2 {
		check(fmt.Sprintf("M-06 loss %d", i), math.Log(V)+s/2, want[i], 0.001)
	}
	// Монте-Карло: средний loss при случайных логитах N(0, s²) и случайной цели.
	rng := rand.New(rand.NewPCG(1, 2))
	for i, s := range s2 {
		sd := math.Sqrt(s)
		const trials = 40000
		sum := 0.0
		z := make([]float64, int(V))
		for k := 0; k < trials; k++ {
			for j := range z {
				z[j] = rng.NormFloat64() * sd
			}
			p := softmax(z)
			sum += -math.Log(p[0])
		}
		// Приближение даёт ln V + s²/2; логарифм суммы чуть меньше (≈ (e^{s²}−1)/(2V)).
		check(fmt.Sprintf("M-06 Монте-Карло %d", i), sum/trials, want[i], 0.03)
	}
	check("M-06 поправка Йенсена", (math.E-1)/(2*V), 0.013, 0.001)
	check("M-06 e^2", math.Exp(2), 7.39, 0.01)
	check("M-06 доля 0.5/4.16", 0.5/4.159, 0.12, 0.005)
}

func m07() {
	z := []float64{math.Log(4), 0, 0}
	y := []float64{0, 1, 0}
	type res struct {
		T    float64
		p    []float64
		L    float64
		grad []float64
	}
	cases := []res{
		{1, []float64{2.0 / 3, 1.0 / 6, 1.0 / 6}, 1.792, []float64{2.0 / 3, -5.0 / 6, 1.0 / 6}},
		{0.5, []float64{8.0 / 9, 1.0 / 18, 1.0 / 18}, 2.890, []float64{16.0 / 9, -17.0 / 9, 1.0 / 9}},
		{2, []float64{0.5, 0.25, 0.25}, 1.386, []float64{0.25, -0.375, 0.125}},
	}
	for _, c := range cases {
		u := make([]float64, 3)
		for i := range z {
			u[i] = z[i] / c.T
		}
		p := softmax(u)
		checkVec(fmt.Sprintf("M-07 p T=%g", c.T), p, c.p, 1e-12)
		check(fmt.Sprintf("M-07 L T=%g", c.T), -math.Log(p[1]), c.L, 0.002)
		grad := make([]float64, 3)
		for i := range p {
			grad[i] = (p[i] - y[i]) / c.T
		}
		checkVec(fmt.Sprintf("M-07 dL/dz T=%g", c.T), grad, c.grad, 1e-12)
		// численная проверка градиента
		for i := range z {
			eps := 1e-6
			lp := func(d float64) float64 {
				uu := make([]float64, 3)
				for k := range z {
					zz := z[k]
					if k == i {
						zz += d
					}
					uu[k] = zz / c.T
				}
				return -math.Log(softmax(uu)[1])
			}
			check(fmt.Sprintf("M-07 численно T=%g z%d", c.T, i), (lp(eps)-lp(-eps))/(2*eps), c.grad[i], 1e-6)
		}
	}
	checkVec("M-07 округление T=0.5", []float64{16.0 / 9, -17.0 / 9, 1.0 / 9}, []float64{1.778, -1.889, 0.111}, 0.001)
	check("M-07 ln18 из констант", 0.693+2*1.099, 2.891, 1e-9)
}

func m08() {
	x := []float64{1, 2, -2}
	g := []float64{3, -4}
	outer := func(a, b []float64) [][]float64 {
		return matMul(transpose([][]float64{a}), [][]float64{b})
	}
	dW := outer(x, g)
	checkMat("M-08 dW", dW, [][]float64{{3, -4}, {6, -8}, {-6, 8}}, 0)
	check("M-08 ‖x‖", math.Sqrt(dot(x, x)), 3, 1e-12)
	check("M-08 ‖g‖", math.Sqrt(dot(g, g)), 5, 1e-12)
	check("M-08 сумма квадратов", frob(dW)*frob(dW), 225, 1e-9)
	check("M-08 ‖dW‖_F", frob(dW), 15, 1e-12)
	// σ₁ = ‖x‖‖g‖: dW·v₁ = σ₁·u₁ при v₁ = g/‖g‖
	v1 := []float64{0.6, -0.8}
	Av := matMul(dW, transpose([][]float64{v1}))
	u1 := []float64{1.0 / 3, 2.0 / 3, -2.0 / 3}
	for i := range u1 {
		check(fmt.Sprintf("M-08 dW·v₁ = 15·u₁ [%d]", i), Av[i][0], 15*u1[i], 1e-12)
	}
	clip := make([][]float64, 3)
	for i := range dW {
		clip[i] = []float64{dW[i][0] / 15, dW[i][1] / 15}
	}
	checkMat("M-08 обрезанный", clip, [][]float64{{0.2, -0.267}, {0.4, -0.533}, {-0.4, 0.533}}, 0.001)
	check("M-08 норма после", frob(clip), 1, 1e-12)
	x2 := []float64{2, 4, -4}
	g2 := []float64{1, 1}
	d2 := outer(x2, g2)
	sum := make([][]float64, 3)
	for i := range sum {
		sum[i] = []float64{dW[i][0] + d2[i][0], dW[i][1] + d2[i][1]}
	}
	checkMat("M-08 две позиции", sum, [][]float64{{5, -2}, {10, -4}, {-10, 4}}, 0)
	// ранг 1: все миноры 2×2 равны нулю
	for i := 0; i < 3; i++ {
		for k := i + 1; k < 3; k++ {
			check(fmt.Sprintf("M-08 минор %d%d", i, k), sum[i][0]*sum[k][1]-sum[i][1]*sum[k][0], 0, 1e-12)
		}
	}
	check("M-08 норма двух", frob(sum), 16.155, 0.001)
	check("M-08 3·√29 из констант", 3*5.385, 16.155, 1e-9)
	check("M-08 сумма квадратов двух", frob(sum)*frob(sum), 261, 1e-9)
}

func m09() {
	x := [][]float64{{1, 2}}
	W1 := [][]float64{{1, -2, 0.5}, {1, 0, 1}}
	b1 := []float64{0, 1, -1}
	W2 := []float64{1, 2, -2}
	b2 := 0.5
	forward := func(W2 []float64) (z1, h []float64, yh, L float64) {
		z1 = matMul(x, W1)[0]
		h = make([]float64, 3)
		for i := range z1 {
			z1[i] += b1[i]
			h[i] = relu(z1[i])
		}
		yh = dot(h, W2) + b2
		return z1, h, yh, (yh - 2) * (yh - 2)
	}
	z1, h, yh, L := forward(W2)
	checkVec("M-09 z1", z1, []float64{3, -1, 1.5}, 1e-12)
	checkVec("M-09 h", h, []float64{3, 0, 1.5}, 1e-12)
	check("M-09 ŷ", yh, 0.5, 1e-12)
	check("M-09 L", L, 2.25, 1e-12)
	dy := 2 * (yh - 2)
	check("M-09 dŷ", dy, -3, 1e-12)
	dW2 := make([]float64, 3)
	dh := make([]float64, 3)
	dz := make([]float64, 3)
	for i := range h {
		dW2[i] = h[i] * dy
		dh[i] = dy * W2[i]
		if z1[i] > 0 {
			dz[i] = dh[i]
		}
	}
	checkVec("M-09 dW2", dW2, []float64{-9, 0, -4.5}, 1e-12)
	checkVec("M-09 dh", dh, []float64{-3, -6, 6}, 1e-12)
	checkVec("M-09 dz1", dz, []float64{-3, 0, 6}, 1e-12)
	dW1 := matMul(transpose(x), [][]float64{dz})
	checkMat("M-09 dW1", dW1, [][]float64{{-3, 0, 6}, {-6, 0, 12}}, 1e-12)
	dx := matMul([][]float64{dz}, transpose(W1))[0]
	checkVec("M-09 dx", dx, []float64{0, 3}, 1e-12)
	W2p := []float64{1, 2, -1.9}
	_, _, yh2, L2 := forward(W2p)
	check("M-09 ŷ после", yh2, 0.65, 1e-12)
	check("M-09 L после", L2, 1.8225, 1e-12)
	check("M-09 ΔL", L2-L, -0.4275, 1e-12)
	check("M-09 прогноз", dW2[2]*0.1, -0.45, 1e-12)
	check("M-09 разница", (L2-L)-dW2[2]*0.1, 0.0225, 1e-12)
}

func m11() {
	x := []float64{2, -1}
	forward := func(w []float64, b float64) (z, y, L float64) {
		z = dot(x, w) + b
		y = relu(z)
		return z, y, (y - 2) * (y - 2)
	}
	w := []float64{0.5, 1}
	b := 0.5
	z, y, L := forward(w, b)
	check("M-11 z", z, 0.5, 1e-12)
	check("M-11 y", y, 0.5, 1e-12)
	check("M-11 L", L, 2.25, 1e-12)
	dz := 2 * (y - 2)
	gw := []float64{dz * x[0], dz * x[1]}
	checkVec("M-11 dL/dw", gw, []float64{-6, 3}, 1e-12)
	check("M-11 dL/db", dz, -3, 1e-12)
	ws := []float64{w[0] - 0.1*gw[0], w[1] - 0.1*gw[1]}
	bs := b - 0.1*dz
	checkVec("M-11 SGD w", ws, []float64{1.1, 0.7}, 1e-12)
	check("M-11 SGD b", bs, 0.8, 1e-12)
	zs, _, Ls := forward(ws, bs)
	check("M-11 SGD z", zs, 2.3, 1e-12)
	check("M-11 SGD L", Ls, 0.09, 1e-12)
	adam := func(g float64) float64 {
		m := 0.1 * g
		v := 0.001 * g * g
		mh := m / (1 - 0.9)
		vh := v / (1 - 0.999)
		return 0.1 * mh / (math.Sqrt(vh) + 1e-8)
	}
	wa := []float64{w[0] - adam(gw[0]), w[1] - adam(gw[1])}
	ba := b - adam(dz)
	checkVec("M-11 Adam w", wa, []float64{0.6, 0.9}, 1e-9)
	check("M-11 Adam b", ba, 0.6, 1e-9)
	za, _, La := forward(wa, ba)
	check("M-11 Adam z", za, 0.9, 1e-8)
	check("M-11 Adam L", La, 1.21, 1e-8)
	zd, yd, _ := forward(w, -1)
	check("M-11 мёртвый z", zd, -1, 1e-12)
	check("M-11 мёртвый y", yd, 0, 0)
	check("M-11 мёртвый шаг", adam(0), 0, 0)
	nan := 0.0 / func() float64 { return 0 }()
	check("M-11 0/0 это NaN", boolToF(math.IsNaN(nan)), 1, 0)
}

func boolToF(b bool) float64 {
	if b {
		return 1
	}
	return 0
}

func m10() {
	d := 64.0
	check("M-10 σ", math.Sqrt(d), 8, 0)
	check("M-10 скор в σ", 16/math.Sqrt(d), 2, 0)
	grad := func(scale float64) (p []float64, dz1, ds1 float64) {
		p = softmax([]float64{16 / scale, 0})
		g := []float64{1, -1}
		gp := dot(g, p)
		dz1 = p[0] * (g[0] - gp)
		return p, dz1, dz1 / scale
	}
	p, dz, ds := grad(1)
	check("M-10 p2 без масштаба", p[1], 1.125e-7, 0.001e-7)
	check("M-10 dz1 без масштаба", dz, 2.25e-7, 0.002e-7)
	check("M-10 ds1 без масштаба", ds, 2.25e-7, 0.002e-7)
	pS, dzS, dsS := grad(8)
	checkVec("M-10 p с √d", pS, []float64{0.8808, 0.1192}, 1e-4)
	check("M-10 p1 из константы", 1/(1+0.1353), 0.8808, 1e-4)
	check("M-10 dz1 с √d", dzS, 0.2100, 1e-4)
	check("M-10 dz1 = 2p1p2", dzS, 2*pS[0]*pS[1], 1e-12)
	check("M-10 ds1 с √d", dsS, 0.02625, 1e-5)
	check("M-10 отношение", dsS/ds, 1.17e5, 0.01e5)
	check("M-10 отношение p1p2", pS[0]*pS[1]/(p[0]*p[1]), 9.3e5, 0.1e5)
	pD, dzD, dsD := grad(64)
	check("M-10 p1 при d", pD[0], 0.5622, 1e-4)
	check("M-10 2p1p2 при d", dzD, 0.4923, 1e-4)
	check("M-10 ds1 при d", dsD, 0.0077, 1e-4)
	check("M-10 √d/d", dsS/dsD, 3.4, 0.05)
	// численная проверка ∂L/∂s₁ для √d
	o := func(s1 float64) float64 {
		q := softmax([]float64{s1 / 8, 0})
		return q[0] - q[1]
	}
	check("M-10 численно", (o(16+1e-6)-o(16-1e-6))/2e-6, dsS, 1e-8)
}

func m12() {
	pi := 0.25
	pA, qA, pB, qB := 0.6, 0.2, 0.5, 0.25
	w := func(p, q float64) float64 { return math.Log(p * (1 - q) / (q * (1 - p))) }
	wA, wB := w(pA, qA), w(pB, qB)
	b := math.Log(pi/(1-pi)) + math.Log((1-pA)/(1-qA)) + math.Log((1-pB)/(1-qB))
	check("M-12 wA", wA, math.Log(6), 1e-12)
	check("M-12 wA число", wA, 1.792, 0.001)
	check("M-12 wB", wB, math.Log(3), 1e-12)
	check("M-12 wB число", wB, 1.099, 0.001)
	check("M-12 b", b, -2*math.Log(3), 1e-12)
	check("M-12 b число", b, -2.197, 0.001)
	check("M-12 произведение 1/9", (1.0/3)*(1.0/2)*(2.0/3), 1.0/9, 1e-12)
	direct := func(xa, xb float64) float64 {
		f := func(p, x float64) float64 { return x*p + (1-x)*(1-p) }
		s := pi * f(pA, xa) * f(pB, xb)
		n := (1 - pi) * f(qA, xa) * f(qB, xb)
		return s / (s + n)
	}
	cases := []struct{ xa, xb, want float64 }{{1, 1, 2.0 / 3}, {1, 0, 0.4}, {0, 1, 0.25}, {0, 0, 0.1}}
	for _, c := range cases {
		check(fmt.Sprintf("M-12 σ(z) (%g,%g)", c.xa, c.xb), sigmoid(b+wA*c.xa+wB*c.xb), c.want, 1e-12)
		check(fmt.Sprintf("M-12 Байес (%g,%g)", c.xa, c.xb), direct(c.xa, c.xb), c.want, 1e-12)
	}
	check("M-12 спам (1,1)", 0.25*0.6*0.5, 0.075, 1e-12)
	check("M-12 не спам (1,1)", 0.75*0.2*0.25, 0.0375, 1e-12)
	check("M-12 спам (0,1)", 0.25*0.4*0.5, 0.05, 1e-12)
	check("M-12 не спам (0,1)", 0.75*0.8*0.25, 0.15, 1e-12)
	sm := softmax([]float64{math.Log(0.075), math.Log(0.0375)})
	check("M-12 softmax", sm[0], 2.0/3, 1e-12)
	check("M-12 разность логитов", math.Log(0.075)-math.Log(0.0375), math.Log(2), 1e-12)
	check("M-12 b без отсутствующих", math.Log(pi/(1-pi)), -1.099, 0.001)
}

func m13() {
	X := [][]float64{{1, 2}, {0, 1}}
	W := [][]float64{{2, 0}, {1, -1}}
	G := [][]float64{{1, 0}, {-1, 2}}
	Z := matMul(X, W)
	checkMat("M-13 Z", Z, [][]float64{{4, -2}, {1, -1}}, 0)
	L := func(Z [][]float64) float64 { return Z[0][0] - Z[1][0] + 2*Z[1][1] }
	check("M-13 L", L(Z), 1, 0)
	checkMat("M-13 студент G·Xᵀ", matMul(G, transpose(X)), [][]float64{{1, 0}, {3, 2}}, 0)
	checkMat("M-13 студент Wᵀ·G", matMul(transpose(W), G), [][]float64{{1, 2}, {1, -2}}, 0)
	dW := matMul(transpose(X), G)
	dX := matMul(G, transpose(W))
	checkMat("M-13 dW", dW, [][]float64{{1, 0}, {1, 2}}, 0)
	checkMat("M-13 dX", dX, [][]float64{{2, 1}, {-2, -3}}, 0)
	// конечная разность по каждому элементу W и X (L линейна, ε = 1 точна)
	for l := 0; l < 2; l++ {
		for j := 0; j < 2; j++ {
			W2 := [][]float64{{W[0][0], W[0][1]}, {W[1][0], W[1][1]}}
			W2[l][j]++
			check(fmt.Sprintf("M-13 dW[%d][%d] перебором", l, j), L(matMul(X, W2))-L(Z), dW[l][j], 1e-12)
			X2 := [][]float64{{X[0][0], X[0][1]}, {X[1][0], X[1][1]}}
			X2[l][j]++
			check(fmt.Sprintf("M-13 dX[%d][%d] перебором", l, j), L(matMul(X2, W))-L(Z), dX[l][j], 1e-12)
		}
	}
	check("M-13 w21 вручную", 2*1+1*(-1), 1, 0)
}

func m14() {
	n, s2 := 200.0, 2/200.0
	eh2 := 0.5
	check("M-14 без dropout", n*s2*eh2, 1, 1e-12)
	for _, c := range []struct{ p, v, sd float64 }{{0.2, 1.25, 1.118}, {0.5, 2, 1.414}} {
		ed2 := (1 - c.p) * eh2 / ((1 - c.p) * (1 - c.p))
		check(fmt.Sprintf("M-14 𝔼[d²] p=%g", c.p), ed2, eh2/(1-c.p), 1e-12)
		v := n * s2 * ed2
		check(fmt.Sprintf("M-14 Var p=%g", c.p), v, c.v, 1e-12)
		check(fmt.Sprintf("M-14 std p=%g", c.p), math.Sqrt(v), c.sd, 0.001)
	}
	// перебор: h ∈ {0, 1} с вероятностью ½ (𝔼[h²] = ½), маска m ∈ {0, 1}
	p := 0.5
	ed, ed2 := 0.0, 0.0
	for _, h := range []float64{0, 1} {
		for _, m := range []float64{0, 1} {
			pr := 0.5 * map[float64]float64{0: p, 1: 1 - p}[m]
			d := m * h / (1 - p)
			ed += pr * d
			ed2 += pr * d * d
		}
	}
	check("M-14 перебор 𝔼[d]", ed, 0.5, 1e-12)
	check("M-14 перебор 𝔼[d²]", ed2, 0.5/(1-p), 1e-12)
}

func m15() {
	W := [][]float64{{0, 0, 0}, {0, 0, 0}}
	step := func(X [][]float64, t []int) ([][]float64, [][]float64, [][]float64) {
		Z := matMul(X, W)
		G := make([][]float64, len(X))
		for i := range Z {
			p := softmax(Z[i])
			G[i] = make([]float64, 3)
			for k := range p {
				y := 0.0
				if k == t[i] {
					y = 1
				}
				G[i][k] = (p[k] - y) / float64(len(X))
			}
		}
		dW := matMul(transpose(X), G)
		Wn := make([][]float64, 2)
		for i := range dW {
			Wn[i] = make([]float64, 3)
			for k := range dW[i] {
				Wn[i][k] = W[i][k] - 1*dW[i][k]
			}
		}
		return G, dW, Wn
	}
	meanLoss := func(X, W [][]float64, t []int) (float64, [][]float64, []float64) {
		Z := matMul(X, W)
		s := 0.0
		pt := make([]float64, len(X))
		for i := range Z {
			pt[i] = softmax(Z[i])[t[i]]
			s -= math.Log(pt[i])
		}
		return s / float64(len(X)), Z, pt
	}
	X := [][]float64{{1, 1}, {1, -1}}
	t := []int{0, 1}
	L0, _, _ := meanLoss(X, W, t)
	check("M-15 L старт", L0, 1.099, 0.001)
	check("M-15 PPL старт", math.Exp(L0), 3, 1e-12)
	G, dW, Wn := step(X, t)
	checkMat("M-15 G", G, [][]float64{{-1.0 / 3, 1.0 / 6, 1.0 / 6}, {1.0 / 6, -1.0 / 3, 1.0 / 6}}, 1e-12)
	checkMat("M-15 dW", dW, [][]float64{{-1.0 / 6, -1.0 / 6, 1.0 / 3}, {-0.5, 0.5, 0}}, 1e-12)
	checkMat("M-15 W", Wn, [][]float64{{1.0 / 6, 1.0 / 6, -1.0 / 3}, {0.5, -0.5, 0}}, 1e-12)
	L1, Z1, pt := meanLoss(X, Wn, t)
	checkMat("M-15 Z", Z1, [][]float64{{2.0 / 3, -1.0 / 3, -1.0 / 3}, {-1.0 / 3, 2.0 / 3, -1.0 / 3}}, 1e-12)
	checkVec("M-15 p_t", pt, []float64{0.576, 0.576}, 0.001)
	check("M-15 1+2/e из констант", 1+2*0.368, 1.736, 1e-9)
	check("M-15 L", L1, 0.5515, 0.0005)
	check("M-15 PPL", math.Exp(L1), 1.736, 0.001)
	check("M-15 -2·G1 = Δz1", -2*G[0][0], Z1[0][0], 1e-12)
	check("M-15 x1·x2", dot(X[0], X[1]), 0, 0)
	Xs := [][]float64{{1, 1}, {1, 1}}
	_, _, Ws := step(Xs, t)
	Ls, Zs, pts := meanLoss(Xs, Ws, t)
	checkVec("M-15 одинаковые x: z", Zs[0], []float64{1.0 / 3, 1.0 / 3, -2.0 / 3}, 1e-12)
	checkVec("M-15 одинаковые x: p_t", pts, []float64{0.422, 0.422}, 0.001)
	check("M-15 2+e^-1", 2+math.Exp(-1), 2.368, 0.001)
	check("M-15 одинаковые x: L", Ls, 0.862, 0.001)
	check("M-15 одинаковые x: PPL", math.Exp(Ls), 2.368, 0.001)
	check("M-15 пол PPL", math.Exp(-(math.Log(0.5)+math.Log(0.5))/2), 2, 1e-12)
}

func m16() {
	lecun := func(in, _ float64) float64 { return 1 / in }
	xavier := func(in, out float64) float64 { return 2 / (in + out) }
	f := func(s func(in, out float64) float64, in, out float64) (fwd, bwd float64) {
		v := s(in, out)
		return in * v, out * v
	}
	lf1, lb1 := f(lecun, 512, 2048)
	check("M-16 LeCun fwd", lf1, 1, 1e-12)
	check("M-16 LeCun bwd", lb1, 4, 1e-12)
	xf1, xb1 := f(xavier, 512, 2048)
	check("M-16 Xavier σ²", xavier(512, 2048), 1.0/1280, 1e-15)
	check("M-16 Xavier fwd", xf1, 0.4, 1e-12)
	check("M-16 Xavier bwd", xb1, 1.6, 1e-12)
	lf2, lb2 := f(lecun, 2048, 512)
	check("M-16 LeCun 2 bwd", lb2, 0.25, 1e-12)
	check("M-16 LeCun пара fwd", lf1*lf2, 1, 1e-12)
	check("M-16 LeCun пара bwd", lb1*lb2, 1, 1e-12)
	xf2, xb2 := f(xavier, 2048, 512)
	check("M-16 Xavier 2 fwd", xf2, 1.6, 1e-12)
	check("M-16 Xavier 2 bwd", xb2, 0.4, 1e-12)
	check("M-16 Xavier пара fwd", xf1*xf2, 0.64, 1e-12)
	check("M-16 Xavier пара bwd", xb1*xb2, 0.64, 1e-12)
	check("M-16 контрольная", 4*512*2048/(2560.0*2560), 0.64, 1e-12)
	// Монте-Карло: Var(Σ gⱼwₗⱼ) = n_out·σ²·𝔼[g²] при g со смещённым средним
	rng := rand.New(rand.NewPCG(3, 4))
	nOut, s2 := 50, 0.02
	const trials = 100000
	sum2 := 0.0
	for k := 0; k < trials; k++ {
		s := 0.0
		for j := 0; j < nOut; j++ {
			g := 1 + rng.NormFloat64() // 𝔼[g] = 1, 𝔼[g²] = 2
			s += g * rng.NormFloat64() * math.Sqrt(s2)
		}
		sum2 += s * s
	}
	check("M-16 Монте-Карло Var", sum2/trials, float64(nOut)*s2*2, 0.05)
}

func m17() {
	h := func(p ...float64) float64 { return entropy(p) }
	check("M-17 старт", math.Log(2), 0.693, 0.001)
	ha := h(0.25, 0.75)
	check("M-17 H(а)", ha, 0.5623, 0.0001)
	check("M-17 H(а) из констант", 0.25*1.386+0.75*0.2877, 0.5623, 0.0002)
	hc := 0.5*ha + 0.5*math.Log(2)
	check("M-17 H(Y|X)", hc, 0.6277, 0.0001)
	check("M-17 PPL", math.Exp(hc), 1.873, 0.001)
	// W = [[0, ln 3], [0, 0]] даёт нужные распределения
	checkVec("M-17 softmax строки а", softmax([]float64{0, math.Log(3)}), []float64{0.25, 0.75}, 1e-12)
	checkVec("M-17 softmax строки б", softmax([]float64{0, 0}), []float64{0.5, 0.5}, 1e-12)
	// loss этой W на 16 парах
	L := (2*-math.Log(0.25) + 6*-math.Log(0.75) + 4*-math.Log(0.5) + 4*-math.Log(0.5)) / 16
	check("M-17 loss W", L, hc, 1e-12)
	hy := h(0.375, 0.625)
	check("M-17 H(Y)", hy, 0.6616, 0.0001)
	check("M-17 H(Y) из констант", 0.375*0.981+0.625*0.470, 0.6616, 0.0003)
	check("M-17 I(X;Y)", hy-hc, 0.0339, 0.0001)
}

func m18() {
	check("M-18 шаг bf16 у 1", math.Pow(2, -7), 7.81e-3, 0.01e-3)
	check("M-18 w=1 после шага вниз", roundBF16(1-3e-4), 1, 0)
	check("M-18 w=1 после шага вверх", roundBF16(1+3e-4), 1, 0)
	w := 1.0
	for i := 0; i < 1000; i++ {
		w = roundBF16(w - 3e-4)
	}
	check("M-18 w=1 через 1000 шагов", w, 1, 0)
	w0 := roundBF16(0.01)
	check("M-18 0.01 на отрезке [2^-7, 2^-6)", boolToF(w0 >= math.Pow(2, -7) && w0 < math.Pow(2, -6)), 1, 0)
	check("M-18 шаг у 0.01", math.Pow(2, -14), 6.10e-5, 0.01e-5)
	check("M-18 шагов сетки", 3e-4/math.Pow(2, -14), 4.92, 0.01)
	w1 := roundBF16(w0 - 3e-4)
	check("M-18 применилось", w0-w1, 3.05e-4, 0.01e-4)
	check("M-18 ошибка %", math.Abs(w0-w1-3e-4)/3e-4*100, 2, 0.5)
	check("M-18 wd при w=1", 3e-4*0.1*1, 3e-5, 1e-15)
	check("M-18 wd потерян при 1", roundBF16(1-3e-5), 1, 0)
	check("M-18 wd потерян при 0.01", roundBF16(w0-3e-7), w0, 0)
	check("M-18 шаг fp32 у 1", math.Pow(2, -23), 1.19e-7, 0.01e-7)
	check("M-18 сеток fp32 на шаг", 3e-4/math.Pow(2, -23), 2500, 20)
	check("M-18 сеток fp32 на wd", 3e-5/math.Pow(2, -23), 250, 2)
	w32 := float32(1)
	w32 -= float32(3e-4)
	check("M-18 fp32 сохранил", float64(1-w32), 3e-4, 1e-7)
	check("M-18 байт mixed", 2+2+4+4+4, 16, 0)
	check("M-18 ГБ mixed", 3e9*16/1e9, 48, 0)
	check("M-18 ГБ bf16", 3e9*8/1e9, 24, 0)
}

func m19() {
	y := []float64{0.8, 0.1, 0.1}
	check("M-19 y0", 0.7+0.3/3, 0.8, 1e-12)
	hy := entropy(y)
	check("M-19 H(y)", hy, 0.6390, 0.0001)
	check("M-19 H(y) из констант", 0.8*0.2231+0.2*2.3026, 0.6390, 0.0001)
	loss := func(z []float64) float64 {
		p := softmax(z)
		s := 0.0
		for k := range p {
			s -= y[k] * math.Log(p[k])
		}
		return s
	}
	zOpt := []float64{math.Log(8), 0, 0}
	checkVec("M-19 p при ln 8", softmax(zOpt), y, 1e-12)
	check("M-19 ln 8", 3*0.693, 2.079, 1e-9)
	check("M-19 L при оптимуме", loss(zOpt), hy, 1e-12)
	z := []float64{math.Log(18), 0, 0}
	p := softmax(z)
	checkVec("M-19 p", p, []float64{0.9, 0.05, 0.05}, 1e-12)
	L := loss(z)
	check("M-19 L", L, 0.6834, 0.0001)
	check("M-19 KL", L-hy, 0.0444, 0.0001)
	grad := []float64{p[0] - y[0], p[1] - y[1], p[2] - y[2]}
	checkVec("M-19 градиент", grad, []float64{0.1, -0.05, -0.05}, 1e-12)
	for k := range z {
		zp := append([]float64(nil), z...)
		zm := append([]float64(nil), z...)
		zp[k] += 1e-6
		zm[k] -= 1e-6
		check(fmt.Sprintf("M-19 численно z%d", k), (loss(zp)-loss(zm))/2e-6, grad[k], 1e-7)
	}
}

func m20() {
	E := [][]float64{{1, 0}, {0, 2}, {3, 1}, {-1, 1}}
	ids := []int{3, 1, 3}
	X := make([][]float64, len(ids))
	for i, c := range ids {
		X[i] = make([]float64, 4)
		X[i][c] = 1
	}
	checkMat("M-20 X·E", matMul(X, E), [][]float64{{-1, 1}, {0, 2}, {-1, 1}}, 0)
	G := [][]float64{{1, 2}, {0, -1}, {3, 0}}
	dE := matMul(transpose(X), G)
	want := [][]float64{{0, 0}, {0, -1}, {0, 0}, {4, 2}}
	checkMat("M-20 Xᵀ·G", dE, want, 0)
	sc := [][]float64{{0, 0}, {0, 0}, {0, 0}, {0, 0}}
	for i, c := range ids {
		sc[c][0] += G[i][0]
		sc[c][1] += G[i][1]
	}
	checkMat("M-20 scatter-add", sc, want, 0)
	n, V, D := 1024.0, 32768.0, 512.0
	check("M-20 FLOP X·E", 2*n*V*D, math.Pow(2, 35), 0)
	check("M-20 FLOP число", 2*n*V*D, 3.44e10, 0.01e10)
	check("M-20 сложений", n*D, 524288, 0)
	check("M-20 отношение", 2*n*V*D/(n*D), 65536, 0)
	check("M-20 байт X", n*V*4, 134217728, 0)
	check("M-20 МиБ", n*V*4/(1<<20), 128, 0)
	check("M-20 ids байт", n*4, 4096, 0)
}

func main() {
	m01()
	m02()
	m03()
	m04()
	m05()
	m06()
	m07()
	m08()
	m09()
	m10()
	m11()
	m12()
	m13()
	m14()
	m15()
	m16()
	m17()
	m18()
	m19()
	m20()
	fmt.Printf("\n%d/%d OK\n", total-failed, total)
	if failed > 0 {
		os.Exit(1)
	}
}

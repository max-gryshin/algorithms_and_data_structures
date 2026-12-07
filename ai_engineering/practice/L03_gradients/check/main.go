// Command check пересчитывает числовые ответы и контрольные точки из solutions.md к L03
// независимо от решений и сравнивает их с записанными там числами.
//
// Запуск из корня репозитория: go run ./ai_engineering/practice/L03_gradients/check
package main

import (
	"fmt"
	"math"
	"os"
)

var total, failed int

// check сравнивает вычисленное значение got с числом want из solutions.md с допуском tol.
func check(id string, got, want, tol float64) {
	total++
	if math.IsNaN(got) || math.Abs(got-want) > tol {
		failed++
		fmt.Printf("FAIL %s got=%.10g want=%.10g\n", id, got, want)
		return
	}
	fmt.Printf("OK   %s\n", id)
}

func sigmoid(x float64) float64 { return 1 / (1 + math.Exp(-x)) }

func softmax(z []float64) []float64 {
	m := z[0]
	for _, v := range z {
		m = math.Max(m, v)
	}
	p := make([]float64, len(z))
	s := 0.0
	for i, v := range z {
		p[i] = math.Exp(v - m)
		s += p[i]
	}
	for i := range p {
		p[i] /= s
	}
	return p
}

func logsumexp(z []float64) float64 {
	m := z[0]
	for _, v := range z {
		m = math.Max(m, v)
	}
	s := 0.0
	for _, v := range z {
		s += math.Exp(v - m)
	}
	return m + math.Log(s)
}

func matmul(a, b [][]float64) [][]float64 {
	n, k, p := len(a), len(b), len(b[0])
	c := make([][]float64, n)
	for i := range c {
		c[i] = make([]float64, p)
		for j := 0; j < p; j++ {
			for l := 0; l < k; l++ {
				c[i][j] += a[i][l] * b[l][j]
			}
		}
	}
	return c
}

func transpose(a [][]float64) [][]float64 {
	t := make([][]float64, len(a[0]))
	for j := range t {
		t[j] = make([]float64, len(a))
		for i := range a {
			t[j][i] = a[i][j]
		}
	}
	return t
}

func checkMat(id string, got, want [][]float64, tol float64) {
	for i := range want {
		for j := range want[i] {
			check(fmt.Sprintf("%s [%d][%d]", id, i+1, j+1), got[i][j], want[i][j], tol)
		}
	}
}

func checkVec(id string, got, want []float64, tol float64) {
	for i := range want {
		check(fmt.Sprintf("%s [%d]", id, i), got[i], want[i], tol)
	}
}

func central(f func(float64) float64, x, h float64) float64 { return (f(x+h) - f(x-h)) / (2 * h) }

func relErr(a, n float64) float64 {
	return math.Abs(a-n) / math.Max(math.Abs(a)+math.Abs(n), 1e-3)
}

// ---------- 2. Производная ----------

func sec2() {
	cube := func(x float64) float64 { return x * x * x }
	fwd := func(f func(float64) float64, x, h float64) float64 { return (f(x+h) - f(x)) / h }

	check("L03.2.1-1 h=1", fwd(cube, 1, 1), 7, 1e-9)
	check("L03.2.1-1 h=0.1", fwd(cube, 1, 0.1), 3.31, 1e-9)
	check("L03.2.1-1 h=0.01", fwd(cube, 1, 0.01), 3.0301, 1e-9)
	check("L03.2.1-1 central", central(cube, 1, 0.1), 3.01, 1e-9)
	check("L03.2.1-1 ratio", (fwd(cube, 1, 0.1)-3)/(central(cube, 1, 0.1)-3), 31, 1e-6)

	inv := func(x float64) float64 { return 1 / x }
	check("L03.2.1-2 f'(2)", -1/(2.0*2.0), -0.25, 1e-12)
	check("L03.2.1-2 h=0.5", fwd(inv, 2, 0.5), -0.2, 1e-12)

	est := 2 + 0.25*0.4
	check("L03.2.1-3 estimate", est, 2.1, 1e-12)
	check("L03.2.1-3 error", est-math.Sqrt(4.4), 0.0024, 1e-4)
	fpp := -1 / (4 * math.Pow(4, 1.5))
	check("L03.2.1-3 f''(4)", fpp, -0.03125, 1e-12)
	check("L03.2.1-3 correction", 0.5*fpp*0.16, -0.0025, 1e-12)

	s := sigmoid(math.Log(3))
	check("L03.2.2-1 sigma(ln3)", s, 0.75, 1e-12)
	check("L03.2.2-1 sigma'(ln3)", s*(1-s), 0.1875, 1e-12)
	th := math.Tanh(math.Log(2))
	check("L03.2.2-1 tanh(ln2)", th, 0.6, 1e-12)
	check("L03.2.2-1 tanh'(ln2)", 1-th*th, 0.64, 1e-12)
	check("L03.2.2-1 (ln x)'(0.25)", 1/0.25, 4, 1e-12)
	check("L03.2.2-1 (x^4)'(-0.5)", 4*math.Pow(-0.5, 3), -0.5, 1e-12)

	s6 := sigmoid(6)
	check("L03.2.2-2 sigma'(6)", s6*(1-s6), 0.0025, 1e-4)
	check("L03.2.2-2 ratio (given 0.9975)", 0.25/(0.9975*0.0025), 100, 0.5)
	check("L03.2.2-2 ratio exact", 0.25/(s6*(1-s6)), 101, 0.5)
	check("L03.2.2-2 sigma'(6) exact", s6*(1-s6), 0.00247, 1e-5)
	check("L03.2.2-2 0.25^4", math.Pow(0.25, 4), 0.00390625, 1e-12)

	// 2.3-1: центральные разности против ответов
	f1 := func(x float64) float64 { return (x*x + 1) * (3*x - 2) }
	check("L03.2.3-1 (1)", central(f1, 1, 1e-5), 8, 1e-6)
	f2 := func(x float64) float64 { return x * math.Log(x) }
	check("L03.2.3-1 (2)", central(f2, math.E, 1e-5), 2, 1e-6)
	f3 := func(x float64) float64 { return x / (x*x + 1) }
	check("L03.2.3-1 (3) x=2", central(f3, 2, 1e-5), -0.12, 1e-6)
	check("L03.2.3-1 (3) x=1", central(f3, 1, 1e-5), 0, 1e-6)

	check("L03.2.3-2 (1)", central(func(x float64) float64 { return math.Pow(2*x-1, 3) }, 1, 1e-5), 6, 1e-6)
	check("L03.2.3-2 (2)", central(func(x float64) float64 { return math.Exp(x * x) }, 1, 1e-5), 5.436, 1e-3)
	check("L03.2.3-2 (3)", central(func(x float64) float64 { return math.Log(x*x + 3) }, 1, 1e-5), 0.5, 1e-6)
	check("L03.2.3-2 (4) exact", central(func(x float64) float64 { return sigmoid(3*x - 2) }, 1, 1e-5), 0.590, 1e-3)
	check("L03.2.3-2 (4) with 0.731", 3*0.731*0.269, 0.590, 1e-3)

	check("L03.2.3-3 (1) exact", central(func(x float64) float64 { return math.Pow(math.Log(1+x*x), 3) }, 1, 1e-5), 1.441, 1e-3)
	check("L03.2.3-3 (1) with 0.693", 3*0.693*0.693*0.5*2, 1.4407, 1e-4)
	check("L03.2.3-3 (2) exact", central(func(x float64) float64 { return math.Tanh(sigmoid(2 * x)) }, 0, 1e-5), 0.393, 1e-3)
	check("L03.2.3-3 (2) with 0.462", (1-0.462*0.462)*0.25*2, 0.393278, 1e-6)
	check("L03.2.3-3 (3)", central(func(x float64) float64 { return math.Log(1 + math.Exp(2*x)) }, 0, 1e-5), 1, 1e-6)

	check("L03.2.3-4 sigma'(0)", central(sigmoid, 0, 1e-5), 0.25, 1e-8)
	check("L03.2.3-4 tanh'(ln2)", central(math.Tanh, math.Log(2), 1e-5), 0.64, 1e-8)

	sp := func(x float64) float64 { return math.Log(1 + math.Exp(2*x)) }
	check("L03.2.3-5 (1) central h=0.3", central(sp, 0, 0.3), 1, 1e-9)
	check("L03.2.3-5 (2) f(1.1)", f1(1.1), 2.873, 1e-9)
	check("L03.2.3-5 (2) f(0.9)", f1(0.9), 1.267, 1e-9)
	check("L03.2.3-5 (2) central", central(f1, 1, 0.1), 8.03, 1e-9)
}

// ---------- 3. Частные производные и градиент ----------

func partial(f func(x, y float64) float64, x, y float64) (float64, float64) {
	h := 1e-5
	return (f(x+h, y) - f(x-h, y)) / (2 * h), (f(x, y+h) - f(x, y-h)) / (2 * h)
}

func sec3() {
	gx, gy := partial(func(x, y float64) float64 { return x*x*x*y - 2*y*y }, 1, 2)
	check("L03.3.1-1 (1) df/dx", gx, 6, 1e-6)
	check("L03.3.1-1 (1) df/dy", gy, -7, 1e-6)
	gx, gy = partial(func(x, y float64) float64 { return math.Log(x*x + y) }, 1, 3)
	check("L03.3.1-1 (2) df/dx", gx, 0.5, 1e-6)
	check("L03.3.1-1 (2) df/dy", gy, 0.25, 1e-6)
	gx, gy = partial(func(x, y float64) float64 { return math.Exp(x * y) }, 0, 3)
	check("L03.3.1-1 (3) df/dx", gx, 3, 1e-6)
	check("L03.3.1-1 (3) df/dy", gy, 0, 1e-6)

	fxy := func(x, y float64) float64 { return x * y * y }
	gx, gy = partial(fxy, 2, 1)
	check("L03.3.1-2 df/dx", gx, 1, 1e-6)
	check("L03.3.1-2 df/dy", gy, 4, 1e-6)
	check("L03.3.1-2 linear", fxy(2, 1)+gy*0.5, 4, 1e-6)
	check("L03.3.1-2 exact", fxy(2, 1.5), 4.5, 1e-12)
	gx, gy = partial(fxy, 0, 1)
	check("L03.3.1-2 (0,1) df/dx", gx, 1, 1e-6)
	check("L03.3.1-2 (0,1) df/dy", gy, 0, 1e-6)

	f3 := func(x, y, z float64) float64 { return x*x*y + y*z*z*z - 2*x*z }
	h := 1e-5
	g := []float64{
		(f3(1+h, 2, -1) - f3(1-h, 2, -1)) / (2 * h),
		(f3(1, 2+h, -1) - f3(1, 2-h, -1)) / (2 * h),
		(f3(1, 2, -1+h) - f3(1, 2, -1-h)) / (2 * h),
	}
	checkVec("L03.3.2-1 grad", g, []float64{6, 0, 4}, 1e-6)
	n := math.Sqrt(g[0]*g[0] + g[1]*g[1] + g[2]*g[2])
	check("L03.3.2-1 norm", n, 7.211, 1e-3)
	check("L03.3.2-1 u_x", -g[0]/n, -0.832, 1e-3)
	check("L03.3.2-1 u_z", -g[2]/n, -0.555, 1e-3)
	check("L03.3.2-1 change", f3(1-0.01*g[0]/n, 2, -1-0.01*g[2]/n)-f3(1, 2, -1), -0.0721, 1e-3)

	q := func(x, y float64) float64 { return 3*x*x + 2*y*y }
	check("L03.3.2-2 f", q(1, 2), 11, 1e-12)
	gx, gy = partial(q, 1, 2)
	check("L03.3.2-2 df/dx", gx, 6, 1e-6)
	check("L03.3.2-2 df/dy", gy, 8, 1e-6)
	check("L03.3.2-2 norm", math.Hypot(gx, gy), 10, 1e-6)
	check("L03.3.2-2 rate (1,0)", gx, 6, 1e-6)
	check("L03.3.2-2 rate diag", (gx+gy)/math.Sqrt2, 9.90, 1e-2)
	check("L03.3.2-2 cos diag", (gx+gy)/math.Sqrt2/10, 0.990, 1e-3)
	check("L03.3.2-2 rate (0.8,-0.6)", 0.8*gx-0.6*gy, 0, 1e-6)
	check("L03.3.2-2 level slope", -6*1.0/(4*2.0), -0.75, 1e-12)

	// 3.3-1: GD на x² + 3y²
	x, y := 2.0, 1.0
	f := func(x, y float64) float64 { return x*x + 3*y*y }
	check("L03.3.3-1 f0", f(x, y), 7, 1e-12)
	check("L03.3.3-1 len0", 0.1*math.Hypot(2*x, 6*y), 0.7211, 1e-4)
	x, y = x-0.1*2*x, y-0.1*6*y
	check("L03.3.3-1 x1", x, 1.6, 1e-12)
	check("L03.3.3-1 y1", y, 0.4, 1e-12)
	check("L03.3.3-1 f1", f(x, y), 3.04, 1e-12)
	check("L03.3.3-1 len1", 0.1*math.Hypot(2*x, 6*y), 0.4, 1e-12)
	x, y = x-0.1*2*x, y-0.1*6*y
	check("L03.3.3-1 x2", x, 1.28, 1e-12)
	check("L03.3.3-1 y2", y, 0.16, 1e-12)
	check("L03.3.3-1 f2", f(x, y), 1.7152, 1e-12)

	y = 1.0
	y *= 1 - 6*0.4
	check("L03.3.3-2 y1 eta=0.4", y, -1.4, 1e-12)
	y *= 1 - 6*0.4
	check("L03.3.3-2 y2 eta=0.4", y, 1.96, 1e-12)
	check("L03.3.3-2 eta max ravine", 2.0/50, 0.04, 1e-12)
	// честный счёт шагов: множитель 0.92, пока x > 0.01
	k, xv := 0, 1.0
	for xv > 0.01 {
		xv *= 0.92
		k++
	}
	check("L03.3.3-2 steps", float64(k), 56, 0)
	check("L03.3.3-2 steps formula", 4.605/0.0834, 55.2, 0.05)
}

// ---------- 4. Вычислительный граф ----------

func sec4() {
	// 4.1-1 и 4.2-2
	x1, x2, w1, w2, b, y := 1.0, -1.0, 2.0, 1.0, -1.0, 1.0
	neuron := func(w1, w2 float64) float64 {
		r := sigmoid(w1*x1+w2*x2+b) - y
		return r * r
	}
	u1, u2 := w1*x1, w2*x2
	s := u1 + u2
	z := s + b
	a := sigmoid(z)
	r := a - y
	L := r * r
	checkVec("L03.4.1-1 forward", []float64{u1, u2, s, z, a, r, L}, []float64{2, -1, 1, 0, 0.5, -0.5, 0.25}, 1e-12)

	dr := 2 * r
	da := dr
	dz := da * a * (1 - a)
	got := []float64{dr, da, dz, dz, dz, dz, dz, dz * x1, dz * x2, dz * w1, dz * w2}
	want := []float64{-1, -1, -0.25, -0.25, -0.25, -0.25, -0.25, -0.25, 0.25, -0.5, -0.25}
	checkVec("L03.4.2-2 backward r,a,z,b,s,u1,u2,w1,w2,x1,x2", got, want, 1e-12)
	h := 1e-6
	check("L03.4.2-2 numeric dL/dw2", (neuron(w1, w2+h)-neuron(w1, w2-h))/(2*h), 0.25, 1e-8)
	check("L03.4.2-2 sigma(-0.1)", sigmoid(-0.1), 0.4750, 1e-4)
	check("L03.4.2-2 L(w2=1.1)", neuron(w1, 1.1), 0.2756, 1e-4)

	// 4.2-1 и 4.2-3
	g := func(a, b, c, d float64) float64 { return (a + b*c) * d }
	check("L03.4.2-1 L", g(1, -2, 3, -4), 20, 1e-12)
	num := func(i int) float64 {
		v := []float64{1, -2, 3, -4}
		p, m := append([]float64{}, v...), append([]float64{}, v...)
		p[i] += h
		m[i] -= h
		return (g(p[0], p[1], p[2], p[3]) - g(m[0], m[1], m[2], m[3])) / (2 * h)
	}
	checkVec("L03.4.2-1 grads a,b,c,d", []float64{num(0), num(1), num(2), num(3)}, []float64{-4, -12, 8, -5}, 1e-6)
	check("L03.4.2-1 L(b=-1.99)", g(1, -1.99, 3, -4), 19.88, 1e-9)
	check("L03.4.2-3 L(c=3.01)", g(1, -2, 3.01, -4), 20.08, 1e-9)

	// 4.3-1
	f := func(a, b, c float64) float64 { return (a + b) * (b - c) }
	check("L03.4.3-1 L", f(2, 3, 1), 10, 1e-12)
	check("L03.4.3-1 dL/da", (f(2+h, 3, 1)-f(2-h, 3, 1))/(2*h), 2, 1e-6)
	check("L03.4.3-1 dL/db", (f(2, 3+h, 1)-f(2, 3-h, 1))/(2*h), 7, 1e-6)
	check("L03.4.3-1 dL/dc", (f(2, 3, 1+h)-f(2, 3, 1-h))/(2*h), -5, 1e-6)

	// 4.3-2: сумма трёх путей
	xv := 2.0
	q := xv * xv
	direct := q
	viaQ := xv * (xv + xv)
	check("L03.4.3-2 dy/dq", xv, 2, 0)
	check("L03.4.3-2 dy/dx", direct+viaQ, 12, 1e-12)
	check("L03.4.3-2 3x^2", 3*xv*xv, 12, 1e-12)

	// 4.4
	check("L03.4.4-1 FLOP", 6*1e9*2e10, 1.2e20, 1e8)
	check("L03.4.4-1 hours", 6*1e9*2e10/1e15/3600, 33.3, 0.05)
	n, k, p := 2.0, 3.0, 4.0
	check("L03.4.4-2 forward", 2*n*k*p, 48, 0)
	check("L03.4.4-2 backward", 2*n*p*k+2*k*n*p, 96, 0)
	check("L03.4.4-2 total", 2*n*k*p*3, 144, 0)

	sec45()
}

// node — минимальный скалярный autograd, чтобы воспроизвести баги из 4.5.
type node struct {
	data, grad float64
	op         string
	prev       []*node
}

func topo(root *node, useSeen bool) []*node {
	var order []*node
	seen := map[*node]bool{}
	var visit func(n *node)
	visit = func(n *node) {
		if useSeen {
			if seen[n] {
				return
			}
			seen[n] = true
		}
		for _, c := range n.prev {
			visit(c)
		}
		order = append(order, n)
	}
	visit(root)
	return order
}

func backward(root *node, useSeen, assign bool) {
	order := topo(root, useSeen)
	root.grad = 1
	for i := len(order) - 1; i >= 0; i-- {
		n := order[i]
		switch n.op {
		case "+":
			for _, c := range n.prev {
				c.grad += n.grad
			}
		case "*":
			a, b := n.prev[0], n.prev[1]
			if assign {
				a.grad = b.data * n.grad
				b.grad = a.data * n.grad
			} else {
				a.grad += b.data * n.grad
				b.grad += a.data * n.grad
			}
		}
	}
}

func build() (*node, *node) {
	x := &node{data: 2}
	one := &node{data: 1}
	q := &node{data: 3, op: "+", prev: []*node{x, one}}
	L := &node{data: 9, op: "*", prev: []*node{q, q}}
	return x, L
}

func sec45() {
	x, L := build()
	backward(L, true, false)
	check("L03.4.5-1 (1) correct", x.grad, 6, 0)
	x, L = build()
	backward(L, false, false)
	check("L03.4.5-1 (2) no seen", x.grad, 12, 0)
	x, L = build()
	backward(L, true, true)
	check("L03.4.5-1 (3) = instead of +=", x.grad, 3, 0)
	x, L = build()
	backward(L, true, false)
	L.grad, L.prev[0].grad = 0, 0 // Var.Backward обнуляет только промежуточные узлы
	backward(L, true, false)
	check("L03.4.5-1 (4) two Backward", x.grad, 12, 0)
}

// ---------- 5. Матричные операции ----------

func sec5() {
	X := [][]float64{{1, 0}, {2, 1}}
	W := [][]float64{{1, -1}, {2, 0}}
	Z := matmul(X, W)
	checkMat("L03.5.1-1 Z", Z, [][]float64{{1, -1}, {4, -2}}, 1e-12)
	check("L03.5.1-1 L", Z[0][0]+2*Z[1][1], -3, 1e-12)
	G := [][]float64{{1, 0}, {0, 2}}
	dX := matmul(G, transpose(W))
	dW := matmul(transpose(X), G)
	// независимая проверка конечными разностями
	lossXW := func(X, W [][]float64) float64 {
		z := matmul(X, W)
		return z[0][0] + 2*z[1][1]
	}
	numGrad := func(M [][]float64, i, j int, f func() float64) float64 {
		old := M[i][j]
		M[i][j] = old + 1e-6
		p := f()
		M[i][j] = old - 1e-6
		m := f()
		M[i][j] = old
		return (p - m) / 2e-6
	}
	ndX := [][]float64{{0, 0}, {0, 0}}
	ndW := [][]float64{{0, 0}, {0, 0}}
	for i := 0; i < 2; i++ {
		for j := 0; j < 2; j++ {
			ndX[i][j] = numGrad(X, i, j, func() float64 { return lossXW(X, W) })
			ndW[i][j] = numGrad(W, i, j, func() float64 { return lossXW(X, W) })
		}
	}
	checkMat("L03.5.1-1 dX formula", dX, [][]float64{{1, 2}, {-2, 0}}, 1e-12)
	checkMat("L03.5.1-1 dX numeric", ndX, [][]float64{{1, 2}, {-2, 0}}, 1e-6)
	checkMat("L03.5.1-1 dW formula", dW, [][]float64{{1, 4}, {0, 2}}, 1e-12)
	checkMat("L03.5.1-1 dW numeric", ndW, [][]float64{{1, 4}, {0, 2}}, 1e-6)

	sum := [][]float64{{0, 0}, {0, 0}}
	for i := 0; i < 2; i++ {
		for l := 0; l < 2; l++ {
			for j := 0; j < 2; j++ {
				sum[l][j] += X[i][l] * G[i][j]
			}
		}
	}
	checkMat("L03.5.1-2 sum of outer products", sum, [][]float64{{1, 4}, {0, 2}}, 1e-12)
	db := []float64{G[0][0] + G[1][0], G[0][1] + G[1][1]}
	checkVec("L03.5.1-2 db", db, []float64{1, 2}, 1e-12)

	// 5.2
	z := []float64{math.Log(2), 0, math.Log(5)}
	p := softmax(z)
	checkVec("L03.5.2-1 p", p, []float64{0.25, 0.125, 0.625}, 1e-12)
	L1 := -math.Log(p[0])
	check("L03.5.2-1 L", L1, 1.386, 1e-3)
	check("L03.5.2-1 lnS - z_t", logsumexp(z)-z[0], 1.386, 1e-3)
	checkVec("L03.5.2-1 p - y", []float64{p[0] - 1, p[1], p[2]}, []float64{-0.75, 0.125, 0.625}, 1e-12)
	check("L03.5.2-1 sum", p[0]-1+p[1]+p[2], 0, 1e-12)
	ps := softmax([]float64{z[0] + 1, z[1] + 1, z[2] + 1})
	checkVec("L03.5.2-1 shift", ps, p, 1e-12)

	p2 := softmax([]float64{0, 0, 0})
	L2 := -math.Log(p2[2])
	check("L03.5.2-2 L", (L1+L2)/2, 1.2425, 1e-3)
	check("L03.5.2-2 L with given logs", (1.386+1.099)/2, 1.2425, 1e-9)
	Gm := [][]float64{{(p[0] - 1) / 2, p[1] / 2, p[2] / 2}, {p2[0] / 2, p2[1] / 2, (p2[2] - 1) / 2}}
	checkMat("L03.5.2-2 G", Gm, [][]float64{{-0.375, 0.0625, 0.3125}, {0.1667, 0.1667, -0.3333}}, 1e-4)

	zb := []float64{800, 798, 0}
	naive := math.Exp(zb[1]) / (math.Exp(zb[0]) + math.Exp(zb[1]) + math.Exp(zb[2]))
	check("L03.5.2-4 naive is NaN", boolf(math.IsNaN(naive)), 1, 0)
	check("L03.5.2-4 lnS", logsumexp(zb), 800.127, 1e-3)
	check("L03.5.2-4 L", logsumexp(zb)-zb[1], 2.127, 1e-3)

	// 5.3
	pa := softmax([]float64{0, math.Log(3)})
	checkVec("L03.5.3-1 (1) p", pa, []float64{0.25, 0.75}, 1e-12)
	checkMat("L03.5.3-1 (1) J", jac(pa), [][]float64{{0.1875, -0.1875}, {-0.1875, 0.1875}}, 1e-12)
	pb := softmax([]float64{math.Log(2), 0, 0})
	checkVec("L03.5.3-1 (2) p", pb, []float64{0.5, 0.25, 0.25}, 1e-12)
	Jb := jac(pb)
	checkMat("L03.5.3-1 (2) J", Jb, [][]float64{{0.25, -0.125, -0.125}, {-0.125, 0.1875, -0.0625}, {-0.125, -0.0625, 0.1875}}, 1e-12)
	// численный якобиан
	for j := 0; j < 3; j++ {
		zp := []float64{math.Log(2), 0, 0}
		zm := []float64{math.Log(2), 0, 0}
		zp[j] += 1e-6
		zm[j] -= 1e-6
		sp, sm := softmax(zp), softmax(zm)
		for i := 0; i < 3; i++ {
			check(fmt.Sprintf("L03.5.3-1 (2) J numeric [%d][%d]", i, j), (sp[i]-sm[i])/2e-6, Jb[i][j], 1e-8)
		}
	}
	for i := 0; i < 3; i++ {
		check(fmt.Sprintf("L03.5.3-1 (3) row sum %d", i), Jb[i][0]+Jb[i][1]+Jb[i][2], 0, 1e-12)
	}

	gv := []float64{2, 0, 1}
	check("L03.5.3-2 (1) <g,p>", dot(gv, pb), 1.25, 1e-12)
	checkVec("L03.5.3-2 (1) formula", softBack(pb, gv), []float64{0.375, -0.3125, -0.0625}, 1e-12)
	jg := make([]float64, 3)
	for j := 0; j < 3; j++ {
		for i := 0; i < 3; i++ {
			jg[j] += gv[i] * Jb[i][j]
		}
	}
	checkVec("L03.5.3-2 (1) J^T g", jg, []float64{0.375, -0.3125, -0.0625}, 1e-12)
	gce := []float64{0, -1 / pb[1], 0}
	check("L03.5.3-2 (2) <g,p>", dot(gce, pb), -1, 1e-12)
	checkVec("L03.5.3-2 (2) formula", softBack(pb, gce), []float64{0.5, -0.75, 0.25}, 1e-12)

	// 5.4
	cube := func(t float64) float64 { return t * t * t }
	c := central(cube, 2, 0.1)
	fw := (cube(2.1) - cube(2)) / 0.1
	check("L03.5.4-1 central", c, 12.01, 1e-9)
	check("L03.5.4-1 forward", fw, 12.61, 1e-9)
	check("L03.5.4-1 rel central", relErr(12, c), 4.2e-4, 1e-5)
	check("L03.5.4-1 rel forward", relErr(12, fw), 0.0248, 1e-4)
	check("L03.5.4-1 (a)", relErr(0, 2e-5), 0.02, 1e-12)
	check("L03.5.4-1 (b)", relErr(1.5, -1.5), 1, 1e-12)
	check("L03.5.4-1 (c)", relErr(0.5, 0.25), 0.333, 1e-3)

	check("L03.5.4-2 truncation eps=0.1", central(cube, 1, 0.1)-3, 0.01, 1e-12)
	check("L03.5.4-2 truncation eps=0.01", central(cube, 1, 0.01)-3, 1e-4, 1e-10)
	u := 1e-7
	tot := func(e float64) float64 { return e*e + u/e }
	check("L03.5.4-2 total 1e-1", tot(1e-1), 0.010001, 1e-12)
	check("L03.5.4-2 total 1e-3", tot(1e-3), 1.01e-4, 1e-12)
	check("L03.5.4-2 total 1e-5", tot(1e-5), 0.0100000001, 1e-12)
	// минимум перебором по сетке
	best, bestE := math.Inf(1), 0.0
	for e := 1e-4; e < 1e-1; e *= 1.0001 {
		if tot(e) < best {
			best, bestE = tot(e), e
		}
	}
	check("L03.5.4-2 eps opt", bestE, 3.68e-3, 1e-5)
	check("L03.5.4-2 err at opt", best, 4.07e-5, 1e-7)
}

func boolf(b bool) float64 {
	if b {
		return 1
	}
	return 0
}

func dot(a, b []float64) float64 {
	s := 0.0
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}

func jac(p []float64) [][]float64 {
	J := make([][]float64, len(p))
	for i := range p {
		J[i] = make([]float64, len(p))
		for j := range p {
			d := 0.0
			if i == j {
				d = 1
			}
			J[i][j] = p[i] * (d - p[j])
		}
	}
	return J
}

func softBack(p, g []float64) []float64 {
	gp := dot(g, p)
	out := make([]float64, len(p))
	for j := range p {
		out[j] = p[j] * (g[j] - gp)
	}
	return out
}

// ---------- 6. Оптимизаторы ----------

// fp — производная f(w) = 2(w − 1)².
func fp(w float64) float64 { return 4 * (w - 1) }
func fv(w float64) float64 { return 2 * (w - 1) * (w - 1) }

type adam struct {
	b1, b2, eps, m, v float64
	t                 int
}

// step возвращает Δw = −η·m̂/(√v̂ + ε) без затухания.
func (a *adam) step(g, eta float64) float64 {
	a.t++
	a.m = a.b1*a.m + (1-a.b1)*g
	a.v = a.b2*a.v + (1-a.b2)*g*g
	mh := a.m / (1 - math.Pow(a.b1, float64(a.t)))
	vh := a.v / (1 - math.Pow(a.b2, float64(a.t)))
	return -eta * mh / (math.Sqrt(vh) + a.eps)
}

func sec6() {
	// 6.1-1
	w := 3.0
	wantW := []float64{2.2, 1.72, 1.432}
	wantF := []float64{2.88, 1.0368, 0.373248}
	for i := 0; i < 3; i++ {
		w -= 0.1 * fp(w)
		check(fmt.Sprintf("L03.6.1-1 w%d", i+1), w, wantW[i], 1e-12)
		check(fmt.Sprintf("L03.6.1-1 f%d", i+1), fv(w), wantF[i], 1e-12)
	}
	check("L03.6.1-1 tangent", 8-0.1*64, 1.6, 1e-12)
	check("L03.6.1-1 curvature", 0.5*4*0.8*0.8, 1.28, 1e-12)

	// 6.1-2
	w = 3
	w -= 0.25 * fp(w)
	check("L03.6.1-2 eta=0.25", w, 1, 1e-12)
	w = 3
	w -= 0.5 * fp(w)
	check("L03.6.1-2 eta=0.5 w1", w, -1, 1e-12)
	w -= 0.5 * fp(w)
	check("L03.6.1-2 eta=0.5 w2", w, 3, 1e-12)
	w = 3
	w -= 0.6 * fp(w)
	check("L03.6.1-2 eta=0.6 w1", w, -1.8, 1e-12)
	w -= 0.6 * fp(w)
	check("L03.6.1-2 eta=0.6 w2", w, 4.92, 1e-12)

	// 6.1-3
	check("L03.6.1-3 exact formula", fv(3-0.1*fp(3)), 8-0.1*(1-2*0.1)*64, 1e-12)
	check("L03.6.1-3 value", 8-0.1*(1-2*0.1)*64, 2.88, 1e-12)

	// 6.2
	ys := []float64{0, 2, 4, 10}
	gi := func(w, y float64) float64 { return 2 * (w - y) }
	full := 0.0
	for _, y := range ys {
		full += gi(1, y)
	}
	full /= 4
	check("L03.6.2-1 full", full, -6, 1e-12)
	bg := func(a, b float64) float64 { return (gi(1, a) + gi(1, b)) / 2 }
	checkVec("L03.6.2-1 batches {0,2},{4,10},{0,4},{2,10}", []float64{bg(0, 2), bg(4, 10), bg(0, 4), bg(2, 10)}, []float64{0, -12, -2, -10}, 1e-12)
	check("L03.6.2-1 SGD {0,2}", 1-0.1*bg(0, 2), 1, 1e-12)
	check("L03.6.2-1 SGD {4,10}", 1-0.1*bg(4, 10), 2.2, 1e-12)
	check("L03.6.2-1 GD", 1-0.1*full, 1.6, 1e-12)
	vr := 0.0
	for _, y := range ys {
		d := gi(1, y) - full
		vr += d * d
	}
	vr /= 4
	sd := math.Sqrt(vr)
	check("L03.6.2-1 var", vr, 56, 1e-12)
	check("L03.6.2-1 sigma", sd, 7.483, 1e-3)
	check("L03.6.2-1 B=4", sd/2, 3.742, 1e-3)
	check("L03.6.2-1 B=16", sd/4, 1.871, 1e-3)
	s, cnt := 0.0, 0
	for i := 0; i < 4; i++ {
		for j := i + 1; j < 4; j++ {
			s += bg(ys[i], ys[j])
			cnt++
		}
	}
	check("L03.6.2-2 sum over 6 batches", s, -36, 1e-12)
	check("L03.6.2-2 mean", s/float64(cnt), -6, 1e-12)

	// 6.3-1
	w, v := 3.0, 0.0
	wantMW := []float64{2.2, 1.0, -0.08, -0.62}
	wantV := []float64{8, 12, 10.8, 5.4}
	for i := 0; i < 4; i++ {
		v = 0.9*v + fp(w)
		w -= 0.1 * v
		check(fmt.Sprintf("L03.6.3-1 v%d", i+1), v, wantV[i], 1e-12)
		check(fmt.Sprintf("L03.6.3-1 w%d", i+1), w, wantMW[i], 1e-12)
	}
	w = 1.432
	w -= 0.1 * fp(w)
	check("L03.6.3-1 GD w4", w, 1.2592, 1e-12)

	// 6.3-2
	v = 0
	wc := []float64{1, 1.9, 2.71, 3.439}
	for i := 0; i < 4; i++ {
		v = 0.9*v + 1
		check(fmt.Sprintf("L03.6.3-2 const v%d", i+1), v, wc[i], 1e-12)
	}
	v = 0
	wa := []float64{1, -0.1, 0.91, -0.181}
	for i := 0; i < 4; i++ {
		g := 1.0
		if i%2 == 1 {
			g = -1
		}
		v = 0.9*v + g
		check(fmt.Sprintf("L03.6.3-2 alt v%d", i+1), v, wa[i], 1e-12)
	}
	check("L03.6.3-2 alt amplitude", 1/1.9, 0.526, 1e-3)

	// 6.4-1
	w, sv := 3.0, 0.0
	g := fp(w)
	sv = 0.9*sv + 0.1*g*g
	check("L03.6.4-1 s1", sv, 6.4, 1e-12)
	check("L03.6.4-1 step1", 0.1*g/math.Sqrt(sv), 0.3162, 1e-4)
	w -= 0.1 * g / math.Sqrt(sv)
	check("L03.6.4-1 w1", w, 2.6838, 1e-4)
	g = fp(w)
	check("L03.6.4-1 g2", g, 6.7351, 1e-4)
	sv = 0.9*sv + 0.1*g*g
	check("L03.6.4-1 s2", sv, 10.296, 1e-3)
	check("L03.6.4-1 step2", 0.1*g/math.Sqrt(sv), 0.2099, 1e-4)
	w -= 0.1 * g / math.Sqrt(sv)
	check("L03.6.4-1 w2", w, 2.4739, 1e-4)

	// 6.4-2
	for _, gg := range []float64{100, 0.01} {
		s1 := 0.1 * gg * gg
		check(fmt.Sprintf("L03.6.4-2 RMSProp step1 g=%g", gg), 0.01*gg/math.Sqrt(s1), 0.0316, 1e-4)
		st := 0.0
		for i := 0; i < 2000; i++ {
			st = 0.9*st + 0.1*gg*gg
		}
		check(fmt.Sprintf("L03.6.4-2 RMSProp step inf g=%g", gg), 0.01*gg/math.Sqrt(st), 0.01, 1e-9)
	}

	// 6.5-1
	a := &adam{b1: 0.9, b2: 0.999}
	w = 3
	d := a.step(fp(w), 0.1)
	check("L03.6.5-1 m1", a.m, 0.8, 1e-12)
	check("L03.6.5-1 v1", a.v, 0.064, 1e-12)
	check("L03.6.5-1 step1", d, -0.1, 1e-12)
	w += d
	check("L03.6.5-1 w1", w, 2.9, 1e-12)
	g = fp(w)
	check("L03.6.5-1 g2", g, 7.6, 1e-12)
	d = a.step(g, 0.1)
	check("L03.6.5-1 m2", a.m, 1.48, 1e-12)
	check("L03.6.5-1 v2", a.v, 0.121696, 1e-12)
	check("L03.6.5-1 mhat2", a.m/0.19, 7.7895, 1e-4)
	check("L03.6.5-1 vhat2", a.v/(1-0.999*0.999), 60.878, 1e-3)
	check("L03.6.5-1 step2", -d, 0.09983, 1e-5)
	w += d
	check("L03.6.5-1 w2", w, 2.80017, 1e-5)
	check("L03.6.5-1 no correction", 0.1*0.8/math.Sqrt(0.064), 0.316, 1e-3)

	// 6.5-2
	for _, c := range []struct{ g, want float64 }{{-300, 0.1}, {0.003, -0.1}, {1e-8, -0.05}} {
		a := &adam{b1: 0.9, b2: 0.999, eps: 1e-8}
		check(fmt.Sprintf("L03.6.5-2 g=%g", c.g), a.step(c.g, 0.1), c.want, 1e-6)
	}

	// 6.5-3
	a = &adam{b1: 0.9, b2: 0.999}
	a.step(2, 0.1)
	check("L03.6.5-3 (1) step", -a.step(2, 0.1), 0.1, 1e-12)
	a = &adam{b1: 0.9, b2: 0.999}
	a.step(2, 0.1)
	d = a.step(-2, 0.1)
	check("L03.6.5-3 (2) step", d, 0.00526, 1e-5)
	check("L03.6.5-3 (2) ratio", 0.1/d, 19, 1e-6)
	check("L03.6.5-3 (3) GB", 13e9*16/1e9, 208, 1e-9)

	// 6.6-1
	adamw := func(w, g, eta, lambda float64, decoupled bool) float64 {
		a := &adam{b1: 0.9, b2: 0.999, eps: 1e-8}
		if decoupled {
			return w - eta*lambda*w + a.step(g, eta)
		}
		return w + a.step(g+lambda*w, eta)
	}
	check("L03.6.6-1 AdamW active", adamw(2, 0.5, 0.01, 0.1, true), 1.988, 1e-8)
	check("L03.6.6-1 AdamW rare", adamw(2, 0, 0.01, 0.1, true), 1.998, 1e-8)
	check("L03.6.6-1 L2 active", adamw(2, 0.5, 0.01, 0.1, false), 1.99, 1e-8)
	check("L03.6.6-1 L2 rare", adamw(2, 0, 0.01, 0.1, false), 1.99, 1e-8)
	check("L03.6.6-1 shrink", math.Pow(1-5e-5, 1e4), 0.607, 1e-3)

	// 6.7-1
	lr := func(t float64) float64 {
		const mx, mn, W, T = 6e-4, 6e-5, 200.0, 2200.0
		if t < W {
			return mx * (t + 1) / W
		}
		return mn + 0.5*(mx-mn)*(1+math.Cos(math.Pi*(t-W)/(T-W)))
	}
	ts := []float64{0, 49, 199, 700, 1200, 1700, 2200}
	wl := []float64{3e-6, 1.5e-4, 6e-4, 5.209e-4, 3.3e-4, 1.391e-4, 6e-5}
	for i, t := range ts {
		check(fmt.Sprintf("L03.6.7-1 t=%g", t), lr(t), wl[i], 1e-7)
	}
	check("L03.6.7-2 eta(W)", lr(200), 6e-4, 1e-15)

	// 6.8-1
	A := []float64{2, -1, 2}
	B := []float64{3, 3, -3, 0}
	nn := math.Sqrt(dot(A, A) + dot(B, B))
	check("L03.6.8-1 norm", nn, 6, 1e-12)
	coef := 1.5 / nn
	check("L03.6.8-1 coef", coef, 0.25, 1e-12)
	checkVec("L03.6.8-1 A", []float64{A[0] * coef, A[1] * coef, A[2] * coef}, []float64{0.5, -0.25, 0.5}, 1e-12)
	checkVec("L03.6.8-1 B", []float64{B[0] * coef, B[1] * coef, B[2] * coef, B[3] * coef}, []float64{0.75, 0.75, -0.75, 0}, 1e-12)
	check("L03.6.8-1 per-tensor A", 1.5/math.Sqrt(dot(A, A)), 0.5, 1e-12)
	check("L03.6.8-1 per-tensor B", 1.5/math.Sqrt(dot(B, B)), 0.289, 1e-3)
	check("L03.6.8-1 per-tensor total", math.Sqrt(1.5*1.5*2), 2.12, 1e-2)
	check("L03.6.8-1 small", math.Hypot(0.3, 0.4), 0.5, 1e-12)

	// 6.8-2: стационарный режим, bias correction ≈ 1
	for _, c := range []struct {
		b2, wantSpike, wantK float64
		wantCount, wantLast  int
	}{{0.999, 3.287, 1203, 1177, 1203}, {0.95, 0.487, 99.7, 100, 99}} {
		m, v := 1.0, 1.0
		count, last := 0, -1
		var first float64
		for k := 0; k < 20000; k++ {
			g := 1.0
			if k == 0 {
				g = 100
			}
			m = 0.9*m + 0.1*g
			v = c.b2*v + (1-c.b2)*g*g
			st := m / math.Sqrt(v)
			if k == 0 {
				first = st
			}
			if st < 0.5 {
				count++
				last = k
			}
		}
		check(fmt.Sprintf("L03.6.8-2 b2=%g spike step", c.b2), first, c.wantSpike, 1e-3)
		vs := c.b2 + (1-c.b2)*1e4
		check(fmt.Sprintf("L03.6.8-2 b2=%g k formula", c.b2), math.Log((vs-1)/3)/-math.Log(c.b2), c.wantK, 0.5)
		check(fmt.Sprintf("L03.6.8-2 b2=%g count", c.b2), float64(count), float64(c.wantCount), 0)
		check(fmt.Sprintf("L03.6.8-2 b2=%g last", c.b2), float64(last), float64(c.wantLast), 0)
	}
}

// ---------- 7. Один шаг обучения ----------

func sec7() {
	x := [][]float64{{1, 2}}
	W := [][]float64{{2, 0, -2}, {-1, 0, 1}}
	z := matmul(x, W)[0]
	checkVec("L03.7-1 z", z, []float64{0, 0, 0}, 1e-12)
	p := softmax(z)
	L := logsumexp(z) - z[0]
	check("L03.7-1 L", L, 1.099, 1e-3)
	G := [][]float64{{p[0] - 1, p[1], p[2]}}
	checkVec("L03.7-1 G", G[0], []float64{-2.0 / 3, 1.0 / 3, 1.0 / 3}, 1e-12)
	dW := matmul(transpose(x), G)
	checkMat("L03.7-1 dW", dW, [][]float64{{-2.0 / 3, 1.0 / 3, 1.0 / 3}, {-4.0 / 3, 2.0 / 3, 2.0 / 3}}, 1e-12)
	dx := matmul(G, transpose(W))[0]
	checkVec("L03.7-1 dx", dx, []float64{-2, 1}, 1e-12)
	// численная проверка dW
	loss := func(W [][]float64) float64 {
		z := matmul(x, W)[0]
		return logsumexp(z) - z[0]
	}
	for i := 0; i < 2; i++ {
		for j := 0; j < 3; j++ {
			old := W[i][j]
			W[i][j] = old + 1e-6
			lp := loss(W)
			W[i][j] = old - 1e-6
			lm := loss(W)
			W[i][j] = old
			check(fmt.Sprintf("L03.7-1 dW numeric [%d][%d]", i+1, j+1), (lp-lm)/2e-6, dW[i][j], 1e-8)
		}
	}

	// 7-2: clip → AdamW
	ss := 0.0
	for _, r := range dW {
		ss += dot(r, r)
	}
	norm := math.Sqrt(ss)
	check("L03.7-2 norm", norm, 1.826, 1e-3)
	coef := 1 / norm
	check("L03.7-2 coef", coef, 0.5477, 1e-4)
	clipped := [][]float64{make([]float64, 3), make([]float64, 3)}
	for i := range dW {
		for j := range dW[i] {
			clipped[i][j] = dW[i][j] * coef
		}
	}
	checkMat("L03.7-2 clipped", clipped, [][]float64{{-0.3651, 0.1826, 0.1826}, {-0.7303, 0.3651, 0.3651}}, 1e-4)
	newW := [][]float64{make([]float64, 3), make([]float64, 3)}
	for i := range W {
		for j := range W[i] {
			a := &adam{b1: 0.9, b2: 0.999}
			newW[i][j] = W[i][j] - 0.1*0.1*W[i][j] + a.step(clipped[i][j], 0.1)
		}
	}
	checkMat("L03.7-2 new W", newW, [][]float64{{2.08, -0.1, -2.08}, {-0.89, -0.1, 0.89}}, 1e-12)
	z2 := matmul(x, newW)[0]
	checkVec("L03.7-2 new z", z2, []float64{0.3, -0.3, -0.3}, 1e-12)
	check("L03.7-2 p0", softmax(z2)[0], 0.4767, 1e-4)
	check("L03.7-2 L", logsumexp(z2)-z2[0], 0.7408, 1e-4)

	// 7-3: клиппинг на t = 1 не меняет шаг; накопление микробатчей
	a1, a2 := &adam{b1: 0.9, b2: 0.999}, &adam{b1: 0.9, b2: 0.999}
	check("L03.7-3 (1) same step", a1.step(dW[1][0], 0.1)-a2.step(clipped[1][0], 0.1), 0, 1e-12)
	g1 := (2*(1-0) + 2*(1-2)) / 2.0
	g2 := (2*(1-4) + 2*(1-10)) / 2.0
	check("L03.7-3 (3) no division", g1+g2, -12, 1e-12)
	check("L03.7-3 (3) with division", (g1+g2)/2, -6, 1e-12)
	clip := func(g, c float64) float64 {
		if math.Abs(g) > c {
			return g * c / math.Abs(g)
		}
		return g
	}
	check("L03.7-3 (3) step no division", -0.1*clip(g1+g2, 10), 1.0, 1e-12)
	check("L03.7-3 (3) step with division", -0.1*clip((g1+g2)/2, 10), 0.6, 1e-12)
}

func main() {
	sec2()
	sec3()
	sec4()
	sec5()
	sec6()
	sec7()
	fmt.Printf("%d/%d OK\n", total-failed, total)
	if failed > 0 {
		os.Exit(1)
	}
}

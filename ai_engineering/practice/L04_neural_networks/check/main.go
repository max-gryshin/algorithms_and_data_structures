// Command check пересчитывает числовые ответы и контрольные точки из
// ai_engineering/practice/L04_neural_networks/solutions.md.
//
// Запуск из корня репозитория:
//
//	go run ./ai_engineering/practice/L04_neural_networks/check
package main

import (
	"fmt"
	"math"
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
	for i := range want {
		checkVec(fmt.Sprintf("%s[%d]", id, i), got[i], want[i], tol)
	}
}

func dot(a, b []float64) float64 {
	s := 0.0
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}

// vecMat считает строку x на матрицу w (n × m).
func vecMat(x []float64, w [][]float64) []float64 {
	out := make([]float64, len(w[0]))
	for j := range out {
		for l := range x {
			out[j] += x[l] * w[l][j]
		}
	}
	return out
}

func matMul(a, b [][]float64) [][]float64 {
	out := make([][]float64, len(a))
	for i := range a {
		out[i] = vecMat(a[i], b)
	}
	return out
}

func add(a, b []float64) []float64 {
	out := make([]float64, len(a))
	for i := range a {
		out[i] = a[i] + b[i]
	}
	return out
}

func relu(z float64) float64 { return math.Max(0, z) }

func reluVec(z []float64) []float64 {
	out := make([]float64, len(z))
	for i, v := range z {
		out[i] = relu(v)
	}
	return out
}

func sigmoid(z float64) float64 { return 1 / (1 + math.Exp(-z)) }

func norm(a []float64) float64 { return math.Sqrt(dot(a, a)) }

func phi(z float64) float64 { return 0.5 * (1 + math.Erf(z/math.Sqrt2)) }

func phiPrime(z float64) float64 { return math.Exp(-z*z/2) / math.Sqrt(2*math.Pi) }

// reluSum считает Σ aᵢ·ReLU(x − cᵢ).
func reluSum(x float64, a, c []float64) float64 {
	s := 0.0
	for i := range a {
		s += a[i] * relu(x-c[i])
	}
	return s
}

func main() {
	l21()
	l22()
	l31()
	l32()
	l33()
	l41()
	l42()
	l5()
	l6()

	fmt.Printf("%d/%d OK\n", total-failed, total)
	if failed > 0 {
		os.Exit(1)
	}
}

func l21() {
	x := []float64{3, -1, 2}
	w := []float64{0.5, 2, -0.25}
	z := dot(x, w)
	check("L04.2.1-1 z", z, -1, 1e-9)
	check("L04.2.1-1 ReLU", relu(z), 0, 1e-9)
	check("L04.2.1-1 sigma(-1)", 1/(1+2.718), 0.269, 5e-4)
	check("L04.2.1-1 sigma(-1) exact", sigmoid(z), 0.269, 5e-4)
	b := 0.5 - z
	check("L04.2.1-1 b", b, 1.5, 1e-9)
	check("L04.2.1-1 ReLU(0.5)", relu(z+b), 0.5, 1e-9)
	check("L04.2.1-1 sigma(0.5)", 1/(1+0.6065), 0.6225, 5e-4)
	check("L04.2.1-1 sigma(0.5) exact", sigmoid(0.5), 0.6225, 5e-4)
	checkVec("L04.2.1-1 dy/dw", x, []float64{3, -1, 2}, 1e-9)

	w2 := []float64{2, 1}
	xs := [][]float64{{2, 1}, {1, 2}, {-1, 2}, {-2, -1}}
	wantZ := []float64{5, 4, 0, -5}
	wantCos := []float64{1, 0.8, 0, -1}
	wantY := []float64{1, 0, 0, 0}
	for i, xi := range xs {
		zi := dot(xi, w2)
		check(fmt.Sprintf("L04.2.1-2 z[%d]", i), zi, wantZ[i], 1e-9)
		check(fmt.Sprintf("L04.2.1-2 cos[%d]", i), zi/(norm(xi)*norm(w2)), wantCos[i], 1e-9)
		check(fmt.Sprintf("L04.2.1-2 y[%d]", i), relu(zi-4), wantY[i], 1e-9)
	}
}

func l22() {
	X := [][]float64{{1, 2}, {0, -1}}
	W := [][]float64{{1, 0, -1}, {2, 1, 0}}
	b := []float64{0, 1, 2}
	XW := matMul(X, W)
	checkMat("L04.2.2-1 XW", XW, [][]float64{{5, 2, -1}, {-2, -1, 0}}, 1e-9)
	pre := [][]float64{add(XW[0], b), add(XW[1], b)}
	checkMat("L04.2.2-1 XW+b", pre, [][]float64{{5, 3, 1}, {-2, 0, 2}}, 1e-9)
	Y := [][]float64{reluVec(pre[0]), reluVec(pre[1])}
	checkMat("L04.2.2-1 Y", Y, [][]float64{{5, 3, 1}, {0, 0, 2}}, 1e-9)

	B, T, n, m := 4.0, 16.0, 64.0, 256.0
	check("L04.2.2-2 params", n*m+m, 16640, 0)
	check("L04.2.2-2 uses", B*T, 64, 0)
	check("L04.2.2-2 mults", B*T*n*m, 1048576, 0)
	G := [][]float64{{1, -2}, {0.5, 1}, {-1, 3}}
	db := []float64{0, 0}
	for _, row := range G {
		db = add(db, row)
	}
	checkVec("L04.2.2-2 db", db, []float64{0.5, 2}, 1e-9)
}

var (
	w1 = [][]float64{{2, 0}, {1, 1}}
	b1 = []float64{1, -1}
	w2 = [][]float64{{1, -1}, {0, 2}}
	b2 = []float64{0, 1}
)

func l31() {
	W := matMul(w1, w2)
	checkMat("L04.3.1-1 W", W, [][]float64{{2, -2}, {1, 1}}, 1e-9)
	b1W2 := vecMat(b1, w2)
	checkVec("L04.3.1-1 b1W2", b1W2, []float64{1, -3}, 1e-9)
	b := add(b1W2, b2)
	checkVec("L04.3.1-1 b", b, []float64{1, -2}, 1e-9)
	x := []float64{1, 2}
	h := add(vecMat(x, w1), b1)
	checkVec("L04.3.1-1 xW1+b1", h, []float64{5, 1}, 1e-9)
	two := add(vecMat(h, w2), b2)
	checkVec("L04.3.1-1 two-step", two, []float64{5, -2}, 1e-9)
	one := add(vecMat(x, W), b)
	checkVec("L04.3.1-1 one-step", one, []float64{5, -2}, 1e-9)

	g := func(x []float64) []float64 {
		return add(vecMat(reluVec(add(vecMat(x, w1), b1)), w2), b2)
	}
	ga, gm, g0 := g([]float64{1, 0}), g([]float64{-1, 0}), g([]float64{0, 0})
	checkVec("L04.3.1-2 g([1,0])", ga, []float64{3, -2}, 1e-9)
	checkVec("L04.3.1-2 g([-1,0])", gm, []float64{0, 1}, 1e-9)
	checkVec("L04.3.1-2 g([0,0])", g0, []float64{1, 0}, 1e-9)
	mid := []float64{(ga[0] + gm[0]) / 2, (ga[1] + gm[1]) / 2}
	checkVec("L04.3.1-2 (g(a)+g(-a))/2", mid, []float64{1.5, -0.5}, 1e-9)

	aff := func(v []float64) []float64 {
		out := make([]float64, len(v))
		for i := range v {
			out[i] = 2*v[i] + 1
		}
		return out
	}
	W3 := [][]float64{{2 * W[0][0], 2 * W[0][1]}, {2 * W[1][0], 2 * W[1][1]}}
	checkMat("L04.3.1-3 W", W3, [][]float64{{4, -4}, {2, 2}}, 1e-9)
	b3 := add(vecMat(aff(b1), w2), b2)
	checkVec("L04.3.1-3 2b1+1", aff(b1), []float64{3, -1}, 1e-9)
	checkVec("L04.3.1-3 b", b3, []float64{3, -4}, 1e-9)
	h3 := aff(add(vecMat(x, w1), b1))
	checkVec("L04.3.1-3 phi(xW1+b1)", h3, []float64{11, 3}, 1e-9)
	checkVec("L04.3.1-3 two-step", add(vecMat(h3, w2), b2), []float64{11, -4}, 1e-9)
	checkVec("L04.3.1-3 one-step", add(vecMat(x, W3), b3), []float64{11, -4}, 1e-9)
}

func l32() {
	// Шапка через (0,0), (1,2), (2,2), (3,0).
	px := []float64{0, 1, 2, 3}
	py := []float64{0, 2, 2, 0}
	slopes := make([]float64, 3)
	for i := range slopes {
		slopes[i] = (py[i+1] - py[i]) / (px[i+1] - px[i])
	}
	checkVec("L04.3.2-1 slopes", slopes, []float64{2, 0, -2}, 1e-9)
	a := []float64{slopes[0], slopes[1] - slopes[0], slopes[2] - slopes[1]}
	checkVec("L04.3.2-1 W2", a, []float64{2, -2, -2}, 1e-9)
	c := []float64{0, 1, 2}
	check("L04.3.2-1 g(1.5)", reluSum(1.5, a, c), 2, 1e-9)
	check("L04.3.2-1 g(2.5)", reluSum(2.5, a, c), 1, 1e-9)
	check("L04.3.2-1 g(4)", reluSum(4, a, c), -2, 1e-9)
	for i := range px {
		check(fmt.Sprintf("L04.3.2-1 node %v", px[i]), reluSum(px[i], a, c), py[i], 1e-9)
	}
	a4 := append(append([]float64{}, a...), 2)
	c4 := append(append([]float64{}, c...), 3)
	check("L04.3.2-1 fixed g(4)", reluSum(4, a4, c4), 0, 1e-9)

	// Ступенька и импульс.
	s := func(x float64) float64 { return reluSum(x, []float64{4, -4}, []float64{0, 0.25}) }
	check("L04.3.2-2 s(-1)", s(-1), 0, 1e-9)
	check("L04.3.2-2 s(0.1)", s(0.1), 0.4, 1e-9)
	check("L04.3.2-2 s(0.5)", s(0.5), 1, 1e-9)
	u := func(x float64) float64 {
		return reluSum(x, []float64{4, -4, -4, 4}, []float64{0, 0.25, 1, 1.25})
	}
	check("L04.3.2-2 u(0.6)", u(0.6), 1, 1e-9)
	check("L04.3.2-2 u(1.1)", u(1.1), 0.6, 1e-9)
	check("L04.3.2-2 u(1.1)=s(1.1)-s(0.1)", s(1.1)-s(0.1), 0.6, 1e-9)
	check("L04.3.2-2 u(2)", u(2), 0, 1e-9)

	// x² на [0, 3].
	g := func(x float64) float64 { return reluSum(x, []float64{1, 2, 2}, []float64{0, 1, 2}) }
	check("L04.3.2-3 g(3)", g(3), 9, 1e-9)
	check("L04.3.2-3 g(2.5)", g(2.5), 6.5, 1e-9)
	check("L04.3.2-3 err(2.5)", g(2.5)-2.5*2.5, 0.25, 1e-9)
	maxErr := 0.0
	for i := 0; i <= 3000; i++ {
		x := float64(i) / 1000
		maxErr = math.Max(maxErr, g(x)-x*x)
	}
	check("L04.3.2-3 max err δ=1", maxErr, 0.25, 1e-6)
	for _, tc := range []struct{ eps, want float64 }{{0.01, 15}, {0.0001, 150}} {
		delta := 2 * math.Sqrt(tc.eps)
		h := math.Ceil(3/delta - 1e-9)
		check(fmt.Sprintf("L04.3.2-3 H(eps=%g)", tc.eps), h, tc.want, 0)
		// ломаная с этим числом нейронов действительно укладывается в eps
		d := 3 / h
		worst := 0.0
		for i := 0; i <= 30000; i++ {
			x := 3 * float64(i) / 30000
			k := math.Min(math.Floor(x/d), h-1)
			a0 := k * d
			chord := a0*a0 + (2*a0+d)*(x-a0)
			worst = math.Max(worst, chord-x*x)
		}
		check(fmt.Sprintf("L04.3.2-3 err with H=%g", h), worst, tc.eps, 1e-9)
	}

	// φ(z) = z²: (x+1)² + 3(2x−1)².
	q := func(x float64) float64 { return math.Pow(x+1, 2) + 3*math.Pow(2*x-1, 2) }
	gamma := q(0)
	alpha := (q(1) + q(-1) - 2*gamma) / 2
	beta := (q(1) - q(-1)) / 2
	check("L04.3.2-4 alpha", alpha, 13, 1e-9)
	check("L04.3.2-4 beta", beta, -10, 1e-9)
	check("L04.3.2-4 gamma", gamma, 4, 1e-9)
	abs := math.Abs
	Df := func(t float64) float64 { return abs(-t) - 2*abs(0) + abs(t) }
	check("L04.3.2-4 D_f(1)", Df(1), 2, 1e-9)
	check("L04.3.2-4 D_f(0.5)", Df(0.5), 1, 1e-9)
	// 4(1 − 4ε) < 2 + 4ε ⇒ ε > 0.1
	check("L04.3.2-4 eps bound", (4-2)/(16+4.0), 0.1, 1e-12)
	// лучшая парабола x² + 1/8 действительно даёт ошибку 1/8 ≥ 0.1
	best := 0.0
	for i := -1000; i <= 1000; i++ {
		x := float64(i) / 1000
		best = math.Max(best, abs(x*x+0.125-abs(x)))
	}
	check("L04.3.2-4 x²+1/8 err", best, 0.125, 1e-9)
}

func l33() {
	ln3, ln2 := math.Log(3), math.Log(2)
	check("L04.3.3-1 sigma(ln3)", sigmoid(ln3), 0.75, 1e-9)
	check("L04.3.3-1 sigma'(ln3)", sigmoid(ln3)*(1-sigmoid(ln3)), 0.1875, 1e-9)
	check("L04.3.3-1 sigma(-ln3)", sigmoid(-ln3), 0.25, 1e-9)
	check("L04.3.3-1 sigma'(-ln3)", sigmoid(-ln3)*(1-sigmoid(-ln3)), 0.1875, 1e-9)
	check("L04.3.3-1 tanh(ln2)", math.Tanh(ln2), 0.6, 1e-9)
	check("L04.3.3-1 tanh'(ln2)", 1-math.Pow(math.Tanh(ln2), 2), 0.64, 1e-9)
	check("L04.3.3-1 sigma(2ln2)", sigmoid(2*ln2), 0.8, 1e-9)
	check("L04.3.3-1 2sigma(2ln2)-1", 2*sigmoid(2*ln2)-1, 0.6, 1e-9)
	s := sigmoid(ln3)
	check("L04.3.3-1 SiLU(ln3)", ln3*s, 0.824, 1e-3)
	check("L04.3.3-1 SiLU'(ln3)", s*(1+ln3*(1-s)), 0.956, 1e-3)
	check("L04.3.3-1 SiLU' bracket", 1+1.099*0.25, 1.27475, 1e-9)

	check("L04.3.3-2 GELU(0.5)", 0.5*phi(0.5), 0.3455, 5e-4)
	check("L04.3.3-2 GELU'(0.5)", phi(0.5)+0.5*phiPrime(0.5), 0.867, 1e-3)
	check("L04.3.3-2 GELU(-0.5)", -0.5*phi(-0.5), -0.1545, 5e-4)
	check("L04.3.3-2 GELU'(-0.5)", phi(-0.5)-0.5*phiPrime(-0.5), 0.133, 1e-3)
	check("L04.3.3-2 Phi(0.5)", phi(0.5), 0.691, 1e-3)
	check("L04.3.3-2 Phi'(0.5)", phiPrime(0.5), 0.352, 1e-3)
	for _, z := range []float64{0.3, 0.5, 1.7} {
		sum := phi(z) + z*phiPrime(z) + phi(-z) - z*phiPrime(-z)
		check(fmt.Sprintf("L04.3.3-2 GELU'(z)+GELU'(-z) z=%g", z), sum, 1, 1e-12)
	}

	check("L04.3.3-3 tanh'(2)", 1-math.Pow(math.Tanh(2), 2), 0.071, 1e-3)
	check("L04.3.3-3 0.071^4", math.Pow(0.071, 4), 2.54e-5, 0.01e-5)
	check("L04.3.3-3 0.64^4", math.Pow(0.64, 4), 0.168, 1e-3)
	check("L04.3.3-3 0.071^2", 0.071*0.071, 0.005041, 1e-9)
	check("L04.3.3-3 0.64^2", 0.64*0.64, 0.4096, 1e-9)
	check("L04.3.3-3 1/0.071^4", 1/math.Pow(0.071, 4), 39000, 500)
	check("L04.3.3-3 0.64^4/0.071^4 > 6000", math.Pow(0.64/0.071, 4), 6600, 50)
	check("L04.3.3-3 0.25^5", math.Pow(0.25, 5), 0.000977, 1e-6)
	check("L04.3.3-3 z max", 1*2+1*2-5, -1, 0)

	sv := sigmoid(2 * ln2)
	check("L04.3.3-4 4s(1-s)", 4*sv*(1-sv), 0.64, 1e-9)
	// численная проверка тождества и производной
	for _, z := range []float64{-1.3, 0.2, 2.1} {
		check(fmt.Sprintf("L04.3.3-4 tanh=2σ(2z)-1 z=%g", z), 2*sigmoid(2*z)-1, math.Tanh(z), 1e-12)
		h := 1e-6
		num := (sigmoid(z+h) - sigmoid(z-h)) / (2 * h)
		check(fmt.Sprintf("L04.3.3-4 σ' z=%g", z), num, sigmoid(z)*(1-sigmoid(z)), 1e-8)
	}
}

func l41() {
	// x ∈ {0, 4}, w ∈ {−1, 1}
	xs, ws := []float64{0, 4}, []float64{-1, 1}
	var ex, ex2, exw, exw2 float64
	for _, x := range xs {
		ex += x / 2
		ex2 += x * x / 2
		for _, w := range ws {
			exw += x * w / 4
			exw2 += x * x * w * w / 4
		}
	}
	check("L04.4.1-1 E[x]", ex, 2, 1e-12)
	check("L04.4.1-1 E[x²]", ex2, 8, 1e-12)
	check("L04.4.1-1 Var(x)", ex2-ex*ex, 4, 1e-12)
	check("L04.4.1-1 E[xw]", exw, 0, 1e-12)
	check("L04.4.1-1 Var(xw)", exw2-exw*exw, 8, 1e-12)
	check("L04.4.1-1 Var(z) n=50", 50*(exw2-exw*exw), 400, 1e-9)
	check("L04.4.1-1 std(z)", math.Sqrt(50*(exw2-exw*exw)), 20, 1e-9)
	check("L04.4.1-1 sigma_w", math.Sqrt(1/(50*ex2)), 0.05, 1e-12)

	nin, nout := 100.0, 400.0
	check("L04.4.1-2 LeCun var", 1/nin, 0.01, 1e-12)
	check("L04.4.1-2 LeCun std", math.Sqrt(1/nin), 0.1, 1e-12)
	check("L04.4.1-2 He var", 2/nin, 0.02, 1e-12)
	check("L04.4.1-2 He std", math.Sqrt(2/nin), 0.1414, 1e-4)
	check("L04.4.1-2 Xavier var", 2/(nin+nout), 0.004, 1e-12)
	check("L04.4.1-2 Xavier std", math.Sqrt(2/(nin+nout)), 0.0632, 1e-4)
	check("L04.4.1-2 tanh gain std", 5.0/3/math.Sqrt(nin), 0.1667, 1e-4)
	check("L04.4.1-2 Var(z) LeCun", nin*(1/nin), 1, 1e-12)
	check("L04.4.1-2 Var(z) He", nin*(2/nin), 2, 1e-12)
	check("L04.4.1-2 Var(z) Xavier", nin*2/(nin+nout), 0.4, 1e-12)
	check("L04.4.1-2 Xavier backward", nout*2/(nin+nout), 1.6, 1e-12)

	n := 64.0
	stdAfter := func(sw float64, k int) float64 { return math.Pow(math.Sqrt(n*sw*sw), float64(k)) }
	check("L04.4.1-3 var factor", n*0.25*0.25, 4, 1e-12)
	check("L04.4.1-3 std10 σ=0.25", stdAfter(0.25, 10), 1024, 1e-9)
	check("L04.4.1-3 std10 σ=1/16", stdAfter(1.0/16, 10), 0.000977, 1e-6)
	check("L04.4.1-3 σ keep", 1/math.Sqrt(n), 0.125, 1e-12)
	check("L04.4.1-3 1.1^10", stdAfter(1.1/math.Sqrt(n), 10), 2.594, 1e-3)

	// ReLU-сеть n = 32: Var(z₁) = nσ²·1, дальше Var(z_{k+1}) = nσ²·Var(z_k)/2.
	varZ := func(n, s2 float64, k int) float64 {
		v := n * s2
		for i := 1; i < k; i++ {
			v = n * s2 * v / 2
		}
		return v
	}
	check("L04.4.1-4 Var(z1) σ=0.5", varZ(32, 0.25, 1), 8, 1e-12)
	check("L04.4.1-4 factor σ=0.5", 32*0.25/2, 4, 1e-12)
	check("L04.4.1-4 Var(z5) σ=0.5", varZ(32, 0.25, 5), 2048, 1e-9)
	check("L04.4.1-4 std(z5) σ=0.5", math.Sqrt(varZ(32, 0.25, 5)), 45.25, 0.01)
	check("L04.4.1-4 Var(z1) LeCun", varZ(32, 1.0/32, 1), 1, 1e-12)
	check("L04.4.1-4 Var(z10) LeCun", varZ(32, 1.0/32, 10), 1.0/512, 1e-12)
	check("L04.4.1-4 std(z10) LeCun", math.Sqrt(varZ(32, 1.0/32, 10)), 0.0442, 1e-4)
	check("L04.4.1-4 16√2", 16*math.Sqrt2, 22.63, 0.005)
	check("L04.4.1-4 Var(z1) He", varZ(32, 2.0/32, 1), 2, 1e-12)
	check("L04.4.1-4 Var(z10) He", varZ(32, 2.0/32, 10), 2, 1e-12)

	zs := []float64{-3, -1, 1, 3}
	var ez2, er, er2 float64
	for _, z := range zs {
		ez2 += z * z / 4
		er += relu(z) / 4
		er2 += relu(z) * relu(z) / 4
	}
	check("L04.4.1-5 Var(z)", ez2, 5, 1e-12)
	check("L04.4.1-5 E[ReLU²]", er2, 2.5, 1e-12)
	check("L04.4.1-5 E[ReLU]", er, 1, 1e-12)
	check("L04.4.1-5 Var(ReLU)", er2-er*er, 1.5, 1e-12)
}

func l42() {
	n := 128.0
	f := n * 0.25 / 2
	check("L04.4.2-1 var factor σ=0.5", f, 16, 1e-12)
	check("L04.4.2-1 std factor σ=0.5", math.Sqrt(f), 4, 1e-12)
	check("L04.4.2-1 std6 σ=0.5", 3.3*math.Pow(4, 5), 3379.2, 0.05)
	// std после слоя 1 из условия согласовано с ReLU от N(0, nσ²)
	reluStd := math.Sqrt(0.5 - 1/(2*math.Pi))
	check("L04.4.2-1 std1 σ=0.5 (given)", math.Sqrt(n*0.25)*reluStd, 3.3, 0.01)
	check("L04.4.2-1 std1 σ=0.05 (given)", math.Sqrt(n*0.0025)*reluStd, 0.33, 0.001)
	f2 := n * 0.0025 / 2
	check("L04.4.2-1 var factor σ=0.05", f2, 0.16, 1e-12)
	check("L04.4.2-1 std factor σ=0.05", math.Sqrt(f2), 0.4, 1e-12)
	check("L04.4.2-1 std6 σ=0.05", 0.33*math.Pow(0.4, 5), 0.00338, 1e-5)
	check("L04.4.2-1 He σ", math.Sqrt(2/n), 0.125, 1e-12)

	v := 256 * 1.0 * 0.94
	check("L04.4.2-2 Var(z)", v, 240.6, 0.05)
	check("L04.4.2-2 std(z)", math.Sqrt(v), 15.5, 0.05)
	check("L04.4.2-2 2/std", 2/15.5, 0.13, 0.005)
	check("L04.4.2-2 P(|u|<0.13)", math.Erf(0.13/math.Sqrt2), 0.10, 0.005)
}

func l5() {
	check("L04.5.1-1 train", 12000*0.9, 10800, 1e-9)
	check("L04.5.1-1 val", 12000*0.1, 1200, 1e-9)
	check("L04.5.1-1 seen", 3000*32, 96000, 0)
	check("L04.5.1-1 epochs", 96000.0/10800, 8.89, 0.005)

	type mdl struct {
		id        string
		loss, ppl float64
	}
	for _, m := range []mdl{
		{"A train", 1.386, 4}, {"A val", 1.792, 6},
		{"B train", 0.288, 4.0 / 3}, {"B val", 2.485, 12}, {"bigram val", 2.303, 10},
	} {
		check("L04.5.2-1 ppl "+m.id, math.Exp(m.loss), m.ppl, 0.005*m.ppl)
	}
	check("L04.5.2-1 ln(4/3)", 2*0.693-1.099, 0.287, 1e-9)
	check("L04.5.2-1 ln 12", 2*0.693+1.099, 2.485, 1e-9)
	check("L04.5.2-1 gap B", 2.485-0.288, 2.197, 1e-9)
	check("L04.5.2-1 gap B = ln 9", math.Log(9), 2.197, 1e-3)
	check("L04.5.2-1 gap A", 1.792-1.386, 0.406, 1e-9)
	check("L04.5.2-1 gap A = ln 1.5", math.Log(1.5), 0.406, 2e-3)

	val := []float64{4.03, 2.50, 2.20, 2.15, 2.22, 2.35, 2.50}
	train := []float64{4.03, 2.40, 1.95, 1.60, 1.30, 1.05, 0.85}
	best := 0
	for i, v := range val {
		if v < val[best] {
			best = i
		}
	}
	check("L04.5.2-2 best step", float64(best*500), 1500, 0)
	check("L04.5.2-2 best val", val[best], 2.15, 1e-12)
	check("L04.5.2-2 gap 3000", val[6]-train[6], 1.65, 1e-9)

	p := 0.2
	x := []float64{4, -2, 8, 1.6}
	mask := []float64{1, 1, 0, 1}
	out := make([]float64, 4)
	var sumIn, sumOut float64
	for i := range x {
		out[i] = x[i] * mask[i] / (1 - p)
		sumIn += x[i]
		sumOut += out[i]
	}
	checkVec("L04.5.3-1 out", out, []float64{5, -2.5, 0, 2}, 1e-9)
	check("L04.5.3-1 sum out", sumOut, 4.5, 1e-9)
	check("L04.5.3-1 sum in", sumIn, 11.6, 1e-9)
	// матожидание суммы по всем 16 маскам
	exp := 0.0
	for mk := 0; mk < 16; mk++ {
		prob, s := 1.0, 0.0
		for i := range x {
			if mk&(1<<i) != 0 {
				prob *= 1 - p
				s += x[i] / (1 - p)
			} else {
				prob *= p
			}
		}
		exp += prob * s
	}
	check("L04.5.3-1 E[sum out]", exp, 11.6, 1e-9)
	g := []float64{1, 2, 3, -1}
	gx := make([]float64, 4)
	for i := range g {
		gx[i] = g[i] * mask[i] / (1 - p)
	}
	checkVec("L04.5.3-1 grad x", gx, []float64{1.25, 2.5, 0, -1.25}, 1e-9)

	dvar := func(x, p float64) float64 {
		m := (1 - p) * x / (1 - p)
		m2 := (1 - p) * math.Pow(x/(1-p), 2)
		return m2 - m*m
	}
	check("L04.5.3-2 Var p=0.5", dvar(2, 0.5), 4, 1e-9)
	check("L04.5.3-2 Var p=0.2", dvar(2, 0.2), 1, 1e-9)
	check("L04.5.3-2 formula p=0.2", 4*0.2/0.8, 1, 1e-9)

	check("L04.5.3-3 p=0.2", 1/(1-0.2), 1.25, 1e-9)
	check("L04.5.3-3 p=0.5", 1/(1-0.5), 2, 1e-9)
}

func params(V, N, D, H float64) (emb, hidden, out, total float64) {
	emb = V * D
	hidden = N*D*H + H
	out = H*V + V
	return emb, hidden, out, emb + hidden + out
}

func l6() {
	emb, hid, out, tot := params(30, 4, 8, 64)
	check("L04.6.1-1 E", emb, 240, 0)
	check("L04.6.1-1 hidden", hid, 2112, 0)
	check("L04.6.1-1 out", out, 1950, 0)
	check("L04.6.1-1 total", tot, 4302, 0)
	check("L04.6.1-1 head share", out/tot, 0.453, 1e-3)
	check("L04.6.1-1 x width", 4*8, 32, 0)
	check("L04.6.1-1 emb rows", 32*4, 128, 0)

	sumModel := 30*8 + (8*64 + 64) + (64*30 + 30)
	check("L04.6.1-2 total (sum)", float64(sumModel), 2766, 0)
	check("L04.6.1-2 saved", tot-float64(sumModel), 1536, 0)
	k, o, t := []float64{1, 0}, []float64{0, 1}, []float64{2, 2}
	cat := func(vs ...[]float64) []float64 {
		var r []float64
		for _, v := range vs {
			r = append(r, v...)
		}
		return r
	}
	checkVec("L04.6.1-2 concat кот", cat(k, o, t), []float64{1, 0, 0, 1, 2, 2}, 0)
	checkVec("L04.6.1-2 concat ток", cat(t, o, k), []float64{2, 2, 0, 1, 1, 0}, 0)
	checkVec("L04.6.1-2 sum кот", add(add(k, o), t), []float64{3, 3}, 0)
	checkVec("L04.6.1-2 sum ток", add(add(t, o), k), []float64{3, 3}, 0)

	ids := []int{1, 3, 1, 1, 0}
	G := [][]float64{{1, 0}, {0, 2}, {-1, 1}, {2, 2}, {3, -1}}
	dE := make([][]float64, 4)
	for i := range dE {
		dE[i] = []float64{0, 0}
	}
	for r, id := range ids {
		dE[id] = add(dE[id], G[r])
	}
	checkMat("L04.6.2-1 dE", dE, [][]float64{{3, -1}, {2, 3}, {0, 0}, {0, 2}}, 1e-12)

	gx := []float64{1, 2, -1, 0, 3, 1}
	ctx := []int{0, 0, 1}
	gE := [][]float64{{0, 0}, {0, 0}}
	for pos, id := range ctx {
		gE[id] = add(gE[id], gx[2*pos:2*pos+2])
	}
	checkVec("L04.6.2-2 dE[0]", gE[0], []float64{0, 2}, 1e-12)
	checkVec("L04.6.2-2 dE[1]", gE[1], []float64{3, 1}, 1e-12)
	e0 := []float64{0.5 - 0.1*gE[0][0], 0.5 - 0.1*gE[0][1]}
	e1 := []float64{1 - 0.1*gE[1][0], -1 - 0.1*gE[1][1]}
	checkVec("L04.6.2-2 E[0] new", e0, []float64{0.5, 0.3}, 1e-12)
	checkVec("L04.6.2-2 E[1] new", e1, []float64{0.7, -1.1}, 1e-12)
	checkVec("L04.6.2-2 '=' bug", gx[2:4], []float64{-1, 0}, 0)

	w, eta, lam := 0.5, 0.01, 0.1
	check("L04.6.2-3 AdamW delta", eta*lam*w, 0.0005, 1e-12)
	check("L04.6.2-3 AdamW w", w-eta*lam*w, 0.4995, 1e-12)
	check("L04.6.2-3 Adam+L2 w", w-eta, 0.49, 1e-12)
	check("L04.6.2-3 ratio", eta/(eta*lam*w), 20, 1e-9)
	check("L04.6.2-3 0.999^200", math.Pow(1-eta*lam, 200), 0.819, 1e-3)
	check("L04.6.2-3 w after 200", w*0.819, 0.4095, 1e-6)
	check("L04.6.2-3 Adam+L2 steps to 0", w/eta, 50, 1e-9)

	check("L04.6.3-1 ln64", 6*0.693, 4.158, 1e-9)
	check("L04.6.3-1 ln64 exact", math.Log(64), 4.158, 1e-3)
	check("L04.6.3-1 ln1000", 3*2.303, 6.909, 1e-9)
	check("L04.6.3-1 ln1000 exact", math.Log(1000), 6.909, 2e-3)

	ce := func(z []float64) ([]float64, float64) {
		s := 0.0
		for _, v := range z {
			s += math.Exp(v)
		}
		ls := make([]float64, len(z))
		mean := 0.0
		for i, v := range z {
			ls[i] = math.Log(s) - v
			mean += ls[i] / float64(len(z))
		}
		return ls, mean
	}
	check("L04.6.3-2 S big", math.Exp(2)+1+math.Exp(-2), 8.524, 1e-3)
	check("L04.6.3-2 S small", math.Exp(0.2)+1+math.Exp(-0.2), 3.040, 1e-3)
	ls, m := ce([]float64{2, 0, -2})
	checkVec("L04.6.3-2 losses big", ls, []float64{0.143, 2.143, 4.143}, 1e-3)
	check("L04.6.3-2 mean big", m, 2.143, 1e-3)
	ls, m = ce([]float64{0.2, 0, -0.2})
	checkVec("L04.6.3-2 losses small", ls, []float64{0.912, 1.112, 1.312}, 1e-3)
	check("L04.6.3-2 mean small", m, 1.112, 1e-3)
	check("L04.6.3-2 sum losses big", 0.143+2.143+4.143, 6.429, 1e-9)
	check("L04.6.3-2 sum losses small", 0.912+1.112+1.312, 3.336, 1e-9)
	check("L04.6.3-3 ln3", math.Log(3), 1.099, 1e-3)

	check("L04.6.4-1 ppl mlp", math.Exp(1.946), 7, 0.01)
	check("L04.6.4-1 ppl bigram", math.Exp(2.398), 11, 0.01)
	check("L04.6.4-1 ppl start", math.Exp(4.025), 56, 0.05)
	check("L04.6.4-1 1/7", 1.0/7, 0.14, 0.005)
	check("L04.6.4-1 1/11", 1.0/11, 0.09, 0.005)

	P := func(N float64) float64 {
		_, _, _, t := params(56, N, 10, 128)
		return t
	}
	check("L04.6.4-2 P(0)", P(0), 7912, 0)
	check("L04.6.4-2 P(3)", P(3), 11752, 0)
	check("L04.6.4-2 dP", P(4)-P(3), 1280, 0)
	nmax := 0.0
	for N := 1.0; P(N) <= 20000; N++ {
		nmax = N
	}
	check("L04.6.4-2 Nmax", nmax, 9, 0)
	check("L04.6.4-2 P(9)", P(9), 19432, 0)
	check("L04.6.4-2 P(10)", P(10), 20712, 0)
	check("L04.6.4-2 rows", math.Pow(56, 3), 175616, 0)
	check("L04.6.4-2 counts", math.Pow(56, 4), 9834496, 0)
}

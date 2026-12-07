// Команда check пересчитывает числовые ответы и контрольные точки из
// ai_engineering/practice/L01_linear_algebra/solutions.md.
//
// Запуск из корня репозитория:
//
//	go run ./ai_engineering/practice/L01_linear_algebra/check
//
// Ожидаемые значения (want) переписаны из solutions.md руками, а got
// считается кодом независимо от решения. Любое расхождение — FAIL и exit 1.
package main

import (
	"fmt"
	"math"
	"os"
	"slices"
)

var total, failed int

func check(id string, got, want, tol float64) {
	total++
	if math.Abs(got-want) <= tol {
		fmt.Printf("OK   %s\n", id)
		return
	}
	failed++
	fmt.Printf("FAIL %s got=%v want=%v\n", id, got, want)
}

// checkInts сравнивает списки целых: формы, strides, индексы.
// nil означает «операция не определена» (ошибка формы).
func checkInts(id string, got, want []int) {
	total++
	if slices.Equal(got, want) && (got == nil) == (want == nil) {
		fmt.Printf("OK   %s\n", id)
		return
	}
	failed++
	fmt.Printf("FAIL %s got=%v want=%v\n", id, got, want)
}

func checkMat(id string, got, want [][]float64, tol float64) {
	total++
	ok := len(got) == len(want)
	for i := 0; ok && i < len(got); i++ {
		if len(got[i]) != len(want[i]) {
			ok = false
			break
		}
		for j := range got[i] {
			if math.Abs(got[i][j]-want[i][j]) > tol {
				ok = false
			}
		}
	}
	if ok {
		fmt.Printf("OK   %s\n", id)
		return
	}
	failed++
	fmt.Printf("FAIL %s got=%v want=%v\n", id, got, want)
}

// ---------- линейная алгебра на срезах ----------

func dot(a, b []float64) float64 {
	if len(a) != len(b) {
		panic("dot: длины не совпадают")
	}
	var s float64
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}

func norm2(a []float64) float64 { return math.Sqrt(dot(a, a)) }

func norm1(a []float64) float64 {
	var s float64
	for _, v := range a {
		s += math.Abs(v)
	}
	return s
}

func rms(a []float64) float64 { return norm2(a) / math.Sqrt(float64(len(a))) }

func cosSim(a, b []float64) float64 { return dot(a, b) / (norm2(a) * norm2(b)) }

func add(a, b []float64) []float64 {
	out := make([]float64, len(a))
	for i := range a {
		out[i] = a[i] + b[i]
	}
	return out
}

func scale(c float64, a []float64) []float64 {
	out := make([]float64, len(a))
	for i := range a {
		out[i] = c * a[i]
	}
	return out
}

func hadamard(a, b []float64) []float64 {
	out := make([]float64, len(a))
	for i := range a {
		out[i] = a[i] * b[i]
	}
	return out
}

func matmul(a, b [][]float64) [][]float64 {
	n, k, p := len(a), len(b), len(b[0])
	if len(a[0]) != k {
		panic("matmul: внутренние размеры не совпадают")
	}
	c := make([][]float64, n)
	for i := range n {
		c[i] = make([]float64, p)
		for j := range p {
			for l := range k {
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

func vecMat(x []float64, w [][]float64) []float64 {
	return matmul([][]float64{x}, w)[0]
}

func outer(u, v []float64) [][]float64 {
	m := make([][]float64, len(u))
	for i := range u {
		m[i] = make([]float64, len(v))
		for j := range v {
			m[i][j] = u[i] * v[j]
		}
	}
	return m
}

func matAdd(a, b [][]float64) [][]float64 {
	c := make([][]float64, len(a))
	for i := range a {
		c[i] = add(a[i], b[i])
	}
	return c
}

func matScale(s float64, a [][]float64) [][]float64 {
	c := make([][]float64, len(a))
	for i := range a {
		c[i] = scale(s, a[i])
	}
	return c
}

func frobenius(a [][]float64) float64 {
	var s float64
	for _, row := range a {
		for _, v := range row {
			s += v * v
		}
	}
	return math.Sqrt(s)
}

// rank — ранг через исключение Гаусса.
func rank(m [][]float64) int {
	a := make([][]float64, len(m))
	for i := range m {
		a[i] = slices.Clone(m[i])
	}
	r := 0
	for col := 0; col < len(a[0]) && r < len(a); col++ {
		piv := -1
		for i := r; i < len(a); i++ {
			if math.Abs(a[i][col]) > 1e-12 {
				piv = i
				break
			}
		}
		if piv < 0 {
			continue
		}
		a[r], a[piv] = a[piv], a[r]
		for i := r + 1; i < len(a); i++ {
			f := a[i][col] / a[r][col]
			for j := col; j < len(a[0]); j++ {
				a[i][j] -= f * a[r][j]
			}
		}
		r++
	}
	return r
}

// singular2 — сингулярные значения матрицы 2×2 как корни собственных
// значений AᵀA (замкнутая формула для 2×2), по убыванию.
func singular2(a [][]float64) (float64, float64) {
	g := matmul(transpose(a), a)
	tr := g[0][0] + g[1][1]
	det := g[0][0]*g[1][1] - g[0][1]*g[1][0]
	disc := math.Sqrt(tr*tr/4 - det)
	return math.Sqrt(tr/2 + disc), math.Sqrt(math.Max(tr/2-disc, 0))
}

func softmax(z []float64) []float64 {
	out := make([]float64, len(z))
	var s float64
	for i, v := range z {
		out[i] = math.Exp(v)
		s += out[i]
	}
	for i := range out {
		out[i] /= s
	}
	return out
}

// ---------- тензоры: формы, strides, broadcasting ----------

func rowMajorStrides(shape []int) []int {
	st := make([]int, len(shape))
	acc := 1
	for d := len(shape) - 1; d >= 0; d-- {
		st[d] = acc
		acc *= shape[d]
	}
	return st
}

func offset(off0 int, idx, strides []int) int {
	o := off0
	for d := range idx {
		o += idx[d] * strides[d]
	}
	return o
}

func unravel(off int, shape []int) []int {
	st := rowMajorStrides(shape)
	idx := make([]int, len(shape))
	for d := range shape {
		idx[d] = off / st[d]
		off %= st[d]
	}
	return idx
}

func numel(shape []int) int {
	n := 1
	for _, s := range shape {
		n *= s
	}
	return n
}

// reshape выводит −1; nil, если число элементов не сходится.
func reshape(shape, target []int) []int {
	known, neg := 1, -1
	out := slices.Clone(target)
	for i, s := range target {
		if s == -1 {
			neg = i
		} else {
			known *= s
		}
	}
	n := numel(shape)
	if neg >= 0 {
		if n%known != 0 {
			return nil
		}
		out[neg] = n / known
	}
	if numel(out) != n {
		return nil
	}
	return out
}

// broadcast — форма результата по правилам 7.5; nil при несовместимости.
func broadcast(a, b []int) []int {
	n := max(len(a), len(b))
	out := make([]int, n)
	for i := range n {
		da, db := 1, 1
		if j := len(a) - n + i; j >= 0 {
			da = a[j]
		}
		if j := len(b) - n + i; j >= 0 {
			db = b[j]
		}
		switch {
		case da == db, db == 1:
			out[i] = da
		case da == 1:
			out[i] = db
		default:
			return nil
		}
	}
	return out
}

// bmmShape — форма batched matmul: последние две оси — матрицы,
// остальные бродкастятся.
func bmmShape(a, b []int) []int {
	m, k1 := a[len(a)-2], a[len(a)-1]
	k2, p := b[len(b)-2], b[len(b)-1]
	if k1 != k2 {
		return nil
	}
	batch := broadcast(a[:len(a)-2], b[:len(b)-2])
	if batch == nil {
		return nil
	}
	return append(batch, m, p)
}

// ---------- числа с плавающей точкой ----------

// bf16 округляет float32 до bf16 (round-to-nearest-even по битам).
func bf16(x float32) float32 {
	b := math.Float32bits(x)
	lsb := (b >> 16) & 1
	b += 0x7FFF + lsb
	b &^= 0xFFFF
	return math.Float32frombits(b)
}

// roundMant округляет положительное x до формата с m битами мантиссы
// (без учёта переполнения): шаг на отрезке [2^e, 2^(e+1)) равен 2^(e−m).
func roundMant(x float64, m int) float64 {
	e := math.Floor(math.Log2(x))
	step := math.Pow(2, e-float64(m))
	return math.RoundToEven(x/step) * step
}

func stepAt(x float64, m int) float64 {
	return math.Pow(2, math.Floor(math.Log2(x))-float64(m))
}

// fp16Max — наибольшее конечное fp16: (2 − 2⁻¹⁰)·2¹⁵.
var fp16Max = (2 - math.Pow(2, -10)) * math.Pow(2, 15)

// Глобальные переменные, чтобы компилятор не свернул float32-выражения в
// константы произвольной точности.
var (
	f32big   float32 = 5e7
	f32one   float32 = 1
	f32three float32 = 3
)

func main() {
	// ===== 2. Вектор =====
	{
		a := []float64{5, -1, 2, 0}
		check("L01.2.1-1 d", float64(len(a)), 4, 0)
		check("L01.2.1-1 a3", a[2], 2, 0)
		check("L01.2.1-1 байты float32", 2048*4, 8192, 0)
		check("L01.2.1-1 байты bf16", 2048*2, 4096, 0)
	}
	{
		p := []float64{1, 2}
		q := []float64{4, 6}
		v := add(q, scale(-1, p))
		checkMat("L01.2.2-1 v", [][]float64{v}, [][]float64{{3, 4}}, 0)
		checkMat("L01.2.2-1 P+v", [][]float64{add(p, v)}, [][]float64{{4, 6}}, 0)
		check("L01.2.2-1 длина", norm2(v), 5, 1e-12)
		checkMat("L01.2.2-1 R=P+2v", [][]float64{add(p, scale(2, v))}, [][]float64{{7, 10}}, 0)
	}
	{
		a := []float64{3, -2, 1}
		b := []float64{-1, 4, 2}
		checkMat("L01.2.3-1 a+b", [][]float64{add(a, b)}, [][]float64{{2, 2, 3}}, 0)
		checkMat("L01.2.3-1 2a-b", [][]float64{add(scale(2, a), scale(-1, b))}, [][]float64{{7, -8, 0}}, 0)
		checkMat("L01.2.3-1 -0.5b", [][]float64{scale(-0.5, b)}, [][]float64{{0.5, -2, -1}}, 0)
		h := hadamard(a, b)
		checkMat("L01.2.3-1 a⊙b", [][]float64{h}, [][]float64{{-3, -8, 2}}, 0)
		check("L01.2.3-1 сумма a⊙b", h[0]+h[1]+h[2], -9, 0)
		check("L01.2.3-1 сумма = a·b", dot(a, b), -9, 0)
	}

	// ===== 3. Скалярное произведение =====
	{
		a := []float64{2, -1, 3, 5}
		var s1, s2, s3, s4 float64
		for i := 1; i <= 4; i++ {
			s1 += a[i-1]
			s3 += math.Pow(-1, float64(i)) * a[i-1]
			s4 += 3
		}
		for i := 2; i <= 3; i++ {
			s2 += a[i-1] * a[i-1]
		}
		check("L01.3-1 (а)", s1, 9, 0)
		check("L01.3-1 (б)", s2, 10, 0)
		check("L01.3-1 (в)", s3, -1, 0)
		check("L01.3-1 (г)", s4, 12, 0)
		// (д): ошибочный цикл по буферу из 5 элементов
		buf := []float64{2, -1, 3, 5, 7}
		var bad float64
		for i := 1; i <= 4; i++ {
			bad += buf[i]
		}
		check("L01.3-1 (д) ошибочный цикл", bad, 14, 0)
	}
	{
		a := []float64{2, 0, -3, 1}
		b := []float64{1, 5, 2, 4}
		check("L01.3-2 a·b", dot(a, b), 0, 0)
		check("L01.3-2 a·a", dot(a, a), 14, 0)
		check("L01.3-2 b·b", dot(b, b), 46, 0)
	}
	{
		a := []float64{1, -2, 2}
		check("L01.3-3 L2", norm2(a), 3, 1e-12)
		check("L01.3-3 L1", norm1(a), 5, 0)
		check("L01.3-3 RMS", rms(a), 1.732, 5e-4)
		four := []float64{2, 2, 2, 2}
		sixteen := make([]float64, 16)
		for i := range sixteen {
			sixteen[i] = 2
		}
		check("L01.3-3 L2 d=4", norm2(four), 4, 1e-12)
		check("L01.3-3 RMS d=4", rms(four), 2, 1e-12)
		check("L01.3-3 L2 d=16", norm2(sixteen), 8, 1e-12)
		check("L01.3-3 RMS d=16", rms(sixteen), 2, 1e-12)
	}
	{
		deg := math.Pi / 180
		want := map[float64]float64{0: 12, 60: 6, 90: 0, 120: -6, 180: -12}
		for _, th := range []float64{0, 60, 90, 120, 180} {
			check(fmt.Sprintf("L01.3-4 θ=%v°", th), 4*3*math.Cos(th*deg), want[th], 1e-9)
		}
		a := []float64{2, 0}
		b := []float64{3, 3}
		check("L01.3-4 алгебраически", dot(a, b), 6, 0)
		check("L01.3-4 ‖b‖", norm2(b), 4.243, 5e-4)
		check("L01.3-4 геометрически", norm2(a)*norm2(b)*math.Cos(45*deg), 6, 1e-9)
		check("L01.3-4 по округлённым", 2*4.243*0.707, 6.0, 0.01)
	}
	{
		a := []float64{1, 2, 2}
		b := []float64{4, 0, 3}
		check("L01.3-5 a·b", dot(a, b), 10, 0)
		check("L01.3-5 ‖a‖", norm2(a), 3, 1e-12)
		check("L01.3-5 ‖b‖", norm2(b), 5, 1e-12)
		check("L01.3-5 cos", cosSim(a, b), 0.667, 5e-4)
		check("L01.3-5 cos(a,5a)", cosSim(a, scale(5, a)), 1, 1e-12)
		check("L01.3-5 cos(a,−a)", cosSim(a, scale(-1, a)), -1, 1e-12)
		check("L01.3-5 cos(a,c)", cosSim(a, []float64{-2, 2, -1}), 0, 1e-12)
	}
	{
		q1, k1 := []float64{6, 8}, []float64{10, 0}
		q2, k2 := []float64{1, 0}, []float64{1, 0}
		check("L01.3-6 q1·k1", dot(q1, k1), 60, 0)
		check("L01.3-6 q2·k2", dot(q2, k2), 1, 0)
		check("L01.3-6 cos1", cosSim(q1, k1), 0.6, 1e-12)
		check("L01.3-6 cos2", cosSim(q2, k2), 1, 1e-12)
		check("L01.3-6 2q1·k1", dot(scale(2, q1), k1), 120, 0)
		check("L01.3-6 ‖q1‖", norm2(q1), 10, 1e-12)
		check("L01.3-6 ‖2q1‖", norm2(scale(2, q1)), 20, 1e-12)
		check("L01.3-6 cos(2q1,k1)", cosSim(scale(2, q1), k1), 0.6, 1e-12)
	}
	{
		a := []float64{1, 2}
		b := []float64{3, -1}
		s := add(a, b)
		check("L01.3-7 ‖a+b‖²", dot(s, s), 17, 0)
		check("L01.3-7 правая часть", dot(a, a)+2*dot(a, b)+dot(b, b), 17, 0)
		check("L01.3-7 a·b", dot(a, b), 1, 0)
	}

	// ===== 4. Матрица =====
	{
		a := [][]float64{{1, -2}, {0, 4}, {7, 3}}
		check("L01.4.1-1 a12", a[0][1], -2, 0)
		check("L01.4.1-1 a21", a[1][0], 0, 0)
		check("L01.4.1-1 a32", a[2][1], 3, 0)
		check("L01.4.1-1 чисел в X", 5*8, 40, 0)
	}
	{
		a := [][]float64{{1, 0, -2}, {3, 5, 4}}
		at := transpose(a)
		checkMat("L01.4.2-1 Aᵀ", at, [][]float64{{1, 3}, {0, 5}, {-2, 4}}, 0)
		check("L01.4.2-1 (Aᵀ)31", at[2][0], -2, 0)
		check("L01.4.2-1 (Aᵀ)12", at[0][1], 3, 0)
		checkMat("L01.4.2-1 (Aᵀ)ᵀ", transpose(at), a, 0)
		checkInts("L01.4.2-1 QKᵀ shape", bmmShape([]int{3, 2}, []int{2, 3}), []int{3, 3})
		checkInts("L01.4.2-1 QK shape", bmmShape([]int{3, 2}, []int{3, 2}), nil)
	}

	// ===== 5. Умножение матриц =====
	{
		checkInts("L01.5.1-1 (а)", bmmShape([]int{4, 3}, []int{3, 5}), []int{4, 5})
		checkInts("L01.5.1-1 (б)", bmmShape([]int{2, 3}, []int{2, 3}), nil)
		checkInts("L01.5.1-1 (в)", bmmShape([]int{1, 4}, []int{4, 1}), []int{1, 1})
		checkInts("L01.5.1-1 (г)", bmmShape([]int{4, 1}, []int{1, 4}), []int{4, 4})
		checkInts("L01.5.1-1 (д)", bmmShape([]int{6, 4}, []int{4, 6}), []int{6, 6})
		checkInts("L01.5.1-1 (е)", bmmShape([]int{6, 6}, []int{6, 3}), []int{6, 3})
		checkInts("L01.5.1-1 (ж) AB", bmmShape([]int{2, 5}, []int{5, 2}), []int{2, 2})
		checkInts("L01.5.1-1 (ж) BA", bmmShape([]int{5, 2}, []int{2, 5}), []int{5, 5})
	}
	a512 := [][]float64{{1, 2, 0}, {-1, 3, 2}}
	b512 := [][]float64{{2, 1}, {0, -1}, {4, 3}}
	{
		ab := matmul(a512, b512)
		checkMat("L01.5.1-2 AB", ab, [][]float64{{2, -1}, {6, 2}}, 0)
		ba := matmul(b512, a512)
		checkMat("L01.5.1-2 BA", ba, [][]float64{{1, 7, 2}, {1, -3, -2}, {1, 17, 6}}, 0)
	}
	{
		q := [][]float64{{1, 2}, {0, 1}}
		k := [][]float64{{2, 0}, {1, 1}}
		qk := matmul(q, transpose(k))
		checkMat("L01.5.1-3 QKᵀ", qk, [][]float64{{2, 3}, {0, 1}}, 0)
		checkMat("L01.5.1-3 KQᵀ", matmul(k, transpose(q)), [][]float64{{2, 0}, {3, 1}}, 0)
		qq := matmul(q, transpose(q))
		checkMat("L01.5.1-3 QQᵀ симметрична", qq, transpose(qq), 0)
		checkMat("L01.5.1-3 QQᵀ", qq, [][]float64{{5, 2}, {2, 1}}, 0)
	}
	{
		v := [][]float64{{4, 0}, {0, 8}}
		checkMat("L01.5.2-1 (а)", matmul([][]float64{{0.25, 0.75}}, v), [][]float64{{1, 6}}, 1e-12)
		v3 := [][]float64{{2, 0}, {0, 4}, {4, 4}}
		checkMat("L01.5.2-1 (б)", matmul([][]float64{{0.5, 0.25, 0.25}}, v3), [][]float64{{2, 2}}, 1e-12)
	}
	{
		a := [][]float64{{1, 2}, {0, 1}}
		b := [][]float64{{3, 1}, {1, 2}}
		o1 := outer([]float64{1, 0}, []float64{3, 1})
		o2 := outer([]float64{2, 1}, []float64{1, 2})
		checkMat("L01.5.2-2 слагаемое 1", o1, [][]float64{{3, 1}, {0, 0}}, 0)
		checkMat("L01.5.2-2 слагаемое 2", o2, [][]float64{{2, 4}, {1, 2}}, 0)
		checkMat("L01.5.2-2 сумма = AB", matAdd(o1, o2), matmul(a, b), 0)
		checkMat("L01.5.2-2 AB", matmul(a, b), [][]float64{{5, 5}, {1, 2}}, 0)
		uv := outer([]float64{2, -1, 3}, []float64{1, 4})
		checkMat("L01.5.2-2 (б) uvᵀ", uv, [][]float64{{2, 8}, {-1, -4}, {3, 12}}, 0)
		check("L01.5.2-2 (б) ранг", float64(rank(uv)), 1, 0)
	}
	{
		at := transpose(matmul(a512, b512))
		checkMat("L01.5.3-1 (AB)ᵀ", at, [][]float64{{2, 6}, {-1, 2}}, 0)
		checkMat("L01.5.3-1 BᵀAᵀ", matmul(transpose(b512), transpose(a512)), at, 0)
		checkInts("L01.5.3-1 AᵀBᵀ shape", bmmShape([]int{3, 2}, []int{2, 3}), []int{3, 3})
	}
	{
		cost := func(n, k, p float64) float64 { return 2 * n * k * p }
		abc := cost(200, 4, 200) + cost(200, 200, 4)
		a_bc := cost(4, 200, 4) + cost(200, 4, 4)
		check("L01.5.3-2 AB", cost(200, 4, 200), 320000, 0)
		check("L01.5.3-2 (AB)C", abc, 640000, 0)
		check("L01.5.3-2 BC", cost(4, 200, 4), 6400, 0)
		check("L01.5.3-2 A(BC)", a_bc, 12800, 0)
		check("L01.5.3-2 отношение", abc/a_bc, 50, 1e-12)
		T, d := 1024.0, 64.0
		qkv1 := cost(T, d, T) + cost(T, T, d)
		qkv2 := cost(d, T, d) + cost(T, d, d)
		check("L01.5.3-2 (QKᵀ)V", qkv1, 268435456, 0)
		check("L01.5.3-2 QKᵀ", cost(T, d, T), 134217728, 0)
		check("L01.5.3-2 KᵀV", cost(d, T, d), 8388608, 0)
		check("L01.5.3-2 Q(KᵀV)", qkv2, 16777216, 0)
		check("L01.5.3-2 отношение attention", qkv1/qkv2, 16, 1e-12)
	}

	// ===== 6. Матрица как преобразование =====
	{
		x := []float64{1, 2, -1}
		w := [][]float64{{1, 0}, {2, 1}, {0, 3}}
		checkMat("L01.6-1 y", [][]float64{vecMat(x, w)}, [][]float64{{5, -1}}, 0)
		best, arg := math.Inf(-1), -1
		for i := range 3 {
			e := make([]float64, 3)
			e[i] = 1
			if y := vecMat(e, w)[1]; y > best {
				best, arg = y, i
			}
		}
		check("L01.6-1 (в) номер лучшего eᵢ", float64(arg+1), 3, 0)
		check("L01.6-1 (в) y2", best, 3, 0)
	}
	{
		checkMat("L01.6-2 (а)", [][]float64{vecMat([]float64{2, 4}, [][]float64{{3, 0}, {0, 0.5}})}, [][]float64{{6, 2}}, 0)
		checkMat("L01.6-2 (б)", [][]float64{vecMat([]float64{5, -1}, [][]float64{{0, 1}, {1, 0}})}, [][]float64{{-1, 5}}, 0)
		checkMat("L01.6-2 (в)", [][]float64{vecMat([]float64{1, 2}, [][]float64{{0, 1}, {-1, 0}})}, [][]float64{{-2, 1}}, 0)
		p := [][]float64{{1, 0}, {0, 0}}
		checkMat("L01.6-2 (г) P²=P", matmul(p, p), p, 0)
		checkMat("L01.6-2 (г) xP", [][]float64{vecMat([]float64{3, 7}, p)}, [][]float64{{3, 0}}, 0)
		m := [][]float64{{2, 0}, {0, 0}}
		checkMat("L01.6-2 (г) M²", matmul(m, m), [][]float64{{4, 0}, {0, 0}}, 0)
		x1 := vecMat([]float64{3, 7}, m)
		checkMat("L01.6-2 (г) [3,7]M", [][]float64{x1}, [][]float64{{6, 0}}, 0)
		checkMat("L01.6-2 (г) [3,7]MM", [][]float64{vecMat(x1, m)}, [][]float64{{12, 0}}, 0)
		check("L01.6-2 (в) длина² после поворота", dot([]float64{-2, 1}, []float64{-2, 1}), 5, 0)
	}
	r63 := [][]float64{{0.6, 0.8}, {-0.8, 0.6}}
	{
		checkMat("L01.6-3 RᵀR", matmul(transpose(r63), r63), [][]float64{{1, 0}, {0, 1}}, 1e-12)
		x1 := vecMat([]float64{5, 0}, r63)
		checkMat("L01.6-3 [5,0]R", [][]float64{x1}, [][]float64{{3, 4}}, 1e-12)
		check("L01.6-3 длина [5,0]R", norm2(x1), 5, 1e-12)
		x2 := vecMat([]float64{1, 2}, r63)
		checkMat("L01.6-3 [1,2]R", [][]float64{x2}, [][]float64{{-1, 2}}, 1e-12)
		check("L01.6-3 ‖[1,2]R‖²", dot(x2, x2), 5, 1e-12)
	}
	{
		x, y := []float64{1, 2}, []float64{3, -1}
		xr, yr := vecMat(x, r63), vecMat(y, r63)
		checkMat("L01.6-4 yR", [][]float64{yr}, [][]float64{{2.6, 1.8}}, 1e-12)
		check("L01.6-4 (xR)·(yR)", dot(xr, yr), 1, 1e-12)
		check("L01.6-4 x·y", dot(x, y), 1, 0)
		checkMat("L01.6-4 RRᵀ", matmul(r63, transpose(r63)), [][]float64{{1, 0}, {0, 1}}, 1e-12)
	}
	{
		x := []float64{3, 4}
		ms := map[string][][]float64{
			"S": {{2, 0}, {0, 2}},
			"F": {{0, 1}, {1, 0}},
			"D": {{1, 0}, {0, -1}},
			"W": {{1, 1}, {0, 1}},
		}
		wantLen := map[string]float64{"S": 10, "F": 5, "D": 5, "W": 7.616}
		wantOrth := map[string]bool{"S": false, "F": true, "D": true, "W": false}
		for _, name := range []string{"S", "F", "D", "W"} {
			m := ms[name]
			g := matmul(transpose(m), m)
			orth := math.Abs(g[0][0]-1) < 1e-12 && math.Abs(g[1][1]-1) < 1e-12 && math.Abs(g[0][1]) < 1e-12
			o := 0.0
			if orth {
				o = 1
			}
			w := 0.0
			if wantOrth[name] {
				w = 1
			}
			check("L01.6-5 ортогональна "+name, o, w, 0)
			check("L01.6-5 длина [3,4]"+name, norm2(vecMat(x, m)), wantLen[name], 5e-4)
		}
		checkMat("L01.6-5 SᵀS", matmul(transpose(ms["S"]), ms["S"]), [][]float64{{4, 0}, {0, 4}}, 0)
		checkMat("L01.6-5 WᵀW", matmul(transpose(ms["W"]), ms["W"]), [][]float64{{1, 1}, {1, 2}}, 0)
	}
	{
		w := [][]float64{{1, -2}, {-3, 6}}
		check("L01.6-6 (а) ранг", float64(rank(w)), 1, 0)
		checkMat("L01.6-6 (а) y при x=[2,1]", [][]float64{vecMat([]float64{2, 1}, w)}, [][]float64{{-1, 2}}, 0)
		m := [][]float64{{1, 2, 3}, {2, 4, 6}, {1, 0, 1}}
		check("L01.6-6 (б) ранг", float64(rank(m)), 2, 0)
		d, r := 2048.0, 16.0
		check("L01.6-6 (в) LoRA", 2*d*r, 65536, 0)
		check("L01.6-6 (в) полная", d*d, 4194304, 0)
		check("L01.6-6 (в) отношение", d*d/(2*d*r), 64, 0)
	}
	{
		a := [][]float64{{5, 3}, {3, 5}}
		s1, s2 := singular2(a)
		check("L01.6-7 σ1", s1, 8, 1e-9)
		check("L01.6-7 σ2", s2, 2, 1e-9)
		r := 1 / math.Sqrt2
		u1 := []float64{r, r}
		u2 := []float64{r, -r}
		a1 := matScale(8, outer(u1, u1))
		checkMat("L01.6-7 A1", a1, [][]float64{{4, 4}, {4, 4}}, 1e-12)
		a2 := matScale(2, outer(u2, u2))
		checkMat("L01.6-7 сумма = A", matAdd(a1, a2), a, 1e-12)
		check("L01.6-7 ‖A − A1‖_F", frobenius(matAdd(a, matScale(-1, a1))), 2, 1e-12)
		check("L01.6-7 ‖v1ᵀA‖", norm2(vecMat(u1, a)), 8, 1e-12)
		check("L01.6-7 2^10", math.Pow(2, 10), 1024, 0)
		check("L01.6-7 0.5^10", math.Pow(0.5, 10), 0.000977, 5e-7)
	}
	{
		d := [][]float64{{3, 0}, {0, -2}}
		s1, s2 := singular2(d)
		check("L01.6-8 σ1(D)", s1, 3, 1e-12)
		check("L01.6-8 σ2(D)", s2, 2, 1e-12)
		sum := matAdd(matScale(3, outer([]float64{1, 0}, []float64{1, 0})),
			matScale(2, outer([]float64{0, 1}, []float64{0, -1})))
		checkMat("L01.6-8 разложение D", sum, d, 0)
		n := [][]float64{{0, 2}, {0, 0}}
		n1, n2 := singular2(n)
		check("L01.6-8 σ1(N)", n1, 2, 1e-12)
		check("L01.6-8 σ2(N)", n2, 0, 1e-12)
		checkMat("L01.6-8 разложение N", matScale(2, outer([]float64{1, 0}, []float64{0, 1})), n, 0)
		check("L01.6-8 ‖[1,0]N‖", norm2(vecMat([]float64{1, 0}, n)), 2, 0)
	}

	// ===== 7. Тензоры =====
	{
		B, T, C, h, V := 4, 16, 64, 8, 100
		check("L01.7.1-1 d_head", float64(C/h), 8, 0)
		check("L01.7.1-1 элементов скоров", float64(numel([]int{B, h, T, T})), 8192, 0)
		check("L01.7.1-1 элементов логитов", float64(numel([]int{B, T, V})), 6400, 0)
		ones := make([][]float64, 64)
		for i := range ones {
			ones[i] = make([]float64, 64)
			for j := range ones[i] {
				ones[i][j] = 1
			}
		}
		check("L01.7.1-1 ранг матрицы единиц", float64(rank(ones)), 1, 0)
	}
	{
		sh := []int{3, 4, 5}
		st := rowMajorStrides(sh)
		checkInts("L01.7.2-1 strides", st, []int{20, 5, 1})
		check("L01.7.2-1 (а) адрес (2,1,3)", float64(offset(0, []int{2, 1, 3}, st)), 48, 0)
		check("L01.7.2-1 (б) адрес (2,3,4)", float64(offset(0, []int{2, 3, 4}, st)), 59, 0)
		checkInts("L01.7.2-1 (в) индекс по адресу 37", unravel(37, sh), []int{1, 3, 2})
		m := rowMajorStrides([]int{3, 4})
		check("L01.7.2-1 (г) строка 2, j=3", float64(offset(2*m[0], []int{3}, []int{m[1]})), 11, 0)
		check("L01.7.2-1 (г) столбец 1, i=2", float64(offset(1*m[1], []int{2}, []int{m[0]})), 9, 0)
	}
	{
		buf := []float64{10, 20, 30, 40, 50, 60}
		st := []int{3, 1}
		check("L01.7.3-1 (а) A[1][2]", buf[offset(0, []int{1, 2}, st)], 60, 0)
		stT := []int{st[1], st[0]}
		check("L01.7.3-1 (б) Aᵀ[2][1]", buf[offset(0, []int{2, 1}, stT)], 60, 0)
		check("L01.7.3-1 (б) Aᵀ[1][0]", buf[offset(0, []int{1, 0}, stT)], 20, 0)
		s3 := rowMajorStrides([]int{2, 3, 4})
		sh3T := []int{4, 3, 2}
		st3T := []int{s3[2], s3[1], s3[0]}
		checkInts("L01.7.3-1 (в) strides после Transpose(0,2)", st3T, []int{1, 4, 12})
		_ = sh3T
		check("L01.7.3-1 (в) адрес (3,2,1)", float64(offset(0, []int{3, 2, 1}, st3T)), 23, 0)
		check("L01.7.3-1 (в) = адрес (1,2,3)", float64(offset(0, []int{1, 2, 3}, s3)), 23, 0)
		var cont []float64
		for i := range 3 {
			for j := range 2 {
				cont = append(cont, buf[offset(0, []int{i, j}, stT)])
			}
		}
		checkMat("L01.7.3-1 (г) Contiguous()", [][]float64{cont}, [][]float64{{10, 40, 20, 50, 30, 60}}, 0)
	}
	{
		stT := []int{1, 3}
		checkInts("L01.7.3-2 row-major strides (3,2)", rowMajorStrides([]int{3, 2}), []int{2, 1})
		var offs []int
		for i := range 3 {
			for j := range 2 {
				offs = append(offs, offset(0, []int{i, j}, stT))
			}
		}
		checkInts("L01.7.3-2 адреса Aᵀ по порядку", offs, []int{0, 3, 1, 4, 2, 5})
	}
	{
		sh := []int{2, 3, 4}
		checkInts("L01.7.4-1 (а)", reshape(sh, []int{4, -1}), []int{4, 6})
		checkInts("L01.7.4-1 (б)", reshape(sh, []int{-1, 8}), []int{3, 8})
		checkInts("L01.7.4-1 (в)", reshape(sh, []int{2, -1, 2}), []int{2, 6, 2})
		checkInts("L01.7.4-1 (г)", reshape(sh, []int{5, -1}), nil)
		checkInts("L01.7.4-1 (д) strides (4,6)", rowMajorStrides([]int{4, 6}), []int{6, 1})
		off := offset(0, []int{2, 5}, rowMajorStrides([]int{4, 6}))
		check("L01.7.4-1 (д) адрес", float64(off), 17, 0)
		checkInts("L01.7.4-1 (д) индекс в (2,3,4)", unravel(off, sh), []int{1, 1, 1})
	}
	{
		st := rowMajorStrides([]int{1, 3, 2, 2})
		checkInts("L01.7.4-2 strides (1,3,2,2)", st, []int{12, 4, 2, 1})
		stT := []int{st[0], st[2], st[1], st[3]}
		checkInts("L01.7.4-2 strides после transpose(1,2)", stT, []int{12, 2, 4, 1})
		off := offset(0, []int{0, 1, 2, 0}, stT)
		check("L01.7.4-2 адрес [0][1][2][0]", float64(off), 10, 0)
		checkInts("L01.7.4-2 это x[t][c]", unravel(off, []int{3, 4}), []int{2, 2})
		var offs []int
		for t := range 3 {
			for c := range 2 {
				offs = append(offs, offset(0, []int{0, 1, t, c}, stT))
			}
		}
		checkInts("L01.7.4-2 (б) адреса головы 1", offs, []int{2, 3, 6, 7, 10, 11})
	}
	{
		checkInts("L01.7.5-1 (а)", broadcast([]int{4, 3}, []int{3}), []int{4, 3})
		checkInts("L01.7.5-1 (б)", broadcast([]int{4, 3}, []int{4}), nil)
		checkInts("L01.7.5-1 (в)", broadcast([]int{4, 1}, []int{1, 5}), []int{4, 5})
		checkInts("L01.7.5-1 (г)", broadcast([]int{2, 1, 3}, []int{4, 1}), []int{2, 4, 3})
		checkInts("L01.7.5-1 (д)", broadcast([]int{5}, []int{5, 1}), []int{5, 5})
		checkInts("L01.7.5-1 (е)", broadcast([]int{2, 3, 4}, []int{3, 1}), []int{2, 3, 4})
		checkInts("L01.7.5-1 (ж)", broadcast([]int{2, 3}, []int{3, 2}), nil)
		check("L01.7.5-1 (з) адрес (2,1)", float64(offset(0, []int{2, 1}, []int{0, 1})), 1, 0)
	}
	{
		pred := []float64{1, 2, 3}
		target := []float64{1, 2, 3} // столбец (3, 1)
		checkInts("L01.7.5-2 shape", broadcast([]int{3}, []int{3, 1}), []int{3, 3})
		d := make([][]float64, 3)
		var s float64
		for i := range 3 {
			d[i] = make([]float64, 3)
			for j := range 3 {
				d[i][j] = pred[j] - target[i]
				s += d[i][j] * d[i][j]
			}
		}
		checkMat("L01.7.5-2 матрица разностей", d, [][]float64{{0, 1, 2}, {-1, 0, 1}, {-2, -1, 0}}, 0)
		check("L01.7.5-2 сумма квадратов", s, 12, 0)
		check("L01.7.5-2 «MSE» по 3×3", s/9, 1.333, 5e-4)
		var mse float64
		for i := range 3 {
			mse += (pred[i] - target[i]) * (pred[i] - target[i]) / 3
		}
		check("L01.7.5-2 настоящее MSE", mse, 0, 0)
	}
	{
		checkInts("L01.7.6-1 (а)", bmmShape([]int{2, 4, 5, 8}, []int{2, 4, 8, 5}), []int{2, 4, 5, 5})
		check("L01.7.6-1 (а) умножений", 2*4, 8, 0)
		checkInts("L01.7.6-1 (б)", bmmShape([]int{3, 10, 16}, []int{16, 32}), []int{3, 10, 32})
		checkInts("L01.7.6-1 (в)", bmmShape([]int{2, 1, 5, 8}, []int{1, 4, 8, 6}), []int{2, 4, 5, 6})
		check("L01.7.6-1 (в) умножений", 2*4, 8, 0)
		checkInts("L01.7.6-1 (г)", bmmShape([]int{2, 3, 4}, []int{2, 5, 4}), nil)
	}

	// ===== 8. √d_k =====
	{
		xs := []float64{0, 1, 2}
		ps := []float64{0.25, 0.5, 0.25}
		var e, e2 float64
		for i := range xs {
			e += xs[i] * ps[i]
			e2 += xs[i] * xs[i] * ps[i]
		}
		v := e2 - e*e
		check("L01.8-1 E[X]", e, 1, 0)
		check("L01.8-1 E[X²]", e2, 1.5, 0)
		check("L01.8-1 Var(X)", v, 0.5, 1e-12)
		var ey, ey2 float64
		for i := range xs {
			ey += (xs[i] - 1) * ps[i]
			ey2 += (xs[i] - 1) * (xs[i] - 1) * ps[i]
		}
		check("L01.8-1 Var(X−1)", ey2-ey*ey, 0.5, 1e-12)
		var e3, e32 float64
		for i := range xs {
			e3 += 3 * xs[i] * ps[i]
			e32 += 9 * xs[i] * xs[i] * ps[i]
		}
		check("L01.8-1 Var(3X)", e32-e3*e3, 4.5, 1e-12)
		check("L01.8-1 Var(X+Z)", v+2, 2.5, 1e-12)
		check("L01.8-1 Var(X−Z)", v+(-1)*(-1)*2, 2.5, 1e-12)
		check("L01.8-1 σ", math.Sqrt(v), 0.707, 5e-4)
		check("L01.8-1 2σ", 2*math.Sqrt(v), 1.414, 5e-4)
	}
	{
		d, sq, sk := 64.0, 0.25, 0.25
		v := d * sq * sk
		check("L01.8-2 Var(s)", v, 4, 1e-12)
		check("L01.8-2 σ(s)", math.Sqrt(v), 2, 1e-12)
		check("L01.8-2 делитель √d·σq·σk", math.Sqrt(d)*math.Sqrt(sq)*math.Sqrt(sk), 2, 1e-12)
		// Монте-Карло-независимая проверка формулы перебором: qᵢ = ±σq, kᵢ = ±σk, d = 3.
		sigQ, sigK := 0.5, 3.0
		var m1, m2 float64
		n := 0
		for mask := 0; mask < 1<<6; mask++ {
			var s float64
			for i := range 3 {
				qi, ki := sigQ, sigK
				if mask>>(2*i)&1 == 1 {
					qi = -qi
				}
				if mask>>(2*i+1)&1 == 1 {
					ki = -ki
				}
				s += qi * ki
			}
			m1 += s
			m2 += s * s
			n++
		}
		m1 /= float64(n)
		m2 /= float64(n)
		check("L01.8-2 перебор d=3 σq=0.5 σk=3: Var", m2-m1*m1, 3*0.25*9, 1e-12)
	}
	{
		counts := map[float64]int{}
		var m1, m2 float64
		for mask := 0; mask < 1<<3; mask++ {
			var s float64
			for i := range 3 {
				if mask>>i&1 == 1 {
					s++
				} else {
					s--
				}
			}
			counts[s]++
			m1 += s / 8
			m2 += s * s / 8
		}
		check("L01.8-3 P(s=3)", float64(counts[3])/8, 0.125, 0)
		check("L01.8-3 P(s=1)", float64(counts[1])/8, 0.375, 0)
		check("L01.8-3 P(s=−1)", float64(counts[-1])/8, 0.375, 0)
		check("L01.8-3 P(s=−3)", float64(counts[-3])/8, 0.125, 0)
		check("L01.8-3 E[s]", m1, 0, 0)
		check("L01.8-3 Var(s)", m2-m1*m1, 3, 1e-12)
		check("L01.8-3 P(|s|=3)", float64(counts[3]+counts[-3])/8, 0.25, 0)
	}
	{
		d := 64.0
		check("L01.8-4 σ(s)", math.Sqrt(d), 8, 0)
		check("L01.8-4 Var(s/d)", d/(d*d), 1.0/64, 1e-15)
		check("L01.8-4 σ(s/d)", math.Sqrt(d)/d, 0.125, 0)
		p := softmax([]float64{0.25, -0.25})
		check("L01.8-4 softmax [0.25,−0.25]", p[0], 0.62, 5e-3)
		check("L01.8-4 p2 при [0.25,−0.25]", p[1], 0.378, 5e-4)
		check("L01.8-4 p2 при [2,−2]", softmax([]float64{2, -2})[1], 0.018, 5e-4)
		check("L01.8-4 по константе", 1/(1+0.607), 0.622, 5e-4)
		p2 := softmax([]float64{2, -2})
		check("L01.8-4 softmax [2,−2]", p2[0], 0.982, 5e-4)
		check("L01.8-4 по константе e^−4", 1/(1+0.0183), 0.982, 5e-4)
	}
	{
		ln3 := math.Log(3)
		p := softmax([]float64{4 * ln3, 0, 0})
		check("L01.8-5 exp(4 ln3)", math.Exp(4*ln3), 81, 1e-9)
		check("L01.8-5 p1 без масштаба", p[0], 0.9759, 5e-5)
		check("L01.8-5 p2 без масштаба", p[1], 0.0120, 5e-5)
		ps := softmax([]float64{2 * ln3, 0, 0})
		check("L01.8-5 p1 с масштабом", ps[0], 0.818, 5e-4)
		check("L01.8-5 p2 с масштабом", ps[1], 0.0909, 5e-5)
		g1, g1s := p[0]*(1-p[0]), ps[0]*(1-ps[0])
		g2, g2s := p[1]*(1-p[1]), ps[1]*(1-ps[1])
		check("L01.8-5 p1(1−p1) без", g1, 0.0235, 5e-5)
		check("L01.8-5 p1(1−p1) с", g1s, 0.1488, 5e-5)
		check("L01.8-5 p2(1−p2) без", g2, 0.0119, 5e-5)
		check("L01.8-5 p2(1−p2) с", g2s, 0.0826, 5e-5)
		check("L01.8-5 отношение p1", g1s/g1, 6.33, 5e-3)
		check("L01.8-5 отношение p2", g2s/g2, 6.94, 5e-3)
		check("L01.8-5 4·ln3", 4*1.099, 4.396, 1e-9)
	}
	{
		q := []float64{2, 4, 0, 2}
		k := []float64{1, 1, 3, 1}
		check("L01.8-6 (а) q·k/√d", dot(q, k)/2, 4, 0)
		check("L01.8-6 (а) (q/2)·k", dot(scale(0.5, q), k), 4, 0)
		for _, d := range []int{4, 16, 64} {
			ones := make([]float64, d)
			for i := range ones {
				ones[i] = 1
			}
			s := dot(ones, ones)
			fd := float64(d)
			check(fmt.Sprintf("L01.8-6 (б) d=%d q·k", d), s, fd, 0)
			check(fmt.Sprintf("L01.8-6 (б) d=%d /√d", d), s/math.Sqrt(fd), math.Sqrt(fd), 1e-12)
			check(fmt.Sprintf("L01.8-6 (б) d=%d /d", d), s/fd, 1, 0)
		}
		qq := []float64{3, -3, 3, -3}
		check("L01.8-6 (в) RMS", rms(qq), 3, 1e-12)
		checkMat("L01.8-6 (в) q/RMS", [][]float64{scale(1/rms(qq), qq)}, [][]float64{{1, -1, 1, -1}}, 1e-12)
	}

	// ===== 9. FLOPs, память, roofline =====
	{
		n, k, p := 64.0, 128.0, 32.0
		check("L01.9-1 2nkp", 2*n*k*p, 524288, 0)
		check("L01.9-1 точно", n*p*(k+k-1), 522240, 0)
		check("L01.9-1 относительная разница, %", (2*n*k*p-n*p*(2*k-1))/(2*n*k*p)*100, 0.39, 5e-3)
	}
	{
		T, dh, h, L := 2048.0, 128.0, 16.0, 16.0
		N := math.Pow(2, 30)
		head := 2 * T * dh * T
		check("L01.9-2 (а) QKᵀ одна голова", head, 1073741824, 0)
		att := 2 * head * h * L
		check("L01.9-2 (б) QKᵀ+AV всего", att, math.Pow(2, 39), 0)
		check("L01.9-2 (б) ≈", att, 5.5e11, 0.01e11)
		check("L01.9-2 (б) голова+слой", 2*head, math.Pow(2, 31), 0)
		w := 2 * N * T
		check("L01.9-2 (в) на веса", w, math.Pow(2, 42), 0)
		check("L01.9-2 (в) ≈", w, 4.4e12, 0.01e12)
		check("L01.9-2 (в) доля, %", att/w*100, 12.5, 0)
		tstar := N / (2 * dh * h * L)
		check("L01.9-2 (г) T*", tstar, 16384, 0)
		attAt := func(t float64) float64 { return 4 * t * t * dh * h * L }
		check("L01.9-2 (г) проверка равенства", attAt(tstar), 2*N*tstar, 0)
	}
	{
		T := 8192.0
		check("L01.9-3 (а) байт на голову", T*T*4, 268435456, 0)
		check("L01.9-3 (а) МиБ", T*T*4/(1<<20), 256, 0)
		check("L01.9-3 (а) 32 головы, ГиБ", 32*T*T*4/(1<<30), 8, 0)
		check("L01.9-3 (а) чисел", T*T, 67108864, 0)
		check("L01.9-3 (а) 32 головы, МиБ", 32*T*T*4/(1<<20), 8192, 0)
		check("L01.9-3 (в) окно 1024", (2*T*T*128)/(2*T*1024*128), 8, 0)
	}
	{
		check("L01.9-4 (а) float32 в 128 Б", 128/4, 32, 0)
		check("L01.9-4 (а) bf16 в 128 Б", 128/2, 64, 0)
		check("L01.9-4 (а) float32 в 64 Б", 64/4, 16, 0)
		check("L01.9-4 (б) шаг, байт", 1024*4, 4096, 0)
		check("L01.9-4 (б) полезная доля, %", 4.0/128*100, 3.125, 0)
		check("L01.9-4 (в) GFLOP/s, 1 акк.", 2.0/4*3e9/1e9, 1.5, 1e-12)
		check("L01.9-4 (в) GFLOP/s, 4 акк.", 4*2.0/4*3e9/1e9, 6, 1e-12)
		check("L01.9-4 (в) FLOP/такт, 1 акк.", 2.0/4, 0.5, 0)
		check("L01.9-4 (в) FLOP/такт, 4 акк.", 4*2.0/4, 2, 0)
	}
	{
		peak, bw := 100e12, 2e12
		check("L01.9-5 (а) I*", peak/bw, 50, 0)
		d := 2048.0
		fl := 2 * d * d
		by := 2 * d * d
		check("L01.9-5 (б) FLOP", fl, 8388608, 0)
		check("L01.9-5 (б) байты", by, 8388608, 0)
		check("L01.9-5 (б) I", fl/by, 1, 0)
		check("L01.9-5 (б) время счёта, нс", fl/peak*1e9, 83.9, 0.05)
		check("L01.9-5 (б) время памяти, мкс", by/bw*1e6, 4.19, 0.005)
		check("L01.9-5 (б) доля ожидания, %", (1-(fl/peak)/(by/bw))*100, 98, 0.05)
		fl2 := 2 * d * d * d
		by2 := 3 * 2 * d * d
		check("L01.9-5 (в) FLOP", fl2, 1.718e10, 0.001e10)
		check("L01.9-5 (в) байты", by2, 25165824, 0)
		check("L01.9-5 (в) I", fl2/by2, 682.7, 0.05)
		check("L01.9-5 (в) время счёта, мкс", fl2/peak*1e6, 172, 0.5)
		check("L01.9-5 (в) время памяти, мкс", by2/bw*1e6, 12.6, 0.05)
	}
	{
		d := 2048.0
		I := func(b float64) float64 { return 2 * b * d * d / (2*d*d + 4*b*d) }
		check("L01.9-6 (б) I(50)", I(50), 47.67, 0.005)
		check("L01.9-6 (б) порог B", 50*d/(d-100), 52.57, 0.005)
		minB := 0
		for b := 1; ; b++ {
			if I(float64(b)) >= 50 {
				minB = b
				break
			}
		}
		check("L01.9-6 (б) минимальный B", float64(minB), 53, 0)
		check("L01.9-6 (б) I(53)", I(53), 50.39, 0.005)
		check("L01.9-6 (в) I(1)", I(1), 0.999, 5e-4)
		check("L01.9-6 (в) I(8)", I(8), 7.94, 0.005)
		check("L01.9-6 (в) I(64)", I(64), 60.24, 0.005)
	}
	{
		n := math.Pow(2, 24)
		check("L01.9-7 (а) I", n/(12*n), 0.0833, 5e-5)
		check("L01.9-7 (б) байты", 12*n, 201326592, 0)
		check("L01.9-7 (б) время памяти, мкс", 12*n/2e12*1e6, 100.7, 0.05)
		check("L01.9-7 (б) время счёта, мкс", n/100e12*1e6, 0.168, 5e-4)
		check("L01.9-7 (б) отношение", (12*n/2e12)/(n/100e12), 600, 1e-9)
		check("L01.9-7 (в) ускорение int4 vs bf16", 2/0.5, 4, 0)
	}

	// ===== 10. float32, fp16, bf16 =====
	{
		check("L01.10-1 (а) шаг float32", stepAt(1, 23), 1.2e-7, 0.05e-7)
		check("L01.10-1 (а) шаг fp16", stepAt(1, 10), 9.8e-4, 0.05e-4)
		check("L01.10-1 (а) шаг bf16", stepAt(1, 7), 7.8e-3, 0.05e-3)
		check("L01.10-1 (б) знаков float32", 23*0.301, 6.92, 0.005)
		check("L01.10-1 (б) знаков fp16", 10*0.301, 3.01, 0.005)
		check("L01.10-1 (б) знаков bf16", 7*0.301, 2.11, 0.005)
		check("L01.10-1 (в) шаг fp16 у 1000", stepAt(1000, 10), 0.5, 0)
		check("L01.10-1 (в) fp16(1000.3)", roundMant(1000.3, 10), 1000.5, 0)
		check("L01.10-1 (г) шаг float32 у 5·10⁷", stepAt(5e7, 23), 4, 0)
		// независимая проверка шага: следующий float32 после 5e7
		check("L01.10-1 (г) Nextafter", float64(math.Nextafter32(5e7, 1e9))-5e7, 4, 0)
	}
	{
		check("L01.10-2 (а) bf16(1+0.002)", float64(bf16(f32one+bf16(0.002))), 1, 0)
		check("L01.10-2 (а) bf16(1+0.006)", float64(bf16(f32one+bf16(0.006))), 1.0078125, 0)
		check("L01.10-2 (а) следующий bf16", 1+2*stepAt(1, 7), 1.015625, 0)
		big := f32big
		r1 := (big + f32one) - big
		r2 := (big + f32three) - big
		r3 := (big - big) + f32three
		check("L01.10-2 (б) (5e7+1)−5e7", float64(r1), 0, 0)
		check("L01.10-2 (б) (5e7+3)−5e7", float64(r2), 4, 0)
		check("L01.10-2 (б) (5e7−5e7)+3", float64(r3), 3, 0)
		check("L01.10-2 (б) float32(5e7+3)", float64(big+f32three), 50000004, 0)
	}
	{
		check("L01.10-3 fp16 max", fp16Max, 65504, 0)
		over := 0.0
		if 300.0*300.0 > fp16Max {
			over = 1
		}
		check("L01.10-3 (а) 300² > max fp16", over, 1, 0)
		check("L01.10-3 (б) шаг bf16 у 90000", stepAt(90000, 7), 512, 0)
		check("L01.10-3 (б) 90000/512", 90000.0/512, 175.78, 0.005)
		check("L01.10-3 (б) bf16(90000) по формуле", roundMant(90000, 7), 90112, 0)
		check("L01.10-3 (б) bf16(90000) по битам", float64(bf16(90000)), 90112, 0)
		check("L01.10-3 (б) относительная ошибка, %", (90112.0-90000)/90000*100, 0.124, 5e-4)
		check("L01.10-3 (в) fp16(100·100)", roundMant(10000, 10), 10000, 0)
	}
	{
		acc := bf16(f32one)
		add := bf16(0.003)
		var acc32 float32 = 1
		var add32 float32 = 0.003
		for range 100 {
			acc = bf16(acc + add)
			acc32 += add32
		}
		check("L01.10-4 (а) сумма в bf16", float64(acc), 1, 0)
		check("L01.10-4 (а) сумма в float32", float64(acc32), 1.3, 1e-5)
		check("L01.10-4 (б) половина шага bf16", stepAt(1, 7)/2, 0.0039, 5e-5)
		check("L01.10-4 (б) bf16(1+0.004)", float64(bf16(f32one+bf16(0.004))), 1.0078125, 0)
	}

	fmt.Printf("\n%d/%d OK\n", total-failed, total)
	if failed > 0 {
		os.Exit(1)
	}
}

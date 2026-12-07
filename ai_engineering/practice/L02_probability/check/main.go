// Command check пересчитывает числовые ответы и контрольные точки из solutions.md к L02
// независимо от решений и сравнивает их с числами, записанными в solutions.md.
//
// Запуск из корня репозитория: go run ./ai_engineering/practice/L02_probability/check
package main

import (
	"fmt"
	"math"
	"os"
	"sort"
	"strings"
	"unicode/utf8"
)

var total, failed int

// check сравнивает вычисленное got с числом want из solutions.md с допуском tol.
func check(id string, got, want, tol float64) {
	total++
	ok := !math.IsNaN(got)
	if math.IsInf(want, 0) {
		ok = ok && got == want
	} else {
		ok = ok && math.Abs(got-want) <= tol
	}
	if !ok {
		failed++
		fmt.Printf("FAIL %s got=%.10g want=%.10g\n", id, got, want)
		return
	}
	fmt.Printf("OK  %s\n", id)
}

// checkInt сравнивает целые значения (номера токенов, счётчики).
func checkInt(id string, got, want int) { check(id, float64(got), float64(want), 0) }

func log2(x float64) float64 { return math.Log2(x) }

// entropy в основании b; слагаемые с p = 0 пропускаются (0·log 0 = 0).
func entropy(p []float64, b float64) float64 {
	h := 0.0
	for _, v := range p {
		if v > 0 {
			h -= v * math.Log(v) / math.Log(b)
		}
	}
	return h
}

// crossEntropy H(p, q) в основании b; +Inf, если p > 0 при q = 0.
func crossEntropy(p, q []float64, b float64) float64 {
	h := 0.0
	for i, v := range p {
		if v == 0 {
			continue
		}
		if q[i] == 0 {
			return math.Inf(1)
		}
		h -= v * math.Log(q[i]) / math.Log(b)
	}
	return h
}

// kl считает D_KL(p ‖ q) прямо по формуле Σ p ln(p/q), не через разность.
func kl(p, q []float64, b float64) float64 {
	d := 0.0
	for i, v := range p {
		if v == 0 {
			continue
		}
		if q[i] == 0 {
			return math.Inf(1)
		}
		d += v * math.Log(v/q[i]) / math.Log(b)
	}
	return d
}

func softmax(z []float64) []float64 {
	m := math.Inf(-1)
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

func scale(z []float64, c float64) []float64 {
	out := make([]float64, len(z))
	for i, v := range z {
		out[i] = v * c
	}
	return out
}

func lse(z []float64) float64 {
	m := math.Inf(-1)
	for _, v := range z {
		m = math.Max(m, v)
	}
	s := 0.0
	for _, v := range z {
		s += math.Exp(v - m)
	}
	return m + math.Log(s)
}

func cdf(p []float64) []float64 {
	f := make([]float64, len(p))
	c := 0.0
	for i, v := range p {
		c += v
		f[i] = c
	}
	return f
}

// inverseCDF — первый i с F_i > u (линейный проход).
func inverseCDF(f []float64, u float64) int {
	for i, v := range f {
		if v > u {
			return i
		}
	}
	return len(f) - 1
}

// binarySearch возвращает ответ и число сравнений, как трассировка в 9.5.
func binarySearch(f []float64, u float64) (int, int) {
	lo, hi, cmps := 0, len(f), 0
	for lo < hi {
		mid := (lo + hi) / 2
		cmps++
		if f[mid] > u {
			hi = mid
		} else {
			lo = mid + 1
		}
	}
	return lo, cmps
}

// sampleRaw — Sample из лекции: сырые веса, u = r·total, накопленная сумма.
func sampleRaw(w []float64, r float64) int {
	total := 0.0
	for _, v := range w {
		total += v
	}
	u := r * total
	c, last := 0.0, -1
	for i, v := range w {
		if v <= 0 {
			continue
		}
		c += v
		last = i
		if u < c {
			return i
		}
	}
	return last
}

// buggySampleDist — распределение, которое выдаёт код с «u < p» вместо «u < c».
// Считаем точно: интегрируем по u сеткой.
func buggySampleDist(p []float64) []float64 {
	const n = 1_000_000
	out := make([]float64, len(p))
	for k := 0; k < n; k++ {
		u := (float64(k) + 0.5) / n
		res := len(p) - 1
		for i, v := range p {
			if u < v {
				res = i
				break
			}
		}
		out[res] += 1.0 / n
	}
	return out
}

// topP — самый маленький набор лидеров с суммой ≥ thr, нормированный.
func topP(p []float64, thr float64) []float64 {
	idx := make([]int, len(p))
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(a, b int) bool { return p[idx[a]] > p[idx[b]] })
	var kept []float64
	s := 0.0
	for _, i := range idx {
		kept = append(kept, p[i])
		s += p[i]
		if s >= thr-1e-12 {
			break
		}
	}
	return scale(kept, 1/s)
}

// bigram — счётчики пар с BOS в начале строки.
type bigram struct {
	vocab  []rune
	counts map[rune]map[rune]float64
	totals map[rune]float64
	k      float64
}

const bos = '\x02'

func newBigram(text string, vocab []rune, k float64) *bigram {
	m := &bigram{vocab: vocab, counts: map[rune]map[rune]float64{}, totals: map[rune]float64{}, k: k}
	prev := bos
	for _, r := range text {
		if m.counts[prev] == nil {
			m.counts[prev] = map[rune]float64{}
		}
		m.counts[prev][r]++
		m.totals[prev]++
		prev = r
	}
	return m
}

func (m *bigram) prob(ctx, r rune) float64 {
	denom := m.totals[ctx] + m.k*float64(len(m.vocab))
	if denom == 0 {
		return 1 / float64(len(m.vocab))
	}
	return (m.counts[ctx][r] + m.k) / denom
}

func (m *bigram) stringProb(s string) float64 {
	p, prev := 1.0, bos
	for _, r := range s {
		p *= m.prob(prev, r)
		prev = r
	}
	return p
}

func binom(n, k int) float64 {
	r := 1.0
	for i := 1; i <= k; i++ {
		r = r * float64(n-k+i) / float64(i)
	}
	return r
}

func main() {
	inf := math.Inf(1)

	// ---------- 2. Распределения ----------
	check("L02.2.1-1 c", 1.0/(1+2+3+4), 0.1, 1e-12)
	check("L02.2.1-1 сумма (а)", 0.3*3, 0.9, 1e-12)
	{
		cnt := map[rune]float64{}
		n := 0.0
		for _, r := range "колокол" {
			cnt[r]++
			n++
		}
		check("L02.2.1-2 p(о)", cnt['о']/n, 0.4286, 5e-5)
		check("L02.2.1-2 p(к)", cnt['к']/n, 0.286, 5e-4)
		check("L02.2.1-2 70·p(о)", 70*cnt['о']/n, 30, 1e-9)
	}
	check("L02.2.2-1 p(о|т)", 24.0/80, 0.3, 1e-12)
	check("L02.2.2-1 p(о)", 180.0/2000, 0.09, 1e-12)
	check("L02.2.2-1 отношение", (24.0/80)/(180.0/2000), 3.33, 0.005)
	joint := map[string]float64{"солнце,нет": 0.45, "солнце,да": 0.05, "дождь,нет": 0.10, "дождь,да": 0.40}
	pRain := joint["дождь,нет"] + joint["дождь,да"]
	pSun := joint["солнце,нет"] + joint["солнце,да"]
	check("L02.2.2-2 p(да|дождь)", joint["дождь,да"]/pRain, 0.8, 1e-12)
	check("L02.2.2-2 p(да|солнце)", joint["солнце,да"]/pSun, 0.1, 1e-12)
	check("L02.2.3-1 p(сон)", 0.05*0.2*0.1, 0.001, 1e-12)
	check("L02.2.3-1 независимо", 0.05*0.09*0.06, 0.00027, 1e-12)
	check("L02.2.3-1 отношение", (0.05*0.2*0.1)/(0.05*0.09*0.06), 3.70, 0.005)
	{
		pr := 1.0
		for i := 1; i <= 4; i++ {
			pr *= float64(i) / float64(i+1)
		}
		check("L02.2.3-1 Π", pr, 0.2, 1e-12)
	}
	pYes := joint["солнце,да"] + joint["дождь,да"]
	check("L02.2.4-1 p(да)", pYes, 0.45, 1e-12)
	check("L02.2.4-1 p(нет)", joint["солнце,нет"]+joint["дождь,нет"], 0.55, 1e-12)
	check("L02.2.4-1 p(дождь)p(да)", pRain*pYes, 0.225, 1e-12)
	check("L02.2.4-1 p(дождь|да)", joint["дождь,да"]/pYes, 0.889, 5e-4)
	bayes := func(prior, like, likeNot float64) float64 {
		return like * prior / (like*prior + likeNot*(1-prior))
	}
	check("L02.2.4-2 p(+)", 0.9*0.02+0.1*0.98, 0.116, 1e-12)
	check("L02.2.4-2 p(D|+)", bayes(0.02, 0.9, 0.1), 0.155, 5e-4)
	check("L02.2.4-3 p(++)", 0.81*0.02+0.01*0.98, 0.026, 1e-12)
	check("L02.2.4-3 p(D|++)", bayes(0.02, 0.81, 0.01), 0.623, 5e-4)
	check("L02.2.4-3 числитель посл.", 0.9*0.155, 0.1397, 5e-4)
	check("L02.2.4-3 знаменатель посл.", 0.9*0.155+0.1*0.845, 0.2242, 5e-4)
	check("L02.2.4-3 последовательно", bayes(bayes(0.02, 0.9, 0.1), 0.9, 0.1), 0.623, 5e-4)
	check("L02.2.4-4 p(слово)", 0.3*0.4+0.02*0.6, 0.132, 1e-12)
	check("L02.2.4-4 p(спам|слово)", bayes(0.4, 0.3, 0.02), 0.909, 5e-4)
	check("L02.2.4-5 p(A|б)", bayes(0.5, 0.75, 0.25), 0.75, 1e-12)
	check("L02.2.4-5 p(A|бб)", bayes(0.5, 0.75*0.75, 0.25*0.25), 0.9, 1e-12)
	check("L02.2.4-6 p(M|ночь)", 0.95*0.01/0.30, 0.0317, 5e-5)
	check("L02.2.4-7 p(н перед|а)", 0.25*0.06/0.08, 0.1875, 1e-12)
	{
		// (а) решаем 0.9π = 0.1(1 − π) бисекцией по p(D|+) = 0.5
		lo, hi := 0.0, 1.0
		for i := 0; i < 100; i++ {
			mid := (lo + hi) / 2
			if bayes(mid, 0.9, 0.1) < 0.5 {
				lo = mid
			} else {
				hi = mid
			}
		}
		check("L02.2.4-8 π", lo, 0.1, 1e-9)
		check("L02.2.4-8 p(+) при π=0.001", 0.9*0.001+0.1*0.999, 0.1008, 1e-12)
		check("L02.2.4-8 p(D|+) при π=0.001", bayes(0.001, 0.9, 0.1), 0.0089, 5e-5)
	}

	// ---------- 3. Логарифмы ----------
	check("L02.3-1 log2 32", log2(32), 5, 1e-12)
	check("L02.3-1 log2 1/16", log2(1.0/16), -4, 1e-12)
	check("L02.3-1 log10 0.001", math.Log10(0.001), -3, 1e-12)
	check("L02.3-1 ln e^3", math.Log(math.Exp(3)), 3, 1e-12)
	check("L02.3-1 ln 8", math.Log(8), 2.079, 5e-4)
	check("L02.3-1 ln 0.25", math.Log(0.25), -1.386, 5e-4)
	check("L02.3-1 ln 6", math.Log(6), 1.792, 5e-4)
	check("L02.3-1 log2 6", log2(6), 2.585, 5e-4)
	check("L02.3-2 показатель 10", 2000*math.Log10(0.5), -602, 0.1)
	check("L02.3-2 0.5^2000 во float64", math.Pow(0.5, 2000), 0, 0)
	check("L02.3-2 Σ ln", 2000*math.Log(0.5), -1386, 0.5)
	check("L02.3-2 Σ log2", 2000*log2(0.5), -2000, 1e-9)
	check("L02.3-2 2 ната в битах", 2/math.Ln2, 2.886, 0.001)
	check("L02.3-2 5 бит в натах", 5*math.Ln2, 3.466, 0.001)

	// ---------- 4. Softmax ----------
	{
		h := []float64{2, -1}
		w := [][]float64{{1, 0}, {0, -1}, {-1, 1}}
		want := []float64{2, 1, -3}
		for i, wi := range w {
			check(fmt.Sprintf("L02.4.1-1 z%d", i+1), wi[0]*h[0]+wi[1]*h[1], want[i], 1e-12)
		}
	}
	logit := func(p float64) float64 { return math.Log(p / (1 - p)) }
	check("L02.4.1-2 logit(0.9)", logit(0.9), 2.197, 5e-4)
	check("L02.4.1-2 logit(0.25)", logit(0.25), -1.099, 5e-4)
	check("L02.4.1-2 logit(0.5)", logit(0.5), 0, 1e-12)
	check("L02.4.1-2 p при логите ln4", 1/(1+math.Exp(-math.Log(4))), 0.8, 1e-12)
	{
		a := softmax([]float64{5, 3, 3})
		b := softmax([]float64{0, -2, -2})
		check("L02.4.1-3 z1 и z2 одно мнение", math.Abs(a[0]-b[0])+math.Abs(a[2]-b[2]), 0, 1e-12)
		check("L02.4.1-3 разность логитов", math.Log(0.5/1e-8), 17.73, 0.005)
	}
	{
		p := softmax([]float64{2, 0, 0})
		check("L02.4.2-1 сумма весов", math.Exp(2)+2, 9.389, 5e-4)
		check("L02.4.2-1 p1", p[0], 0.787, 5e-4)
		check("L02.4.2-1 p2", p[1], 0.1065, 5e-5)
		q := softmax([]float64{math.Log(3), 0, 0})
		check("L02.4.2-1 (б) p1", q[0], 0.6, 1e-12)
		check("L02.4.2-1 (б) p2", q[1], 0.2, 1e-12)
		r := softmax([]float64{2, 0, 2})
		check("L02.4.2-2 сумма весов", 2*math.Exp(2)+1, 15.778, 5e-4)
		check("L02.4.2-2 p1", r[0], 0.468, 5e-4)
		check("L02.4.2-2 p2", r[1], 0.063, 5e-4)
		check("L02.4.2-2 падение", p[0]-r[0], 0.319, 5e-4)
	}
	{
		// попытки 1 и 2 из 4.3-1
		z := []float64{3, -1, -1}
		check("L02.4.3-1 (а) p1 = z1/Σz", z[0]/(z[0]+z[1]+z[2]), 3, 1e-12)
		zz := []float64{2, -2, 1}
		s := zz[0]*zz[0] + zz[1]*zz[1] + zz[2]*zz[2]
		check("L02.4.3-1 (б) p1", zz[0]*zz[0]/s, 4.0/9, 1e-12)
		check("L02.4.3-1 (б) p3", zz[2]*zz[2]/s, 1.0/9, 1e-12)
	}
	{
		p := softmax([]float64{1.5, 0, -1})
		check("L02.4.3-2 p1/p2", p[0]/p[1], 4.482, 0.002)
		check("L02.4.3-2 e^2", math.Exp(2), 7.389, 5e-4)
		check("L02.4.3-2 p1/p3", p[0]/p[2], 12.18, 0.01)
		check("L02.4.3-2 (б) zi−zj", math.Log(4), 1.386, 5e-4)
		// (в) p = [0.5, 0.25, 0.25], z3 = 1 → C = z3 − ln p3
		C := 1 - math.Log(0.25)
		check("L02.4.3-2 (в) z1", math.Log(0.5)+C, 1.693, 5e-4)
		check("L02.4.3-2 (в) z2", math.Log(0.25)+C, 1, 1e-12)
		check("L02.4.3-2 (в) C", C, 2.386, 5e-4)
		z := []float64{math.Log(0.5) + C, math.Log(0.25) + C, 1}
		S := math.Exp(z[0]) + math.Exp(z[1]) + math.Exp(z[2])
		check("L02.4.3-2 (в) S", S, 10.873, 0.001)
		check("L02.4.3-2 (в) e^C", math.Exp(C), 10.873, 0.001)
		pp := softmax(z)
		check("L02.4.3-2 (в) softmax(z) = p", math.Abs(pp[0]-0.5)+math.Abs(pp[1]-0.25), 0, 1e-12)
	}
	check("L02.4.3-3 p1", softmax([]float64{math.Log(4), 0})[0], 0.8, 1e-12)
	{
		z := []float64{2 * math.Ln2, math.Ln2, 0}
		w1 := []float64{0.571, 0.286, 0.143}
		w05 := []float64{0.762, 0.190, 0.048}
		w2 := []float64{0.453, 0.320, 0.227}
		for i, v := range softmax(z) {
			check(fmt.Sprintf("L02.4.4-1 T=1 p%d", i+1), v, w1[i], 5e-4)
		}
		for i, v := range softmax(scale(z, 2)) {
			check(fmt.Sprintf("L02.4.4-1 T=0.5 p%d", i+1), v, w05[i], 5e-4)
		}
		for i, v := range softmax(scale(z, 0.5)) {
			check(fmt.Sprintf("L02.4.4-1 T=2 p%d", i+1), v, w2[i], 5e-4)
		}
		check("L02.4.4-1 T=2 сумма весов", 2+math.Sqrt2+1, 4.414, 5e-4)
	}
	{
		z := []float64{3, 1, 1}
		check("L02.4.4-2 T→0 p1", softmax(scale(z, 1/0.01))[0], 1, 1e-9)
		check("L02.4.4-2 T→∞ p1", softmax(scale(z, 1/1e6))[0], 1.0/3, 1e-6)
		zt := []float64{3, 3, 1}
		check("L02.4.4-2 (б) T→0 p1", softmax(scale(zt, 1/0.01))[0], 0.5, 1e-9)
		check("L02.4.4-2 (б) T→0 p3", softmax(scale(zt, 1/0.01))[2], 0, 1e-9)
		a, b := softmax(z), softmax([]float64{13, 11, 11})
		check("L02.4.4-2 (в) +10 ничего не меняет", math.Abs(a[0]-b[0]), 0, 1e-12)
	}
	{
		check("L02.4.5-1 e^12 > 65504", math.Exp(12), 162755, 1)
		z := []float64{12, 10, 9}
		check("L02.4.5-1 сумма", 1+math.Exp(-2)+math.Exp(-3), 1.1851, 5e-5)
		w := []float64{0.844, 0.114, 0.042}
		for i, v := range softmax(z) {
			check(fmt.Sprintf("L02.4.5-1 p%d", i+1), v, w[i], 5e-4)
		}
		check("L02.4.5-2 (б) e^1000 = +Inf", math.Exp(1000), inf, 0)
	}
	{
		z := []float64{10, 8, 8}
		L := lse(z)
		check("L02.4.6-1 сумма в ln", 1+2*math.Exp(-2), 1.2707, 5e-5)
		check("L02.4.6-1 LSE", L, 10.240, 5e-4)
		check("L02.4.6-1 ln p1", z[0]-L, -0.240, 5e-4)
		check("L02.4.6-1 ln p2", z[1]-L, -2.240, 5e-4)
		check("L02.4.6-1 ln 0.787", math.Log(softmax(z)[0]), -0.240, 5e-4)
		check("L02.4.6-2 LSE([5,5,5,5])", lse([]float64{5, 5, 5, 5}), 6.386, 5e-4)
		p2 := math.Exp(-800) / (1 + math.Exp(-800))
		check("L02.4.6-3 ln(softmax)", math.Log(p2), math.Inf(-1), 0)
		zz := []float64{0, -800}
		check("L02.4.6-3 LogSoftmax", zz[1]-lse(zz), -800, 1e-9)
	}

	// ---------- 5. Энтропия ----------
	check("L02.5.1-1 (а) бит", -log2(1.0/32), 5, 1e-12)
	check("L02.5.1-1 (а) нат", -math.Log(1.0/32), 3.466, 5e-4)
	check("L02.5.1-1 (б)", -log2(0.75), 0.415, 5e-4)
	check("L02.5.1-1 (в)", -log2(0.001), 9.966, 5e-4)
	check("L02.5.1-2 пара", -log2(1.0/64), 6, 1e-12)
	check("L02.5.1-2 1/p пары", 64, 64, 0)
	check("L02.5.1-2 1/p + 1/q", 32+2, 34, 0)
	check("L02.5.2-1 (а)", log2(64), 6, 1e-12)
	check("L02.5.2-1 (б)", math.Ceil(log2(10)), 4, 0)
	{
		p := []float64{0.5, 0.25, 0.125, 0.0625, 0.0625}
		codes := []string{"0", "10", "110", "1110", "1111"}
		avg := 0.0
		for i, c := range codes {
			avg += p[i] * float64(len(c))
		}
		check("L02.5.2-1 (в) средняя длина", avg, 1.875, 1e-12)
		// декодирование 1101110010
		s, out := "1101110010", ""
		for len(s) > 0 {
			for i, c := range codes {
				if strings.HasPrefix(s, c) {
					out += string(rune('A' + i))
					s = s[len(c):]
					break
				}
			}
		}
		if out != "CDAB" {
			failed++
			fmt.Printf("FAIL L02.5.2-1 декодирование got=%s want=CDAB\n", out)
		} else {
			fmt.Println("OK  L02.5.2-1 декодирование")
		}
		total++
		check("L02.5.3-2 (а)", entropy(p, 2), 1.875, 1e-12)
	}
	kraft := func(ls ...int) float64 {
		s := 0.0
		for _, l := range ls {
			s += math.Pow(2, -float64(l))
		}
		return s
	}
	check("L02.5.2-2 (а)", kraft(1, 2, 2, 3), 1.125, 1e-12)
	check("L02.5.2-2 (б)", kraft(1, 2, 3, 3), 1, 1e-12)
	check("L02.5.2-2 (в)", kraft(2, 2, 2, 3), 0.875, 1e-12)
	{
		die := []float64{0.1, 0.1, 0.1, 0.1, 0.1, 0.5}
		e1, e2 := 0.0, 0.0
		for i, v := range die {
			x := float64(i + 1)
			e1 += v * x
			e2 += v * x * x
		}
		check("L02.5.2-3 E[X]", e1, 4.5, 1e-12)
		check("L02.5.2-3 E[X²]", e2, 23.5, 1e-12)
	}
	coin := []float64{0.75, 0.25}
	check("L02.5.3-1 H бит", entropy(coin, 2), 0.811, 5e-4)
	check("L02.5.3-1 H нат", entropy(coin, math.E), 0.562, 5e-4)
	{
		pairs := []float64{0.75 * 0.75, 0.75 * 0.25, 0.25 * 0.75, 0.25 * 0.25}
		lens := []float64{1, 2, 3, 3}
		avg := 0.0
		for i := range pairs {
			avg += pairs[i] * lens[i]
		}
		check("L02.5.3-1 на пару", avg, 1.6875, 1e-12)
		check("L02.5.3-1 на бросок", avg/2, 0.844, 5e-4)
	}
	check("L02.5.3-2 (б)", entropy([]float64{.125, .125, .125, .125, .125, .125, .125, .125}, 2), 3, 1e-12)
	check("L02.5.3-2 (в)", entropy([]float64{.2, .2, .2, .2, .2}, 2), 2.322, 5e-4)
	check("L02.5.3-3 H(0.5,0.5)", entropy([]float64{.5, .5}, 2), 1, 1e-12)
	check("L02.5.3-3 H(0.6,0.4)", entropy([]float64{.6, .4}, 2), 0.971, 5e-4)
	check("L02.5.3-3 H(1,0)", entropy([]float64{1, 0}, 2), 0, 1e-12)
	check("L02.5.3-3 0·log 0 в Go = NaN", boolf(math.IsNaN(0*math.Log(0))), 1, 0)
	{
		// таблица 5.4: строки X = с, ь; столбцы Y = гласная, не гласная
		pxy := [2][2]float64{{0.25, 0.25}, {0, 0.5}}
		px := []float64{pxy[0][0] + pxy[0][1], pxy[1][0] + pxy[1][1]}
		py := []float64{pxy[0][0] + pxy[1][0], pxy[0][1] + pxy[1][1]}
		hy := entropy(py, 2)
		hyx := 0.0
		for i := 0; i < 2; i++ {
			hyx += px[i] * entropy([]float64{pxy[i][0] / px[i], pxy[i][1] / px[i]}, 2)
		}
		hxy := entropy([]float64{pxy[0][0], pxy[0][1], pxy[1][0], pxy[1][1]}, 2)
		hxGy := 0.0
		for j := 0; j < 2; j++ {
			hxGy += py[j] * entropy([]float64{pxy[0][j] / py[j], pxy[1][j] / py[j]}, 2)
		}
		check("L02.5.4-1 H(Y)", hy, 0.811, 5e-4)
		check("L02.5.4-1 H(Y|X)", hyx, 0.5, 1e-12)
		check("L02.5.4-1 I", hy-hyx, 0.311, 5e-4)
		check("L02.5.4-2 H(X,Y)", hxy, 1.5, 1e-12)
		check("L02.5.4-2 H(X)+H(Y|X)", entropy(px, 2)+hyx, 1.5, 1e-12)
		check("L02.5.4-2 H([1/3,2/3])", entropy([]float64{1.0 / 3, 2.0 / 3}, 2), 0.918, 5e-4)
		check("L02.5.4-2 H(X|Y)", hxGy, 0.689, 5e-4)
		check("L02.5.4-2 I через X", entropy(px, 2)-hxGy, 0.311, 5e-4)
		check("L02.5.4-2 H(Y|X=с)", entropy([]float64{0.5, 0.5}, 2), 1, 1e-12)
	}
	check("L02.5.4-3 I", log2(32)-log2(8), 2, 1e-12)

	// ---------- 6. Cross-entropy и KL ----------
	{
		code := []float64{1, 2, 3, 3}
		p := []float64{1.0 / 8, 1.0 / 8, 1.0 / 4, 1.0 / 2}
		avg := 0.0
		for i := range p {
			avg += p[i] * code[i]
		}
		check("L02.6.1-1 средняя длина", avg, 2.625, 1e-12)
		check("L02.6.1-1 H", entropy(p, 2), 1.75, 1e-12)
		check("L02.6.1-1 переплата", kl(p, []float64{.5, .25, .125, .125}, 2), 0.875, 1e-12)
		check("L02.6.1-1 двухбитный", 2-entropy(p, 2), 0.25, 1e-12)
	}
	pc, qc := []float64{0.5, 0.5}, []float64{0.8, 0.2}
	check("L02.6.2-1 H(p,q) нат", crossEntropy(pc, qc, math.E), 0.916, 5e-4)
	check("L02.6.2-1 H(p,q) бит", crossEntropy(pc, qc, 2), 1.322, 5e-4)
	check("L02.6.2-1 H(q,p)", crossEntropy(qc, pc, math.E), 0.693, 5e-4)
	check("L02.6.2-2 (а)", crossEntropy([]float64{.5, .4, .1}, []float64{.6, .4, 0}, math.E), inf, 0)
	check("L02.6.2-2 (б) q1", crossEntropy([]float64{.5, .5, 0}, []float64{.4, .4, .2}, math.E), 0.916, 5e-4)
	check("L02.6.2-2 (б) q2", crossEntropy([]float64{.5, .5, 0}, []float64{.5, .5, 0}, math.E), 0.693, 5e-4)
	for i, q := range []float64{0.5, 0.05, 0.005, 0.0005} {
		want := []float64{0.693, 2.996, 5.298, 7.601}[i]
		check(fmt.Sprintf("L02.6.3-1 −ln %g", q), -math.Log(q), want, 5e-4)
	}
	check("L02.6.3-1 модель A", -math.Log(0.6), 0.511, 5e-4)
	check("L02.6.3-1 вклад ошибок B", 0.1*-math.Log(0.001), 0.691, 5e-4)
	check("L02.6.3-1 модель B", 0.9*-math.Log(0.99)+0.1*-math.Log(0.001), 0.700, 5e-4)
	mse := func(q float64) float64 { return -2 * q * (1 - q) * (1 - q) }
	check("L02.6.3-2 CE q=0.2", 0.2-1, -0.8, 1e-12)
	check("L02.6.3-2 MSE q=0.2", mse(0.2), -0.256, 1e-9)
	check("L02.6.3-2 CE q=0.02", 0.02-1, -0.98, 1e-12)
	check("L02.6.3-2 MSE q=0.02", mse(0.02), -0.038416, 1e-9)
	check("L02.6.3-2 отношение", (0.02-1)/mse(0.02), 25.5, 0.05)
	check("L02.6.4-1 слагаемое орла", 0.5*math.Log(0.5/0.8), -0.235, 5e-4)
	check("L02.6.4-1 слагаемое решки", 0.5*math.Log(0.5/0.2), 0.458, 5e-4)
	check("L02.6.4-1 KL", kl(pc, qc, math.E), 0.223, 5e-4)
	check("L02.6.4-1 KL через разность", crossEntropy(pc, qc, math.E)-entropy(pc, math.E), 0.223, 5e-4)
	{
		p := []float64{0.5, 0.25, 0.25}
		u := []float64{1.0 / 3, 1.0 / 3, 1.0 / 3}
		check("L02.6.4-2 KL", kl(p, u, 2), 0.085, 5e-4)
		check("L02.6.4-2 слагаемое 1", 0.5*log2(0.5*3), 0.2925, 5e-4)
		check("L02.6.4-2 слагаемые 2+3", 2*0.25*log2(0.25*3), -0.2075, 5e-4)
		check("L02.6.4-2 KL = log2 3 − H", log2(3)-entropy(p, 2), 0.085, 5e-4)
		check("L02.6.5-3 KL(p‖u) = log V − H", kl(p, u, 2)-(log2(3)-entropy(p, 2)), 0, 1e-12)
	}
	check("L02.6.5-1 x=0.25", boolf(math.Log(0.25) <= 0.25-1), 1, 0)
	check("L02.6.5-1 x=4", boolf(math.Log(4) <= 4-1), 1, 0)
	{
		p := []float64{0.5, 0.25, 0.25}
		q := []float64{0.25, 0.5, 0.25}
		left, right := 0.0, 0.0
		for i := range p {
			x := q[i] / p[i]
			left += p[i] * math.Log(x)
			right += p[i] * (x - 1)
		}
		check("L02.6.5-2 левая", left, -0.1733, 5e-5)
		check("L02.6.5-2 правая", right, 0, 1e-12)
		check("L02.6.5-2 KL", kl(p, q, math.E), 0.1733, 5e-5)
	}
	check("L02.6.5-4 H(шка)", entropy([]float64{4.0 / 6, 2.0 / 6}, 2), 0.918, 5e-4)
	check("L02.6.5-4 H(Дев)", entropy([]float64{1}, 2), 0, 1e-12)
	check("L02.6.5-4 знаменатель", 2+0.1*10, 3, 1e-12)
	check("L02.6.5-4 q(а)", (2+0.1)/(2+0.1*10), 0.7, 1e-12)
	check("L02.6.5-4 q(б)", (0+0.1)/(2+0.1*10), 0.0333, 5e-5)
	check("L02.6.5-5 KL", 3.9-3.85, 0.05, 1e-12)
	{
		p, q := []float64{0.5, 0.5}, []float64{0.75, 0.25}
		check("L02.6.6-1 KL(p‖q)", kl(p, q, 2), 0.2075, 5e-5)
		check("L02.6.6-1 KL(q‖p)", kl(q, p, 2), 0.18875, 5e-5)
		check("L02.6.6-1 KL(p‖[1,0])", kl(p, []float64{1, 0}, 2), inf, 0)
		check("L02.6.6-1 KL([1,0]‖p)", kl([]float64{1, 0}, p, 2), 1, 1e-12)
	}
	{
		p := []float64{0.5, 0, 0.5}
		qa := []float64{1, 0, 0}
		qb := []float64{0.25, 0.5, 0.25}
		check("L02.6.6-2 KL(p‖qA)", kl(p, qa, math.E), inf, 0)
		check("L02.6.6-2 KL(p‖qB)", kl(p, qb, math.E), 0.693, 5e-4)
		check("L02.6.6-2 KL(qA‖p)", kl(qa, p, math.E), 0.693, 5e-4)
		check("L02.6.6-2 KL(qB‖p)", kl(qb, p, math.E), inf, 0)
	}
	check("L02.6.7-1 третий", -math.Log(0.2), 1.609, 5e-4)
	check("L02.6.7-1 первый", -math.Log(0.5), 0.693, 5e-4)
	{
		z := []float64{2, 0, 0}
		check("L02.6.7-1 (б) y=1", lse(z)-z[0], 0.2395, 5e-5)
		check("L02.6.7-1 (б) y=2", lse(z)-z[1], 2.2395, 5e-5)
	}
	{
		q := []float64{0.5, 0.25, 0.25}
		ys := []int{0, 0, 0, 0, 1}
		s := 0.0
		for _, y := range ys {
			s += -math.Log(q[y])
		}
		ph := []float64{0.8, 0.2, 0}
		check("L02.6.7-2 средний loss", s/5, 0.832, 5e-4)
		check("L02.6.7-2 H(p̂,q)", crossEntropy(ph, q, math.E), 0.832, 5e-4)
		check("L02.6.7-2 H(p̂)", entropy(ph, math.E), 0.500, 5e-4)
		check("L02.6.7-2 KL", kl(ph, q, math.E), 0.331, 5e-4)
	}
	check("L02.6.7-3 ln 32000", math.Log(32000), 10.373, 5e-4)
	check("L02.6.7-3 ln 256", math.Log(256), 5.545, 5e-4)
	check("L02.6.7-3 H(y)", entropy([]float64{0.9, 0.1}, math.E), 0.325, 5e-4)

	// ---------- 7. MLE ----------
	L := func(t float64) float64 { return math.Pow(t, 6) * math.Pow(1-t, 2) }
	check("L02.7.1-1 L(0.5)", L(0.5), 0.003906, 5e-7)
	check("L02.7.1-1 L(0.75)", L(0.75), 0.011124, 5e-7)
	check("L02.7.1-1 L(0.9)", L(0.9), 0.005314, 5e-7)
	check("L02.7.1-1 отношение", L(0.75)/L(0.5), 2.848, 5e-4)
	check("L02.7.2-1 L(0.6)", L(0.6), 0.0074650, 5e-7)
	check("L02.7.2-1 L(0.7)", L(0.7), 0.0105884, 5e-7)
	check("L02.7.2-1 L(0.8)", L(0.8), 0.0104858, 5e-7)
	{
		best, bv := 0.0, -1.0
		for _, t := range []float64{0.5, 0.6, 0.7, 0.75, 0.8, 0.9} {
			if L(t) > bv {
				best, bv = t, L(t)
			}
		}
		check("L02.7.2-1 arg max", best, 0.75, 1e-12)
		check("L02.7.2-1 max", bv, 0.011124, 5e-7)
	}
	ph := []float64{0.75, 0.25}
	check("L02.7.3-1 ln L(0.75)", math.Log(L(0.75)), -4.4988, 5e-4)
	check("L02.7.3-1 NLL(0.75)", -math.Log(L(0.75))/8, 0.5624, 5e-4)
	check("L02.7.3-1 H(p̂,q0.5)", crossEntropy(ph, []float64{0.5, 0.5}, math.E), 0.6931, 5e-5)
	check("L02.7.3-1 KL", kl(ph, []float64{0.5, 0.5}, math.E), 0.1307, 5e-4)
	check("L02.7.3-2 C(8,6)", binom(8, 6), 28, 0)
	dlnL := func(t float64) float64 { return 6/t - 2/(1-t) }
	{
		lo, hi := 0.01, 0.99
		for i := 0; i < 100; i++ {
			mid := (lo + hi) / 2
			if dlnL(mid) > 0 {
				lo = mid
			} else {
				hi = mid
			}
		}
		check("L02.7.4-1 θ_MLE", lo, 0.75, 1e-9)
	}
	check("L02.7.4-1 производная при 0.6", dlnL(0.6), 5, 1e-9)
	check("L02.7.4-1 производная при 0.9", dlnL(0.9), -13.33, 0.005)
	check("L02.7.4-1 NLL(0.5)", crossEntropy(ph, []float64{0.5, 0.5}, math.E), 0.693, 5e-4)
	check("L02.7.4-1 NLL(0.99)", crossEntropy(ph, []float64{0.99, 0.01}, math.E), 1.1588, 5e-4)
	{
		// (б) кубик: численно проверяем, что частоты лучше случайных соседних распределений
		counts := []float64{5, 3, 2, 0, 0, 0}
		mle := scale(counts, 0.1)
		nll := func(q []float64) float64 { return crossEntropy(mle, q, math.E) }
		better := 1.0
		alt := [][]float64{{0.45, 0.35, 0.2, 0, 0, 0}, {0.5, 0.25, 0.25, 0, 0, 0}, {0.48, 0.3, 0.2, 0.02, 0, 0}}
		for _, q := range alt {
			if nll(q) <= nll(mle) {
				better = 0
			}
		}
		check("L02.7.4-2 (б) MLE = частоты", better, 1, 0)
		check("L02.7.4-2 (б) p(1)", mle[0], 0.5, 1e-12)
	}
	{
		qs := []float64{0.2, 0.5, 0.4, 1.0}
		prod, s := 1.0, 0.0
		for _, q := range qs {
			prod *= q
			s += -math.Log(q)
		}
		check("L02.7.5-1 P", prod, 0.04, 1e-12)
		check("L02.7.5-1 −ln 0.4", -math.Log(0.4), 0.916, 5e-4)
		check("L02.7.5-1 Σ −ln q", s, 3.219, 5e-4)
		check("L02.7.5-1 −ln P", -math.Log(prod), 3.219, 5e-4)
		check("L02.7.5-1 средний", s/4, 0.805, 5e-4)
	}
	check("L02.7.6-1 (а) loss", -math.Log(0), inf, 0)
	check("L02.7.6-1 (б)", -math.Log(1e-6), 13.82, 0.005)
	{
		th := (4.0 + 1) / (4 + 2)
		check("L02.7.6-1 (в) −ln θ", -math.Log(th), 0.182, 5e-4)
		check("L02.7.6-1 (в) сумма", 2*-math.Log(th)+-math.Log(1-th), 2.156, 5e-4)
		check("L02.7.6-1 (в) средний", (2*-math.Log(th)+-math.Log(1-th))/3, 0.719, 5e-4)
	}
	mapE := func(k, n, a, b float64) float64 { return (k + a - 1) / (n + a + b - 2) }
	meanE := func(k, n, a, b float64) float64 { return (k + a) / (n + a + b) }
	check("L02.7.7-1 Beta(1,1) MAP", mapE(4, 4, 1, 1), 1, 1e-12)
	check("L02.7.7-1 Beta(1,1) среднее", meanE(4, 4, 1, 1), 0.833, 5e-4)
	check("L02.7.7-1 Beta(2,2) MAP", mapE(4, 4, 2, 2), 0.833, 5e-4)
	check("L02.7.7-1 Beta(2,2) среднее", meanE(4, 4, 2, 2), 0.75, 1e-12)
	check("L02.7.7-1 Beta(5,5) MAP", mapE(4, 4, 5, 5), 0.667, 5e-4)
	check("L02.7.7-1 Beta(5,5) среднее", meanE(4, 4, 5, 5), 0.643, 5e-4)
	check("L02.7.7-1 (б) 40/40", mapE(40, 40, 2, 2), 0.976, 5e-4)
	{
		sigma2 := 0.5
		pen := 0.0
		for _, w := range []float64{1, -2} {
			pen += w * w / (2 * sigma2)
		}
		check("L02.7.7-1 (в) штраф", pen, 5, 1e-12)
	}
	{
		// (а) максимум θ^A (1−θ)^B численно для k=3, N=5, a=b=3
		k, n, a, b := 3.0, 5.0, 3.0, 3.0
		A, B := k+a-1, n-k+b-1
		best, bv := 0.0, math.Inf(-1)
		for i := 1; i < 100000; i++ {
			t := float64(i) / 100000
			v := A*math.Log(t) + B*math.Log(1-t)
			if v > bv {
				best, bv = t, v
			}
		}
		check("L02.7.7-2 (а) численный максимум = формула", best, mapE(k, n, a, b), 1e-4)
		check("L02.7.7-2 (в) Beta(3,3) MAP = add-2", mapE(k, n, 3, 3), (k+2)/(n+2*2), 1e-12)
		check("L02.7.7-2 (б) Beta(1,1) среднее = add-1", meanE(k, n, 1, 1), (k+1)/(n+2), 1e-12)
	}

	// ---------- 8. Perplexity и bpb ----------
	check("L02.8.1-1 (а)", math.Exp(3*math.Ln2), 8, 1e-9)
	check("L02.8.1-1 (б)", math.Pow(2, 3.5), 11.31, 0.005)
	check("L02.8.1-1 (в)", math.Exp(math.Log(5)), 5, 1e-9)
	check("L02.8.1-1 (г) нат", math.Log(20), 2.996, 5e-4)
	check("L02.8.1-1 (г) бит", log2(20), 4.322, 5e-4)
	check("L02.8.2-1 (а)", math.Pow(2, entropy([]float64{.5, .25, .25}, 2)), 2.828, 5e-4)
	check("L02.8.2-1 (б)", math.Exp(entropy([]float64{.1, .1, .1, .1, .1, .1, .1, .1, .1, .1}, math.E)), 10, 1e-9)
	check("L02.8.2-1 (в)", math.Pow(2, entropy(coin, 2)), 1.755, 5e-4)
	{
		qs := []float64{0.5, 0.125, 0.25, 0.0625}
		s, prod, ar := 0.0, 1.0, 0.0
		for _, q := range qs {
			s += -math.Log(q)
			prod *= 1 / q
			ar += 1 / q
		}
		check("L02.8.3-1 Σ −ln q", s, 6.931, 5e-4)
		check("L02.8.3-1 NLL", s/4, 1.733, 5e-4)
		check("L02.8.3-1 PPL через NLL", math.Exp(s/4), 5.657, 5e-4)
		check("L02.8.3-1 произведение", prod, 1024, 1e-9)
		check("L02.8.3-1 PPL геом.", math.Pow(prod, 0.25), 5.657, 5e-4)
		check("L02.8.3-1 арифм.", ar/4, 7.5, 1e-12)
		check("L02.8.3-1 (г)", math.Pow(1/math.Exp(s/4), 4), 1.0/1024, 1e-12)
	}
	check("L02.8.4-1 (а)", math.Exp(-math.Log(0.002)), 500, 1e-6)
	check("L02.8.4-1 (в)", math.Log(1000), 6.908, 5e-4)
	check("L02.8.4-1 (г)", math.Exp(entropy(coin, math.E)), 1.754, 0.001)
	check("L02.8.5-1 (а) отношение", math.Exp(2.5)/math.Exp(2.3), 1.2214, 5e-5)
	check("L02.8.5-1 (а) процент", 1-math.Exp(2.3)/math.Exp(2.5), 0.181, 5e-4)
	check("L02.8.5-1 (б)", math.Log(20)-math.Log(16), 0.223, 5e-4)
	{
		text := "кот спит"
		nChars := float64(utf8.RuneCountInString(text))
		nBytes := float64(len(text))
		nll := 8 * math.Ln2
		check("L02.8.6-1 символов", nChars, 8, 0)
		check("L02.8.6-1 байт", nBytes, 15, 0)
		check("L02.8.6-1 PPL символьная", math.Exp(nll/nChars), 2, 1e-9)
		check("L02.8.6-1 PPL пословная", math.Exp(nll/2), 16, 1e-9)
		check("L02.8.6-1 bpb", nll/math.Ln2/nBytes, 0.533, 5e-4)
	}
	check("L02.8.7-1 «Привет, мир!» байт", float64(len("Привет, мир!")), 21, 0)
	check("L02.8.7-1 «Привет, мир!» символов", float64(utf8.RuneCountInString("Привет, мир!")), 12, 0)
	check("L02.8.7-1 «AI = ИИ» байт", float64(len("AI = ИИ")), 9, 0)
	check("L02.8.7-1 «AI = ИИ» символов", float64(utf8.RuneCountInString("AI = ИИ")), 7, 0)
	bytes := 800*2 + 200*1.0
	bits := 1.5 * 1000 / math.Ln2
	check("L02.8.7-1 (б) байт", bytes, 1800, 0)
	check("L02.8.7-1 (б) бит", bits, 2164, 0.5)
	check("L02.8.7-1 (б) bpb", bits/bytes, 1.202, 5e-4)
	check("L02.8.8-1 архив, байт", bits/8, 270.5, 0.05)
	check("L02.8.8-1 сжатие", bytes/(bits/8), 6.65, 0.005)

	// ---------- 9. Сэмплирование ----------
	check("L02.9.1-1 (а)", 0.45-0.2, 0.25, 1e-12)
	check("L02.9.1-1 (б)", 1-0.7, 0.3, 1e-12)
	check("L02.9.1-1 (в)", 0.1+(1-0.9), 0.2, 1e-12)
	{
		p := []float64{0.4, 0.3, 0.2, 0.1}
		f := cdf(p)
		wantF := []float64{0.4, 0.7, 0.9, 1.0}
		for i := range f {
			check(fmt.Sprintf("L02.9.3-1 F%d", i), f[i], wantF[i], 1e-12)
		}
		us := []float64{0.05, 0.4, 0.69, 0.7, 0.95}
		wantTok := []int{0, 1, 1, 2, 3}
		for i, u := range us {
			// точные границы как в решении: F из десятичных 0.4, 0.7, 0.9, 1.0
			checkInt(fmt.Sprintf("L02.9.4-1 u=%g", u), inverseCDF(wantF, u), wantTok[i])
		}
		d := buggySampleDist(p)
		wantD := []float64{0.4, 0, 0, 0.6}
		for i := range d {
			check(fmt.Sprintf("L02.9.5-2 p%d", i), d[i], wantD[i], 1e-5)
		}
		check("L02.9.5-2 V=1000 двоичный", math.Ceil(log2(1000)), 10, 0)
		check("L02.9.5-2 V=1e6 двоичный", math.Ceil(log2(1e6)), 20, 0)
	}
	{
		p := []float64{0.25, 0.20, 0.15, 0.15, 0.10, 0.07, 0.05, 0.03}
		f := []float64{0.25, 0.45, 0.60, 0.75, 0.85, 0.92, 0.97, 1.00}
		fc := cdf(p)
		for i := range f {
			check(fmt.Sprintf("L02.9.5-1 F%d", i), fc[i], f[i], 1e-9)
		}
		tok, cmps := binarySearch(f, 0.62)
		checkInt("L02.9.5-1 токен", tok, 3)
		checkInt("L02.9.5-1 сравнений двоичный", cmps, 3)
		checkInt("L02.9.5-1 сравнений линейный", inverseCDF(f, 0.62)+1, 4)
		checkInt("L02.9.5-1 (б) Sample([6,3,1], 0.75)", sampleRaw([]float64{6, 3, 1}, 0.75), 1)
	}
	{
		z := []float64{2 * math.Ln2, math.Ln2, 0}
		ts := []float64{0.5, 1, 2}
		wantTok := []int{1, 1, 2}
		for i, t := range ts {
			f := cdf(softmax(scale(z, 1/t)))
			checkInt(fmt.Sprintf("L02.9.6-1 T=%g", t), inverseCDF(f, 0.8), wantTok[i])
		}
		check("L02.9.6-1 T=0.5 F0", cdf(softmax(scale(z, 2)))[0], 0.762, 5e-4)
		check("L02.9.6-1 T=0.5 F1", cdf(softmax(scale(z, 2)))[1], 0.952, 5e-4)
		check("L02.9.6-1 T=1 F1", cdf(softmax(z))[1], 0.857, 5e-4)
		check("L02.9.6-1 T=2 F1", cdf(softmax(scale(z, 0.5)))[1], 0.773, 0.001)
		check("L02.9.6-1 (б)", 0.6*0.5, 0.3, 1e-12)
	}
	{
		p := []float64{0.4, 0.25, 0.2, 0.1, 0.05}
		t2 := topP(p, 0.6)
		check("L02.9.7-1 top-2 p1", 0.4/(0.4+0.25), 0.615, 5e-4)
		check("L02.9.7-1 top-p 0.6 = top-2", float64(len(t2)), 2, 0)
		t8 := topP(p, 0.8)
		check("L02.9.7-1 top-p 0.8 размер", float64(len(t8)), 3, 0)
		w := []float64{0.471, 0.294, 0.235}
		for i := range t8 {
			check(fmt.Sprintf("L02.9.7-1 top-p 0.8 p%d", i+1), t8[i], w[i], 5e-4)
		}
		checkInt("L02.9.7-1 (в) нормированный", inverseCDF(cdf(t8), 0.9), 2)
		checkInt("L02.9.7-1 (в) Sample без нормировки", sampleRaw([]float64{0.4, 0.25, 0.2, 0, 0}, 0.9), 2)
	}
	se := func(p, n float64) float64 { return math.Sqrt(p * (1 - p) / n) }
	check("L02.9.8-1 σ N=400", se(0.2, 400), 0.02, 1e-12)
	check("L02.9.8-1 штук N=400", 400*se(0.2, 400), 8, 1e-9)
	check("L02.9.8-1 σ N=40000", se(0.2, 40000), 0.002, 1e-12)
	check("L02.9.8-1 (б) в σ", (95-400*0.2)/(400*se(0.2, 400)), 1.875, 1e-9)
	check("L02.9.8-1 (в) N", 0.25/(0.001*0.001), 250000, 1e-6)

	// ---------- 10. N-граммы ----------
	vocab := []rune{'б', 'а', 'р', 'н'}
	m0 := newBigram("барабан", vocab, 0)
	check("L02.10.1-1 p(а|б)", m0.prob('б', 'а'), 1, 1e-12)
	check("L02.10.1-1 p(р|а)", m0.prob('а', 'р'), 1.0/3, 1e-12)
	check("L02.10.1-1 Σcount", m0.totals[bos]+m0.totals['б']+m0.totals['а']+m0.totals['р'], 7, 0)
	pw := m0.stringProb("барабан")
	check("L02.10.1-1 p(барабан)", pw, 0.0370, 5e-5)
	check("L02.10.1-1 NLL слова", -math.Log(pw), 3.296, 5e-4)
	check("L02.10.1-1 NLL на символ", -math.Log(pw)/7, 0.471, 5e-4)
	check("L02.10.1-1 PPL", math.Exp(-math.Log(pw)/7), 1.601, 5e-4)
	check("L02.10.1-1 (г) p(бара)", m0.stringProb("бара"), 1.0/3, 1e-12)
	check("L02.10.2-1 (а) p(нар)", m0.stringProb("нар"), 0, 0)
	m1 := newBigram("барабан", vocab, 1)
	check("L02.10.2-1 p1(р|а)", m1.prob('а', 'р'), 0.286, 5e-4)
	check("L02.10.2-1 p1(а|а)", m1.prob('а', 'а'), 0.143, 5e-4)
	{
		s := 0.0
		for _, r := range vocab {
			s += m1.prob('а', r)
		}
		check("L02.10.2-1 нормировка", s, 1, 1e-12)
	}
	check("L02.10.2-1 p1(н|BOS)", m1.prob(bos, 'н'), 0.2, 1e-12)
	check("L02.10.2-1 p1(а|н)", m1.prob('н', 'а'), 0.25, 1e-12)
	check("L02.10.2-1 p1(нар)", m1.stringProb("нар"), 0.0143, 5e-5)
	m01 := newBigram("барабан", vocab, 0.1)
	check("L02.10.2-2 p0.1(р|а)", m01.prob('а', 'р'), 0.324, 5e-4)
	check("L02.10.2-2 p0.1(а|а)", m01.prob('а', 'а'), 0.029, 5e-4)
	check("L02.10.2-2 фиктивных k=0.1", 0.1*4/(3+0.1*4), 0.118, 5e-4)
	check("L02.10.2-2 фиктивных k=1", 1*4/(3+1*4.0), 0.571, 5e-4)
	check("L02.10.2-2 (в)", 56.0/(5+56), 0.918, 5e-4)
	check("L02.10.3-1 33^3", math.Pow(33, 3), 35937, 0)
	check("L02.10.3-1 на контекст", 1e6/math.Pow(33, 3), 27.8, 0.05)
	check("L02.10.3-1 триграммы", math.Pow(1e4, 2), 1e8, 0)
	check("L02.10.3-1 4-граммы", math.Pow(1e4, 3), 1e12, 0)
	check("L02.10.3-1 4-граммы на контекст", 1e9/math.Pow(1e4, 3), 0.001, 1e-12)
	{
		p := []float64{0.64, 0.16, 0.16, 0.04}
		lnp := make([]float64, len(p))
		for i, v := range p {
			lnp[i] = math.Log(v)
		}
		w05 := []float64{0.886, 0.0554, 0.0554, 0.0035}
		for i, v := range softmax(scale(lnp, 2)) {
			check(fmt.Sprintf("L02.10.4-1 T=0.5 p%d", i+1), v, w05[i], 5e-4)
		}
		w2 := []float64{0.444, 0.222, 0.222, 0.111}
		for i, v := range softmax(scale(lnp, 0.5)) {
			check(fmt.Sprintf("L02.10.4-1 T=2 p%d", i+1), v, w2[i], 5e-4)
		}
		check("L02.10.4-1 сумма квадратов", 0.4096+0.0256+0.0256+0.0016, 0.4624, 1e-12)
		lnz := append(scale(lnp, 1.0/100), math.Inf(-1))
		check("L02.10.4-1 (в) p=0 при T=100", softmax(lnz)[4], 0, 0)
	}
	{
		next := map[rune]rune{' ': 'н', 'н': 'а', 'а': ' ', 'О': 'н'}
		out, cur := []rune{'О'}, 'О'
		for i := 0; i < 12; i++ {
			cur = next[cur]
			out = append(out, cur)
		}
		if string(out) != "Она на на на " {
			failed++
			fmt.Printf("FAIL L02.10.4-2 got=%q want=%q\n", string(out), "Она на на на ")
		} else {
			fmt.Println("OK  L02.10.4-2 greedy")
		}
		total++
	}

	fmt.Printf("\n%d/%d OK\n", total-failed, total)
	if failed > 0 {
		os.Exit(1)
	}
}

func boolf(b bool) float64 {
	if b {
		return 1
	}
	return 0
}

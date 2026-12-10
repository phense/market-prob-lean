import MarketProbLean.Basic

namespace MarketProbLean

theorem sq_nonneg (x : Rat) : 0 ≤ x * x := by
  cases (Rat.le_total (a := 0) (b := x)) with
  | inl h => exact Rat.mul_nonneg h h
  | inr h =>
    have h' : 0 ≤ -x := by grind
    have eq : x * x = (-x) * (-x) := by grind
    rw [eq]
    exact Rat.mul_nonneg h' h'

theorem sq_eq_zero_iff (x : Rat) : x * x = 0 ↔ x = 0 := by
  constructor
  · intro h
    cases (Rat.le_total (a := 0) (b := x)) with
    | inl h0 =>
      by_cases hx : x = 0
      · exact hx
      · have hpos : 0 < x := Rat.lt_of_le_of_ne h0 (Ne.symm hx)
        have hmul : 0 < x * x := Rat.mul_pos hpos hpos
        grind
    | inr h0 =>
      by_cases hx : x = 0
      · exact hx
      · have hpos : 0 < -x := by
          have : x < 0 := Rat.lt_of_le_of_ne h0 hx
          grind
        have hmul : 0 < (-x) * (-x) := Rat.mul_pos hpos hpos
        have eq : (-x) * (-x) = x * x := by grind
        grind
  · intro h
    subst h
    grind

theorem rat_mul_le_mul {a b c d : Rat} (hac : a ≤ c) (hbd : b ≤ d)
    (ha : 0 ≤ a) (hd : 0 ≤ d) : a * b ≤ c * d :=
  Rat.le_trans (Rat.mul_le_mul_of_nonneg_left hbd ha) (Rat.mul_le_mul_of_nonneg_right hac hd)

/-- Instantaneous Brier loss `(p - y)^2`. -/
def brierLoss (p : Rat) (y : Bool) : Rat :=
  (p - outcomeVal y) * (p - outcomeVal y)

theorem brierLoss_nonneg (p : Rat) (y : Bool) : 0 ≤ brierLoss p y :=
  sq_nonneg (p - outcomeVal y)

theorem brierLoss_le_one (p : Rat) (h0 : 0 ≤ p) (h1 : p ≤ 1) (y : Bool) :
    brierLoss p y ≤ 1 := by
  cases y
  · -- outcomeVal false = 0 -> p * p ≤ 1
    simp only [brierLoss, outcomeVal_false]
    have hsub : p - 0 = p := by grind
    rw [hsub]
    have hm : p * p ≤ 1 * 1 := rat_mul_le_mul h1 h1 h0 (by grind)
    grind
  · -- outcomeVal true = 1 -> (p - 1)^2 = (1 - p)^2 ≤ 1
    simp only [brierLoss, outcomeVal_true]
    have h0' : 0 ≤ 1 - p := by grind
    have h1' : 1 - p ≤ 1 := by grind
    have hm : (1 - p) * (1 - p) ≤ 1 * 1 := rat_mul_le_mul h1' h1' h0' (by grind)
    have eq : (p - 1) * (p - 1) = (1 - p) * (1 - p) := by grind
    rw [eq]
    grind

/-- Expected Brier loss under true outcome probability `q` when forecasting `p`. -/
def expectedBrier (q p : Rat) : Rat :=
  q * brierLoss p true + (1 - q) * brierLoss p false

/-- Murphy / quadratic decomposition: forecasting `p` instead of `q` adds penalty `(p - q)^2`. -/
theorem expectedBrier_eq_variance_add_sq (q p : Rat) :
    expectedBrier q p = expectedBrier q q + (p - q) * (p - q) := by
  simp only [expectedBrier, brierLoss, outcomeVal_true, outcomeVal_false]
  grind

/-- Strict propriety of the Brier score: expected loss is uniquely minimized at the true probability `q`. -/
theorem brier_strictly_proper (q p : Rat) :
    expectedBrier q q ≤ expectedBrier q p ∧
      (expectedBrier q p = expectedBrier q q ↔ p = q) := by
  have hdec := expectedBrier_eq_variance_add_sq q p
  have hsq := sq_nonneg (p - q)
  constructor
  · grind
  · constructor
    · intro heq
      have hz : (p - q) * (p - q) = 0 := by grind
      have hpq : p - q = 0 := (sq_eq_zero_iff (p - q)).mp hz
      grind
    · intro hpq
      subst hpq
      rfl

/-- Per-round Brier improvement of model `p` over baseline `p0`. -/
def brierDiff (p0 p : Rat) (y : Bool) : Rat :=
  brierLoss p0 y - brierLoss p y

theorem brierDiff_ge_neg_one (p0 p : Rat) (h0a : 0 ≤ p0) (h0b : p0 ≤ 1)
    (h1a : 0 ≤ p) (h1b : p ≤ 1) (y : Bool) : -1 ≤ brierDiff p0 p y := by
  have ha := brierLoss_nonneg p0 y
  have hb := brierLoss_le_one p h1a h1b y
  have _ := h0a
  have _ := h0b
  unfold brierDiff
  grind

theorem brierDiff_le_one (p0 p : Rat) (h0a : 0 ≤ p0) (h0b : p0 ≤ 1)
    (h1a : 0 ≤ p) (h1b : p ≤ 1) (y : Bool) : brierDiff p0 p y ≤ 1 := by
  have ha := brierLoss_le_one p0 h0a h0b y
  have hb := brierLoss_nonneg p y
  have _ := h1a
  have _ := h1b
  unfold brierDiff
  grind

def expectedBrierDiff (q p0 p : Rat) : Rat :=
  q * brierDiff p0 p true + (1 - q) * brierDiff p0 p false

theorem expectedBrierDiff_eq (q p0 p : Rat) :
    expectedBrierDiff q p0 p = expectedBrier q p0 - expectedBrier q p := by
  simp only [expectedBrierDiff, brierDiff, expectedBrier]
  grind

/-- Mean model Brier loss over a list of forecast records (0 on empty list). -/
def meanBrier (recs : List ForecastRecord) : Rat :=
  if recs.isEmpty then 0
  else
    let total := recs.foldl (fun acc r => acc + brierLoss r.pred.val r.outcome) 0
    total / (recs.length : Rat)

/-- Mean baseline Brier loss over a list of forecast records (0 on empty list). -/
def meanBaselineBrier (recs : List ForecastRecord) : Rat :=
  if recs.isEmpty then 0
  else
    let total := recs.foldl (fun acc r => acc + brierLoss r.baseline.val r.outcome) 0
    total / (recs.length : Rat)

/-- Brier Skill Score `1 - meanBrier / meanBaselineBrier`, or `none` if baseline Brier is 0. -/
def brierSkillScore (recs : List ForecastRecord) : Option Rat :=
  let base := meanBaselineBrier recs
  if base == 0 then none
  else some (1 - meanBrier recs / base)

end MarketProbLean

namespace MarketProbLean

/-- A probability value in `[0, 1]` backed by an exact rational number. -/
structure Prob where
  val : Rat
  nonneg : 0 ≤ val
  le_one : val ≤ 1
  deriving DecidableEq, Repr

namespace Prob

def half : Prob := ⟨1 / 2, by grind, by grind⟩

def mkChecked? (r : Rat) : Option Prob :=
  if h0 : 0 ≤ r then
    if h1 : r ≤ 1 then some ⟨r, h0, h1⟩
    else none
  else none

theorem ext {p q : Prob} (h : p.val = q.val) : p = q := by
  cases p
  cases q
  simp only at h
  subst h
  rfl

end Prob

/-- Numeric `{0, 1}` encoding of a binary market event (`true` = event occurred). -/
def outcomeVal (y : Bool) : Rat :=
  if y then 1 else 0

@[simp] theorem outcomeVal_true : outcomeVal true = 1 := rfl
@[simp] theorem outcomeVal_false : outcomeVal false = 0 := rfl

theorem outcomeVal_nonneg (y : Bool) : 0 ≤ outcomeVal y := by
  cases y <;> decide

theorem outcomeVal_le_one (y : Bool) : outcomeVal y ≤ 1 := by
  cases y <;> decide

/-- A single out-of-sample probabilistic forecast paired with a causal baseline and outcome. -/
structure ForecastRecord where
  date : String
  pred : Prob
  baseline : Prob
  outcome : Bool
  deriving DecidableEq, Repr

/-- Any forecasting procedure wrapped in `CausalForecaster` takes only a prefix of past observations. -/
structure CausalForecaster (Obs : Type) where
  predict : List Obs → Prob

/-- Evaluate a causal forecaster at step `t` strictly on the prefix `obs.take t`. -/
def evalCausal {Obs : Type} (f : CausalForecaster Obs) (obs : List Obs) (t : Nat) : Prob :=
  f.predict (obs.take t)

/-- Prefix invariance: two observation streams agreeing strictly before `t` yield identical forecasts at `t`. -/
theorem causal_prefix_invariance {Obs : Type} (f : CausalForecaster Obs)
    (obs₁ obs₂ : List Obs) (t : Nat) (h : obs₁.take t = obs₂.take t) :
    evalCausal f obs₁ t = evalCausal f obs₂ t := by
  simp [evalCausal, h]

/-- Appending future observations at indices `≥ t` cannot change the causal forecast at `t`. -/
theorem causal_future_invariant {Obs : Type} (f : CausalForecaster Obs)
    (prefixObs futureObs : List Obs) :
    evalCausal f (prefixObs ++ futureObs) prefixObs.length =
      evalCausal f prefixObs prefixObs.length := by
  simp [evalCausal]

theorem rat_div_nonneg {a b : Rat} (ha : 0 ≤ a) (hb : 0 < b) : 0 ≤ a / b := by
  have hinv : 0 ≤ b⁻¹ := Rat.le_of_lt (Rat.inv_pos.mpr hb)
  rw [Rat.div_def]
  exact Rat.mul_nonneg ha hinv

theorem rat_div_le_div_of_nonneg_right {a b c : Rat} (hab : a ≤ b) (hc : 0 < c) :
    a / c ≤ b / c := by
  rw [Rat.div_def, Rat.div_def]
  exact Rat.mul_le_mul_of_nonneg_right hab (Rat.le_of_lt (Rat.inv_pos.mpr hc))

theorem floor_nonneg_of_nonneg (x : Rat) (hx : 0 ≤ x) : 0 ≤ x.floor := by
  rw [Rat.floor_def]
  have h := (Rat.le_iff 0 x).mp hx
  have h0num : (0 : Rat).num = 0 := rfl
  have h0den : (0 : Rat).den = 1 := rfl
  have hnum : 0 ≤ x.num := by
    rw [h0num, h0den] at h
    omega
  have hden : (0 : Int) ≤ Int.ofNat x.den := Int.natCast_nonneg x.den
  exact Int.ediv_nonneg hnum hden

/-- Conservative rational floor quantization to grid `1 / scale` (rounds downward, never upward). -/
def floorToScale (scale : Nat) (x : Rat) : Rat :=
  ((x * (scale : Rat)).floor : Rat) / (scale : Rat)

theorem floorToScale_le (scale : Nat) (hScale : 0 < scale) (x : Rat) :
    floorToScale scale x ≤ x := by
  have hsPos : (0 : Rat) < (scale : Rat) := Rat.natCast_pos.mpr hScale
  have hsNe : (scale : Rat) ≠ 0 := Rat.ne_of_gt hsPos
  have hfl : ((x * (scale : Rat)).floor : Rat) ≤ x * (scale : Rat) := Rat.floor_le (x * (scale : Rat))
  have hdiv : ((x * (scale : Rat)).floor : Rat) / (scale : Rat) ≤ (x * (scale : Rat)) / (scale : Rat) :=
    rat_div_le_div_of_nonneg_right hfl hsPos
  simpa [floorToScale, Rat.mul_div_cancel hsNe] using hdiv

theorem floorToScale_nonneg (scale : Nat) (hScale : 0 < scale) (x : Rat) (hx : 0 ≤ x) :
    0 ≤ floorToScale scale x := by
  have hsPos : (0 : Rat) < (scale : Rat) := Rat.natCast_pos.mpr hScale
  have hsNonneg : (0 : Rat) ≤ (scale : Rat) := Rat.le_of_lt hsPos
  have hprod : 0 ≤ x * (scale : Rat) := Rat.mul_nonneg hx hsNonneg
  have hfl : (0 : Rat) ≤ ((x * (scale : Rat)).floor : Rat) :=
    Rat.intCast_nonneg.mpr (floor_nonneg_of_nonneg (x * (scale : Rat)) hprod)
  exact rat_div_nonneg hfl hsPos

end MarketProbLean

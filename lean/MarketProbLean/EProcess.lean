import MarketProbLean.Brier

namespace MarketProbLean

/-- Finite-horizon binary probability tree whose node probabilities may depend arbitrarily on history. -/
inductive ProbTree : Nat → Type where
  | leaf : ProbTree 0
  | node : {n : Nat} → (q : Rat) → 0 ≤ q → q ≤ 1 → ProbTree n → ProbTree n → ProbTree (n + 1)

/-- One-step betting factor for Brier skill against a baseline forecast `p0`. -/
def skillFactor (lam p0 p : Rat) (y : Bool) : Rat :=
  1 + lam * brierDiff p0 p y

/-- One-step betting factor for probability calibration (`E[Y | hist] = p`). -/
def calFactor (lam p : Rat) (y : Bool) : Rat :=
  1 + lam * (outcomeVal y - p)

theorem skillFactor_nonneg (lam p0 p : Rat) (hlam0 : 0 ≤ lam) (hlam1 : lam ≤ 1)
    (h0a : 0 ≤ p0) (h0b : p0 ≤ 1) (h1a : 0 ≤ p) (h1b : p ≤ 1) (y : Bool) :
    0 ≤ skillFactor lam p0 p y := by
  have hd : -1 ≤ brierDiff p0 p y := brierDiff_ge_neg_one p0 p h0a h0b h1a h1b y
  have hdp1 : 0 ≤ brierDiff p0 p y + 1 := by grind
  have hmul : 0 ≤ lam * (brierDiff p0 p y + 1) := Rat.mul_nonneg hlam0 hdp1
  unfold skillFactor
  grind

theorem skillFactor_expected_le_one_under_null (q lam p0 p : Rat)
    (hlam0 : 0 ≤ lam) (hnull : expectedBrierDiff q p0 p ≤ 0) :
    q * skillFactor lam p0 p true + (1 - q) * skillFactor lam p0 p false ≤ 1 := by
  have hmul : lam * expectedBrierDiff q p0 p ≤ lam * 0 :=
    Rat.mul_le_mul_of_nonneg_left hnull hlam0
  simp only [skillFactor, expectedBrierDiff] at *
  grind

theorem calFactor_nonneg (lam p : Rat) (hlam0 : -1 ≤ lam) (hlam1 : lam ≤ 1)
    (hp0 : 0 ≤ p) (hp1 : p ≤ 1) (y : Bool) :
    0 ≤ calFactor lam p y := by
  unfold calFactor
  cases y
  · -- outcomeVal false = 0 -> 1 - lam * p ≥ 0
    simp only [outcomeVal_false]
    have hmp : lam * p ≤ 1 * 1 := by
      cases (Rat.le_total (a := 0) (b := lam)) with
      | inl hl0 => exact rat_mul_le_mul hlam1 hp1 hl0 (by grind)
      | inr hl0 =>
        have : lam * p ≤ 0 * p := Rat.mul_le_mul_of_nonneg_right hl0 hp0
        grind
    grind
  · -- outcomeVal true = 1 -> 1 + lam * (1 - p) ≥ 0
    simp only [outcomeVal_true]
    have h1p0 : 0 ≤ 1 - p := by grind
    have h1p1 : 1 - p ≤ 1 := by grind
    have hneg : -lam ≤ 1 := by grind
    have hmp : (-lam) * (1 - p) ≤ 1 * 1 := by
      cases (Rat.le_total (a := 0) (b := -lam)) with
      | inl hl0 => exact rat_mul_le_mul hneg h1p1 hl0 (by grind)
      | inr hl0 =>
        have : (-lam) * (1 - p) ≤ 0 * (1 - p) := Rat.mul_le_mul_of_nonneg_right hl0 h1p0
        grind
    grind

theorem calFactor_expected_eq_one_under_calibrated (q lam : Rat) :
    q * calFactor lam q true + (1 - q) * calFactor lam q false = 1 := by
  simp only [calFactor, outcomeVal_true, outcomeVal_false]
  grind

/-- Nonnegative supermartingale property for a sequential multiplier `mult` on a probability tree. -/
def IsSupermartingaleTree (mult : List Bool → Bool → Rat) :
    {n : Nat} → ProbTree n → List Bool → Prop
  | 0, .leaf, _ => True
  | _ + 1, .node q _ _ tTrue tFalse, hist =>
      0 ≤ mult hist true ∧
      0 ≤ mult hist false ∧
      q * mult hist true + (1 - q) * mult hist false ≤ 1 ∧
      IsSupermartingaleTree mult tTrue (hist ++ [true]) ∧
      IsSupermartingaleTree mult tFalse (hist ++ [false])

/-- Expected stopped wealth at threshold `thresh` (used in the single-process Ville proof). -/
def stoppedWealth (mult : List Bool → Bool → Rat) (thresh : Rat) :
    {n : Nat} → ProbTree n → List Bool → Rat → Rat
  | 0, .leaf, _, w => w
  | _ + 1, .node q _ _ tTrue tFalse, hist, w =>
      if thresh ≤ w then w
      else
        q * stoppedWealth mult thresh tTrue (hist ++ [true]) (w * mult hist true) +
        (1 - q) * stoppedWealth mult thresh tFalse (hist ++ [false]) (w * mult hist false)

/-- Probability of ever hitting `thresh` along the probability tree. -/
def hitProb (mult : List Bool → Bool → Rat) (thresh : Rat) :
    {n : Nat} → ProbTree n → List Bool → Rat → Rat
  | 0, .leaf, _, w => if thresh ≤ w then 1 else 0
  | _ + 1, .node q _ _ tTrue tFalse, hist, w =>
      if thresh ≤ w then 1
      else
        q * hitProb mult thresh tTrue (hist ++ [true]) (w * mult hist true) +
        (1 - q) * hitProb mult thresh tFalse (hist ++ [false]) (w * mult hist false)

theorem stoppedWealth_nonneg (mult : List Bool → Bool → Rat) (thresh : Rat) :
    {n : Nat} → (tree : ProbTree n) → (hist : List Bool) → (w : Rat) →
    0 ≤ w → IsSupermartingaleTree mult tree hist →
    0 ≤ stoppedWealth mult thresh tree hist w
  | 0, .leaf, _, w, hw, _ => hw
  | _ + 1, .node q hq0 hq1 tTrue tFalse, hist, w, hw, hsm => by
      rcases hsm with ⟨hmT, hmF, _, hsmT, hsmF⟩
      simp only [stoppedWealth]
      split
      · exact hw
      · have hsT : 0 ≤ stoppedWealth mult thresh tTrue (hist ++ [true]) (w * mult hist true) :=
          stoppedWealth_nonneg mult thresh tTrue (hist ++ [true]) (w * mult hist true)
            (Rat.mul_nonneg hw hmT) hsmT
        have hsF : 0 ≤ stoppedWealth mult thresh tFalse (hist ++ [false]) (w * mult hist false) :=
          stoppedWealth_nonneg mult thresh tFalse (hist ++ [false]) (w * mult hist false)
            (Rat.mul_nonneg hw hmF) hsmF
        have h1q : 0 ≤ 1 - q := by grind
        exact Rat.add_nonneg (Rat.mul_nonneg hq0 hsT) (Rat.mul_nonneg h1q hsF)

theorem stoppedWealth_le_start (mult : List Bool → Bool → Rat) (thresh : Rat) :
    {n : Nat} → (tree : ProbTree n) → (hist : List Bool) → (w : Rat) →
    0 ≤ w → IsSupermartingaleTree mult tree hist →
    stoppedWealth mult thresh tree hist w ≤ w
  | 0, .leaf, _, w, _, _ => Rat.le_refl
  | _ + 1, .node q hq0 hq1 tTrue tFalse, hist, w, hw, hsm => by
      rcases hsm with ⟨hmT, hmF, hexp, hsmT, hsmF⟩
      simp only [stoppedWealth]
      split
      · exact Rat.le_refl
      · have hIH_T : stoppedWealth mult thresh tTrue (hist ++ [true]) (w * mult hist true) ≤
            w * mult hist true :=
          stoppedWealth_le_start mult thresh tTrue (hist ++ [true]) (w * mult hist true)
            (Rat.mul_nonneg hw hmT) hsmT
        have hIH_F : stoppedWealth mult thresh tFalse (hist ++ [false]) (w * mult hist false) ≤
            w * mult hist false :=
          stoppedWealth_le_start mult thresh tFalse (hist ++ [false]) (w * mult hist false)
            (Rat.mul_nonneg hw hmF) hsmF
        have h1q : 0 ≤ 1 - q := by grind
        have hL : q * stoppedWealth mult thresh tTrue (hist ++ [true]) (w * mult hist true) ≤
            q * (w * mult hist true) := Rat.mul_le_mul_of_nonneg_left hIH_T hq0
        have hR : (1 - q) * stoppedWealth mult thresh tFalse (hist ++ [false]) (w * mult hist false) ≤
            (1 - q) * (w * mult hist false) := Rat.mul_le_mul_of_nonneg_left hIH_F h1q
        have hComb : q * (w * mult hist true) + (1 - q) * (w * mult hist false) =
            w * (q * mult hist true + (1 - q) * mult hist false) := by grind
        have hW : w * (q * mult hist true + (1 - q) * mult hist false) ≤ w * 1 :=
          Rat.mul_le_mul_of_nonneg_left hexp hw
        grind

theorem thresh_mul_hitProb_le_stoppedWealth (mult : List Bool → Bool → Rat) (thresh : Rat)
    (hth : 0 ≤ thresh) :
    {n : Nat} → (tree : ProbTree n) → (hist : List Bool) → (w : Rat) →
    0 ≤ w → IsSupermartingaleTree mult tree hist →
    thresh * hitProb mult thresh tree hist w ≤ stoppedWealth mult thresh tree hist w
  | 0, .leaf, _, w, hw, _ => by
      simp only [hitProb, stoppedWealth]
      split
      · rename_i hle
        grind
      · have : thresh * 0 = 0 := by grind
        rw [this]
        exact hw
  | _ + 1, .node q hq0 hq1 tTrue tFalse, hist, w, hw, hsm => by
      rcases hsm with ⟨hmT, hmF, _, hsmT, hsmF⟩
      simp only [hitProb, stoppedWealth]
      split
      · rename_i hle
        grind
      · have hIH_T : thresh * hitProb mult thresh tTrue (hist ++ [true]) (w * mult hist true) ≤
            stoppedWealth mult thresh tTrue (hist ++ [true]) (w * mult hist true) :=
          thresh_mul_hitProb_le_stoppedWealth mult thresh hth tTrue (hist ++ [true])
            (w * mult hist true) (Rat.mul_nonneg hw hmT) hsmT
        have hIH_F : thresh * hitProb mult thresh tFalse (hist ++ [false]) (w * mult hist false) ≤
            stoppedWealth mult thresh tFalse (hist ++ [false]) (w * mult hist false) :=
          thresh_mul_hitProb_le_stoppedWealth mult thresh hth tFalse (hist ++ [false])
            (w * mult hist false) (Rat.mul_nonneg hw hmF) hsmF
        have h1q : 0 ≤ 1 - q := by grind
        have hL : q * (thresh * hitProb mult thresh tTrue (hist ++ [true]) (w * mult hist true)) ≤
            q * stoppedWealth mult thresh tTrue (hist ++ [true]) (w * mult hist true) :=
          Rat.mul_le_mul_of_nonneg_left hIH_T hq0
        have hR : (1 - q) * (thresh * hitProb mult thresh tFalse (hist ++ [false]) (w * mult hist false)) ≤
            (1 - q) * stoppedWealth mult thresh tFalse (hist ++ [false]) (w * mult hist false) :=
          Rat.mul_le_mul_of_nonneg_left hIH_F h1q
        grind

/-- Finite-horizon Ville's maximal inequality: under any supermartingale null tree,
    the probability of ever reaching wealth `1 / α` from starting wealth `1` is at most `α`. -/
theorem ville_inequality (mult : List Bool → Bool → Rat) (α : Rat) (hα : 0 < α)
    {n : Nat} (tree : ProbTree n) (hsm : IsSupermartingaleTree mult tree []) :
    hitProb mult (1 / α) tree [] 1 ≤ α := by
  have hinvPos : 0 < (1 : Rat) / α := by
    rw [Rat.div_def, Rat.one_mul]
    exact Rat.inv_pos.mpr hα
  have hinvNonneg : 0 ≤ (1 : Rat) / α := Rat.le_of_lt hinvPos
  have h1 := thresh_mul_hitProb_le_stoppedWealth mult (1 / α) hinvNonneg tree [] 1 (by grind) hsm
  have h2 := stoppedWealth_le_start mult (1 / α) tree [] 1 (by grind) hsm
  have hmul : (1 / α) * hitProb mult (1 / α) tree [] 1 ≤ 1 := Rat.le_trans h1 h2
  have hαnonneg : 0 ≤ α := Rat.le_of_lt hα
  have hαne : α ≠ 0 := Rat.ne_of_gt hα
  have hscaled := Rat.mul_le_mul_of_nonneg_left hmul hαnonneg
  have hcancel : α * ((1 / α) * hitProb mult (1 / α) tree [] 1) =
      hitProb mult (1 / α) tree [] 1 := by
    have : α * (1 / α) = 1 := by
      rw [Rat.div_def, Rat.one_mul]
      exact Rat.mul_inv_cancel α hαne
    grind
  grind

/-! ### Floored Mixture Supermartingales (exact match to executable `Audit.lean`) -/

def dot (weights ws : List Rat) : Rat :=
  match weights, ws with
  | [], _ => 0
  | _, [] => 0
  | wt :: wts, w :: rest => wt * w + dot wts rest

def stepWealths (scale : Nat) (mults : List (List Bool → Bool → Rat))
    (hist : List Bool) (b : Bool) (ws : List Rat) : List Rat :=
  match mults, ws with
  | [], _ => []
  | _, [] => []
  | m :: ms, w :: rest => floorToScale scale (w * m hist b) :: stepWealths scale ms hist b rest

def AllNonneg (xs : List Rat) : Prop :=
  ∀ x, x ∈ xs → 0 ≤ x

theorem allNonneg_replicate_one (k : Nat) : AllNonneg (List.replicate k (1 : Rat)) := by
  intro x hx
  have h1 : x = 1 := List.eq_of_mem_replicate hx
  subst h1
  grind

theorem dot_nonneg (weights ws : List Rat) (hwts : AllNonneg weights) (hws : AllNonneg ws) :
    0 ≤ dot weights ws := by
  induction weights generalizing ws with
  | nil => simp [dot]
  | cons wt wts ih =>
    cases ws with
    | nil => simp [dot]
    | cons w rest =>
      have hwt : 0 ≤ wt := hwts wt (by simp)
      have hw : 0 ≤ w := hws w (by simp)
      have hwts' : AllNonneg wts := fun x hx => hwts x (by simp [hx])
      have hws' : AllNonneg rest := fun x hx => hws x (by simp [hx])
      have htail : 0 ≤ dot wts rest := ih rest hwts' hws'
      have _ := hwt
      have _ := hw
      have _ := htail
      have hmul : 0 ≤ wt * w := Rat.mul_nonneg hwt hw
      simp only [dot]
      exact Rat.add_nonneg hmul htail

theorem dot_replicate_one (weights : List Rat) :
    dot weights (List.replicate weights.length (1 : Rat)) = weights.sum := by
  induction weights with
  | nil => simp [dot]
  | cons wt wts ih =>
    simp [dot, List.replicate_succ, ih]

theorem allNonneg_stepWealths (scale : Nat) (hScale : 0 < scale)
    (mults : List (List Bool → Bool → Rat)) (hist : List Bool) (b : Bool) (ws : List Rat)
    (hws : AllNonneg ws)
    (hm : ∀ m, m ∈ mults → 0 ≤ m hist b) :
    AllNonneg (stepWealths scale mults hist b ws) := by
  induction mults generalizing ws with
  | nil =>
    intro x hx
    simp [stepWealths] at hx
  | cons m ms ih =>
    cases ws with
    | nil =>
      intro x hx
      simp [stepWealths] at hx
    | cons w rest =>
      intro x hx
      simp only [stepWealths, List.mem_cons] at hx
      have hw : 0 ≤ w := hws w (by simp)
      have hm0 : 0 ≤ m hist b := hm m (by simp)
      rcases hx with rfl | hxrest
      · exact floorToScale_nonneg scale hScale (w * m hist b) (Rat.mul_nonneg hw hm0)
      · exact ih rest (fun y hy => hws y (by simp [hy])) (fun m' hm' => hm m' (by simp [hm'])) x hxrest

theorem dot_stepWealths_le (scale : Nat) (hScale : 0 < scale) (q : Rat) (hq0 : 0 ≤ q) (hq1 : q ≤ 1)
    (weights : List Rat) (mults : List (List Bool → Bool → Rat))
    (hist : List Bool) (ws : List Rat)
    (hwts : AllNonneg weights) (hws : AllNonneg ws)
    (hm : ∀ m, m ∈ mults → 0 ≤ m hist true ∧ 0 ≤ m hist false ∧
        q * m hist true + (1 - q) * m hist false ≤ 1) :
    q * dot weights (stepWealths scale mults hist true ws) +
      (1 - q) * dot weights (stepWealths scale mults hist false ws) ≤ dot weights ws := by
  induction weights generalizing mults ws with
  | nil => simp [dot]; grind
  | cons wt wts ih =>
    cases mults with
    | nil =>
      simp only [stepWealths, dot]
      have hnonneg : 0 ≤ dot (wt :: wts) ws := dot_nonneg (wt :: wts) ws hwts hws
      grind
    | cons m ms =>
      cases ws with
      | nil => simp [stepWealths, dot]; grind
      | cons w rest =>
        have hwt : 0 ≤ wt := hwts wt (by simp)
        have hw : 0 ≤ w := hws w (by simp)
        have hmHead := hm m (by simp)
        rcases hmHead with ⟨_, _, hexp⟩
        have hflT : floorToScale scale (w * m hist true) ≤ w * m hist true :=
          floorToScale_le scale hScale (w * m hist true)
        have hflF : floorToScale scale (w * m hist false) ≤ w * m hist false :=
          floorToScale_le scale hScale (w * m hist false)
        have hwts' : AllNonneg wts := fun x hx => hwts x (by simp [hx])
        have hws' : AllNonneg rest := fun x hx => hws x (by simp [hx])
        have hm' : ∀ m', m' ∈ ms → 0 ≤ m' hist true ∧ 0 ≤ m' hist false ∧
            q * m' hist true + (1 - q) * m' hist false ≤ 1 := fun m' hm' => hm m' (by simp [hm'])
        have hIH := ih ms rest hwts' hws' hm'
        have h1q : 0 ≤ 1 - q := by grind
        have hHeadT : wt * floorToScale scale (w * m hist true) ≤ wt * (w * m hist true) :=
          Rat.mul_le_mul_of_nonneg_left hflT hwt
        have hHeadF : wt * floorToScale scale (w * m hist false) ≤ wt * (w * m hist false) :=
          Rat.mul_le_mul_of_nonneg_left hflF hwt
        have hHeadQT : q * (wt * floorToScale scale (w * m hist true)) ≤ q * (wt * (w * m hist true)) :=
          Rat.mul_le_mul_of_nonneg_left hHeadT hq0
        have hHeadQF : (1 - q) * (wt * floorToScale scale (w * m hist false)) ≤
            (1 - q) * (wt * (w * m hist false)) :=
          Rat.mul_le_mul_of_nonneg_left hHeadF h1q
        have hExpW : w * (q * m hist true + (1 - q) * m hist false) ≤ w * 1 :=
          Rat.mul_le_mul_of_nonneg_left hexp hw
        have hExpWt : wt * (w * (q * m hist true + (1 - q) * m hist false)) ≤ wt * (w * 1) :=
          Rat.mul_le_mul_of_nonneg_left hExpW hwt
        simp only [stepWealths, dot]
        grind

def stoppedMixWealth (mults : List (List Bool → Bool → Rat)) (weights : List Rat) (scale : Nat)
    (thresh : Rat) : {n : Nat} → ProbTree n → List Bool → List Rat → Rat
  | 0, .leaf, _, ws => dot weights ws
  | _ + 1, .node q _ _ tTrue tFalse, hist, ws =>
      if thresh ≤ dot weights ws then dot weights ws
      else
        q * stoppedMixWealth mults weights scale thresh tTrue (hist ++ [true])
              (stepWealths scale mults hist true ws) +
        (1 - q) * stoppedMixWealth mults weights scale thresh tFalse (hist ++ [false])
              (stepWealths scale mults hist false ws)

def mixHitProb (mults : List (List Bool → Bool → Rat)) (weights : List Rat) (scale : Nat)
    (thresh : Rat) : {n : Nat} → ProbTree n → List Bool → List Rat → Rat
  | 0, .leaf, _, ws => if thresh ≤ dot weights ws then 1 else 0
  | _ + 1, .node q _ _ tTrue tFalse, hist, ws =>
      if thresh ≤ dot weights ws then 1
      else
        q * mixHitProb mults weights scale thresh tTrue (hist ++ [true])
              (stepWealths scale mults hist true ws) +
        (1 - q) * mixHitProb mults weights scale thresh tFalse (hist ++ [false])
              (stepWealths scale mults hist false ws)

theorem stoppedMixWealth_le_start (mults : List (List Bool → Bool → Rat)) (weights : List Rat)
    (scale : Nat) (hScale : 0 < scale) (thresh : Rat) (hwts : AllNonneg weights) :
    {n : Nat} → (tree : ProbTree n) → (hist : List Bool) → (ws : List Rat) →
    AllNonneg ws → (∀ m, m ∈ mults → IsSupermartingaleTree m tree hist) →
    stoppedMixWealth mults weights scale thresh tree hist ws ≤ dot weights ws
  | 0, .leaf, _, _, _, _ => Rat.le_refl
  | _ + 1, .node q hq0 hq1 tTrue tFalse, hist, ws, hws, hsm => by
      simp only [stoppedMixWealth]
      split
      · exact Rat.le_refl
      · have hmAt : ∀ m, m ∈ mults → 0 ≤ m hist true ∧ 0 ≤ m hist false ∧
            q * m hist true + (1 - q) * m hist false ≤ 1 := by
          intro m hm
          rcases hsm m hm with ⟨hT, hF, hexp, _, _⟩
          exact ⟨hT, hF, hexp⟩
        have hwsT : AllNonneg (stepWealths scale mults hist true ws) :=
          allNonneg_stepWealths scale hScale mults hist true ws hws (fun m hm => (hmAt m hm).1)
        have hwsF : AllNonneg (stepWealths scale mults hist false ws) :=
          allNonneg_stepWealths scale hScale mults hist false ws hws (fun m hm => (hmAt m hm).2.1)
        have hsmT : ∀ m, m ∈ mults → IsSupermartingaleTree m tTrue (hist ++ [true]) := by
          intro m hm
          exact (hsm m hm).2.2.2.1
        have hsmF : ∀ m, m ∈ mults → IsSupermartingaleTree m tFalse (hist ++ [false]) := by
          intro m hm
          exact (hsm m hm).2.2.2.2
        have hIHT := stoppedMixWealth_le_start mults weights scale hScale thresh hwts
          tTrue (hist ++ [true]) (stepWealths scale mults hist true ws) hwsT hsmT
        have hIHF := stoppedMixWealth_le_start mults weights scale hScale thresh hwts
          tFalse (hist ++ [false]) (stepWealths scale mults hist false ws) hwsF hsmF
        have h1q : 0 ≤ 1 - q := by grind
        have hL := Rat.mul_le_mul_of_nonneg_left hIHT hq0
        have hR := Rat.mul_le_mul_of_nonneg_left hIHF h1q
        have hStep := dot_stepWealths_le scale hScale q hq0 hq1 weights mults hist ws hwts hws hmAt
        grind

theorem thresh_mul_mixHitProb_le_stoppedMixWealth (mults : List (List Bool → Bool → Rat))
    (weights : List Rat) (scale : Nat) (hScale : 0 < scale) (thresh : Rat) (hth : 0 ≤ thresh)
    (hwts : AllNonneg weights) :
    {n : Nat} → (tree : ProbTree n) → (hist : List Bool) → (ws : List Rat) →
    AllNonneg ws → (∀ m, m ∈ mults → IsSupermartingaleTree m tree hist) →
    thresh * mixHitProb mults weights scale thresh tree hist ws ≤
      stoppedMixWealth mults weights scale thresh tree hist ws
  | 0, .leaf, _, ws, hws, _ => by
      simp only [mixHitProb, stoppedMixWealth]
      split
      · rename_i hle
        grind
      · have hd : 0 ≤ dot weights ws := dot_nonneg weights ws hwts hws
        have : thresh * 0 = 0 := by grind
        rw [this]
        exact hd
  | _ + 1, .node q hq0 hq1 tTrue tFalse, hist, ws, hws, hsm => by
      simp only [mixHitProb, stoppedMixWealth]
      split
      · rename_i hle
        grind
      · have hmAt : ∀ m, m ∈ mults → 0 ≤ m hist true ∧ 0 ≤ m hist false ∧
            q * m hist true + (1 - q) * m hist false ≤ 1 := by
          intro m hm
          rcases hsm m hm with ⟨hT, hF, hexp, _, _⟩
          exact ⟨hT, hF, hexp⟩
        have hwsT : AllNonneg (stepWealths scale mults hist true ws) :=
          allNonneg_stepWealths scale hScale mults hist true ws hws (fun m hm => (hmAt m hm).1)
        have hwsF : AllNonneg (stepWealths scale mults hist false ws) :=
          allNonneg_stepWealths scale hScale mults hist false ws hws (fun m hm => (hmAt m hm).2.1)
        have hsmT : ∀ m, m ∈ mults → IsSupermartingaleTree m tTrue (hist ++ [true]) := by
          intro m hm
          exact (hsm m hm).2.2.2.1
        have hsmF : ∀ m, m ∈ mults → IsSupermartingaleTree m tFalse (hist ++ [false]) := by
          intro m hm
          exact (hsm m hm).2.2.2.2
        have hIHT := thresh_mul_mixHitProb_le_stoppedMixWealth mults weights scale hScale thresh hth
          hwts tTrue (hist ++ [true]) (stepWealths scale mults hist true ws) hwsT hsmT
        have hIHF := thresh_mul_mixHitProb_le_stoppedMixWealth mults weights scale hScale thresh hth
          hwts tFalse (hist ++ [false]) (stepWealths scale mults hist false ws) hwsF hsmF
        have h1q : 0 ≤ 1 - q := by grind
        have hL := Rat.mul_le_mul_of_nonneg_left hIHT hq0
        have hR := Rat.mul_le_mul_of_nonneg_left hIHF h1q
        grind

/-- Anytime-valid Ville inequality for a conservatively floored convex mixture of supermartingales. -/
theorem floored_mixture_ville_inequality (mults : List (List Bool → Bool → Rat))
    (weights : List Rat) (scale : Nat) (hScale : 0 < scale) (α : Rat) (hα : 0 < α)
    (hwts : AllNonneg weights) (hsum : weights.sum = 1)
    {n : Nat} (tree : ProbTree n) (hsm : ∀ m, m ∈ mults → IsSupermartingaleTree m tree []) :
    mixHitProb mults weights scale (1 / α) tree [] (List.replicate weights.length 1) ≤ α := by
  have hinvPos : 0 < (1 : Rat) / α := by
    rw [Rat.div_def, Rat.one_mul]
    exact Rat.inv_pos.mpr hα
  have hinvNonneg : 0 ≤ (1 : Rat) / α := Rat.le_of_lt hinvPos
  have hws0 : AllNonneg (List.replicate weights.length (1 : Rat)) := allNonneg_replicate_one weights.length
  have h1 := thresh_mul_mixHitProb_le_stoppedMixWealth mults weights scale hScale (1 / α)
    hinvNonneg hwts tree [] (List.replicate weights.length 1) hws0 hsm
  have h2 := stoppedMixWealth_le_start mults weights scale hScale (1 / α) hwts
    tree [] (List.replicate weights.length 1) hws0 hsm
  have hdot : dot weights (List.replicate weights.length 1) = 1 := by
    rw [dot_replicate_one, hsum]
  have hmul : (1 / α) * mixHitProb mults weights scale (1 / α) tree []
      (List.replicate weights.length 1) ≤ 1 := by
    have h12 := Rat.le_trans h1 h2
    rw [hdot] at h12
    exact h12
  have hαnonneg : 0 ≤ α := Rat.le_of_lt hα
  have hαne : α ≠ 0 := Rat.ne_of_gt hα
  have hscaled := Rat.mul_le_mul_of_nonneg_left hmul hαnonneg
  have hcancel : α * ((1 / α) * mixHitProb mults weights scale (1 / α) tree []
      (List.replicate weights.length 1)) =
      mixHitProb mults weights scale (1 / α) tree [] (List.replicate weights.length 1) := by
    have : α * (1 / α) = 1 := by
      rw [Rat.div_def, Rat.one_mul]
      exact Rat.mul_inv_cancel α hαne
    grind
  grind

/-! ### Skill & Calibration Null Instantiations -/

def skillMult (f p0 : List Bool → Prob) (lam : Rat) : List Bool → Bool → Rat :=
  fun hist y => skillFactor lam (p0 hist).val (f hist).val y

def calMult (f : List Bool → Prob) (lam : Rat) : List Bool → Bool → Rat :=
  fun hist y => calFactor lam (f hist).val y

/-- Null hypothesis that forecaster `f` has expected Brier score no better than `p0` everywhere. -/
def TreeNoSkill (f p0 : List Bool → Prob) : {n : Nat} → ProbTree n → List Bool → Prop
  | 0, .leaf, _ => True
  | _ + 1, .node q _ _ tTrue tFalse, hist =>
      expectedBrierDiff q (p0 hist).val (f hist).val ≤ 0 ∧
      TreeNoSkill f p0 tTrue (hist ++ [true]) ∧
      TreeNoSkill f p0 tFalse (hist ++ [false])

/-- Null hypothesis that forecaster `f` is conditionally calibrated (`P(Y=1|hist) = f(hist)`). -/
def TreeCalibrated (f : List Bool → Prob) : {n : Nat} → ProbTree n → List Bool → Prop
  | 0, .leaf, _ => True
  | _ + 1, .node q _ _ tTrue tFalse, hist =>
      q = (f hist).val ∧
      TreeCalibrated f tTrue (hist ++ [true]) ∧
      TreeCalibrated f tFalse (hist ++ [false])

theorem skill_isSupermartingaleTree (f p0 : List Bool → Prob) (lam : Rat)
    (h0 : 0 ≤ lam) (h1 : lam ≤ 1) :
    {n : Nat} → (tree : ProbTree n) → (hist : List Bool) →
    TreeNoSkill f p0 tree hist →
    IsSupermartingaleTree (skillMult f p0 lam) tree hist
  | 0, .leaf, _, _ => trivial
  | _ + 1, .node q _ _ tTrue tFalse, hist, hns => by
      rcases hns with ⟨hnull, hT, hF⟩
      refine ⟨?_, ?_, ?_, ?_, ?_⟩
      · exact skillFactor_nonneg lam (p0 hist).val (f hist).val h0 h1
          (p0 hist).nonneg (p0 hist).le_one (f hist).nonneg (f hist).le_one true
      · exact skillFactor_nonneg lam (p0 hist).val (f hist).val h0 h1
          (p0 hist).nonneg (p0 hist).le_one (f hist).nonneg (f hist).le_one false
      · exact skillFactor_expected_le_one_under_null q lam (p0 hist).val (f hist).val h0 hnull
      · exact skill_isSupermartingaleTree f p0 lam h0 h1 tTrue (hist ++ [true]) hT
      · exact skill_isSupermartingaleTree f p0 lam h0 h1 tFalse (hist ++ [false]) hF

theorem cal_isSupermartingaleTree (f : List Bool → Prob) (lam : Rat)
    (h0 : -1 ≤ lam) (h1 : lam ≤ 1) :
    {n : Nat} → (tree : ProbTree n) → (hist : List Bool) →
    TreeCalibrated f tree hist →
    IsSupermartingaleTree (calMult f lam) tree hist
  | 0, .leaf, _, _ => trivial
  | _ + 1, .node q _ _ tTrue tFalse, hist, hcal => by
      rcases hcal with ⟨heq, hT, hF⟩
      refine ⟨?_, ?_, ?_, ?_, ?_⟩
      · exact calFactor_nonneg lam (f hist).val h0 h1 (f hist).nonneg (f hist).le_one true
      · exact calFactor_nonneg lam (f hist).val h0 h1 (f hist).nonneg (f hist).le_one false
      · rw [heq]
        simp only [calMult]
        have heq1 := calFactor_expected_eq_one_under_calibrated (f hist).val lam
        rw [heq1]
        exact Rat.le_refl
      · exact cal_isSupermartingaleTree f lam h0 h1 tTrue (hist ++ [true]) hT
      · exact cal_isSupermartingaleTree f lam h0 h1 tFalse (hist ++ [false]) hF

theorem skill_mixture_ville_inequality (f p0 : List Bool → Prob)
    (lams weights : List Rat) (scale : Nat) (hScale : 0 < scale) (α : Rat) (hα : 0 < α)
    (hlams : ∀ lam, lam ∈ lams → 0 ≤ lam ∧ lam ≤ 1)
    (hwts : AllNonneg weights) (hsum : weights.sum = 1)
    {n : Nat} (tree : ProbTree n) (hns : TreeNoSkill f p0 tree []) :
    mixHitProb (lams.map (skillMult f p0)) weights scale (1 / α) tree []
      (List.replicate weights.length 1) ≤ α := by
  apply floored_mixture_ville_inequality (lams.map (skillMult f p0)) weights scale hScale α hα hwts hsum tree
  intro m hm
  rcases List.mem_map.mp hm with ⟨lam, hlam, rfl⟩
  have hb := hlams lam hlam
  exact skill_isSupermartingaleTree f p0 lam hb.1 hb.2 tree [] hns

theorem calibration_mixture_ville_inequality (f : List Bool → Prob)
    (lams weights : List Rat) (scale : Nat) (hScale : 0 < scale) (α : Rat) (hα : 0 < α)
    (hlams : ∀ lam, lam ∈ lams → -1 ≤ lam ∧ lam ≤ 1)
    (hwts : AllNonneg weights) (hsum : weights.sum = 1)
    {n : Nat} (tree : ProbTree n) (hcal : TreeCalibrated f tree []) :
    mixHitProb (lams.map (calMult f)) weights scale (1 / α) tree []
      (List.replicate weights.length 1) ≤ α := by
  apply floored_mixture_ville_inequality (lams.map (calMult f)) weights scale hScale α hα hwts hsum tree
  intro m hm
  rcases List.mem_map.mp hm with ⟨lam, hlam, rfl⟩
  have hb := hlams lam hlam
  exact cal_isSupermartingaleTree f lam hb.1 hb.2 tree [] hcal

end MarketProbLean

import MarketProbLean.EProcess

namespace MarketProbLean

def wealthScale : Nat := 1000000000

theorem wealthScale_pos : 0 < wealthScale := by decide

def skillGrid : List Rat := [1 / 20, 1 / 10, 1 / 5, 1 / 2, 9 / 10]
def skillWeights : List Rat := [1 / 5, 1 / 5, 1 / 5, 1 / 5, 1 / 5]

def calGrid : List Rat := [-1 / 2, -1 / 4, -1 / 10, 1 / 10, 1 / 4, 1 / 2]
def calWeights : List Rat := [1 / 6, 1 / 6, 1 / 6, 1 / 6, 1 / 6, 1 / 6]

theorem skillGrid_valid : ∀ lam, lam ∈ skillGrid → 0 ≤ lam ∧ lam ≤ 1 := by
  intro lam h
  simp only [skillGrid, List.mem_cons, List.not_mem_nil, or_false] at h
  rcases h with rfl | rfl | rfl | rfl | rfl <;> exact ⟨by grind, by grind⟩

theorem skillWeights_nonneg : AllNonneg skillWeights := by
  intro w h
  simp only [skillWeights, List.mem_cons, List.not_mem_nil, or_false] at h
  rcases h with rfl | rfl | rfl | rfl | rfl <;> grind

theorem skillWeights_sum_one : skillWeights.sum = 1 := by
  simp only [skillWeights, List.sum_cons, List.sum_nil]
  grind

theorem calGrid_valid : ∀ lam, lam ∈ calGrid → -1 ≤ lam ∧ lam ≤ 1 := by
  intro lam h
  simp only [calGrid, List.mem_cons, List.not_mem_nil, or_false] at h
  rcases h with rfl | rfl | rfl | rfl | rfl | rfl <;> exact ⟨by grind, by grind⟩

theorem calWeights_nonneg : AllNonneg calWeights := by
  intro w h
  simp only [calWeights, List.mem_cons, List.not_mem_nil, or_false] at h
  rcases h with rfl | rfl | rfl | rfl | rfl | rfl <;> grind

theorem calWeights_sum_one : calWeights.sum = 1 := by
  simp only [calWeights, List.sum_cons, List.sum_nil]
  grind

structure AuditResult where
  n : Nat
  positiveRate : Rat
  modelBrier : Rat
  baselineBrier : Rat
  brierSkillScore : Option Rat
  skillEFinal : Rat
  skillEMax : Rat
  calEFinal : Rat
  calEMax : Rat
  ece : Rat
  verdict : String
  deriving Repr

def ratAbs (r : Rat) : Rat :=
  if r < 0 then -r else r

def ratMax (a b : Rat) : Rat :=
  if a < b then b else a

def ratMin (a b : Rat) : Rat :=
  if a < b then a else b

private def eceBin (recs : List ForecastRecord) (k : Nat) : Rat :=
  let lo : Rat := (k : Rat) / 10
  let hi : Rat := ((k + 1 : Nat) : Rat) / 10
  let bucket := recs.filter fun r =>
    let p := r.pred.val
    if k == 9 then lo ≤ p && p ≤ 1 else lo ≤ p && p < hi
  if bucket.isEmpty then 0
  else
    let c : Rat := (bucket.length : Rat)
    let sumP := bucket.foldl (fun acc r => acc + r.pred.val) 0
    let sumY := bucket.foldl (fun acc r => acc + outcomeVal r.outcome) 0
    let pbar := sumP / c
    let ybar := sumY / c
    (c / (recs.length : Rat)) * ratAbs (pbar - ybar)

def computeECE (recs : List ForecastRecord) : Rat :=
  if recs.isEmpty then 0
  else (List.range 10).foldl (fun acc k => acc + eceBin recs k) 0

def classifyVerdict (skillEMax calEMax : Rat) : String :=
  if skillEMax ≥ 20 then
    if calEMax ≥ 20 then "EDGE_BUT_MISCALIBRATED"
    else if skillEMax ≥ 100 then "VERIFIED_EDGE_99"
    else "VERIFIED_EDGE_95"
  else
    if calEMax ≥ 20 then "MISCALIBRATED_NO_EDGE"
    else "NO_EDGE_PROVEN"

def stepSkill (r : ForecastRecord) (ws : List Rat) : List Rat :=
  let mults := skillGrid.map fun lam =>
    fun (_ : List Bool) (y : Bool) => skillFactor lam r.baseline.val r.pred.val y
  stepWealths wealthScale mults [] r.outcome ws

def stepCal (r : ForecastRecord) (ws : List Rat) : List Rat :=
  let mults := calGrid.map fun lam =>
    fun (_ : List Bool) (y : Bool) => calFactor lam r.pred.val y
  stepWealths wealthScale mults [] r.outcome ws

def runSkillLoop (recs : List ForecastRecord) (sWs : List Rat) (sMax : Rat) : List Rat × Rat :=
  recs.foldl
    (fun (ws, m) r =>
      let ws' := stepSkill r ws
      (ws', ratMax m (dot skillWeights ws')))
    (sWs, sMax)

def runCalLoop (recs : List ForecastRecord) (cWs : List Rat) (cMax : Rat) : List Rat × Rat :=
  recs.foldl
    (fun (ws, m) r =>
      let ws' := stepCal r ws
      (ws', ratMax m (dot calWeights ws')))
    (cWs, cMax)

def runAudit (recs : List ForecastRecord) : AuditResult :=
  let n := recs.length
  let posCount : Nat := recs.foldl (fun (acc : Nat) r => acc + if r.outcome then 1 else 0) 0
  let posRate : Rat := if n == 0 then 0 else (posCount : Rat) / (n : Rat)
  let mBrier := meanBrier recs
  let bBrier := meanBaselineBrier recs
  let bss := brierSkillScore recs
  let initSkill := List.replicate skillWeights.length (1 : Rat)
  let initCal := List.replicate calWeights.length (1 : Rat)
  let (skillWsFinal, skillMax) := runSkillLoop recs initSkill (1 : Rat)
  let (calWsFinal, calMax) := runCalLoop recs initCal (1 : Rat)
  let skillFinal := dot skillWeights skillWsFinal
  let calFinal := dot calWeights calWsFinal
  let ece := computeECE recs
  {
    n := n
    positiveRate := posRate
    modelBrier := mBrier
    baselineBrier := bBrier
    brierSkillScore := bss
    skillEFinal := skillFinal
    skillEMax := skillMax
    calEFinal := calFinal
    calEMax := calMax
    ece := ece
    verdict := classifyVerdict skillMax calMax
  }

/-! ### End-to-End Soundness of `runAudit` & `classifyVerdict` -/

/-- Generate the sequence of `ForecastRecord`s observed by `runAudit` along outcomes `ys`. -/
def genRecords (f p0 : List Bool → Prob) : List Bool → List Bool → List ForecastRecord
  | _, [] => []
  | hist, y :: ys =>
      { date := "", pred := f hist, baseline := p0 hist, outcome := y } ::
        genRecords f p0 (hist ++ [y]) ys

/-- Exact rational probability of boolean path predicate `P` under causal `ProbTree n`. -/
def suffixEventProb (P : List Bool → Bool) : {n : Nat} → ProbTree n → Rat
  | 0, .leaf => if P [] then 1 else 0
  | _ + 1, .node q _ _ tTrue tFalse =>
      q * suffixEventProb (fun ys => P (true :: ys)) tTrue +
      (1 - q) * suffixEventProb (fun ys => P (false :: ys)) tFalse

theorem suffixEventProb_le_one (P : List Bool → Bool) :
    {n : Nat} → (tree : ProbTree n) → suffixEventProb P tree ≤ 1
  | 0, .leaf => by
      simp only [suffixEventProb]
      split <;> grind
  | _ + 1, .node q hq0 hq1 tTrue tFalse => by
      have hT := suffixEventProb_le_one (fun ys => P (true :: ys)) tTrue
      have hF := suffixEventProb_le_one (fun ys => P (false :: ys)) tFalse
      have h1q : 0 ≤ 1 - q := by grind
      have hL := Rat.mul_le_mul_of_nonneg_left hT hq0
      have hR := Rat.mul_le_mul_of_nonneg_left hF h1q
      simp only [suffixEventProb]
      grind

theorem suffixEventProb_mono {P Q : List Bool → Bool}
    (hPQ : ∀ ys, P ys = true → Q ys = true) :
    {n : Nat} → (tree : ProbTree n) → suffixEventProb P tree ≤ suffixEventProb Q tree
  | 0, .leaf => by
      simp only [suffixEventProb]
      by_cases hp : P [] = true
      · have hq : Q [] = true := hPQ [] hp
        simp [hp, hq]
      · split <;> split <;> grind
  | _ + 1, .node q hq0 hq1 tTrue tFalse => by
      have hT := suffixEventProb_mono (fun ys hy => hPQ (true :: ys) hy) tTrue
      have hF := suffixEventProb_mono (fun ys hy => hPQ (false :: ys) hy) tFalse
      have h1q : 0 ≤ 1 - q := by grind
      have hL := Rat.mul_le_mul_of_nonneg_left hT hq0
      have hR := Rat.mul_le_mul_of_nonneg_left hF h1q
      simp only [suffixEventProb]
      grind

theorem mixHitProb_of_ge (mults : List (List Bool → Bool → Rat)) (weights : List Rat)
    (scale : Nat) (thresh : Rat) :
    {n : Nat} → (tree : ProbTree n) → (hist : List Bool) → (ws : List Rat) →
    thresh ≤ dot weights ws →
    mixHitProb mults weights scale thresh tree hist ws = 1
  | 0, .leaf, _, ws, h => by simp [mixHitProb, h]
  | _ + 1, .node _ _ _ _ _, _, ws, h => by simp [mixHitProb, h]

private def treeMaxWealth (step : List Bool → Bool → List Rat → List Rat)
    (weights : List Rat) (hist : List Bool) (ws : List Rat) (m : Rat) : List Bool → Rat
  | [] => m
  | y :: ys =>
      let ws' := step hist y ws
      treeMaxWealth step weights (hist ++ [y]) ws' (ratMax m (dot weights ws')) ys

theorem stepWealths_map_congr (scale : Nat) {α : Type} (xs : List α)
    (f₁ f₂ : α → List Bool → Bool → Rat) (h₁ h₂ : List Bool) (b₁ b₂ : Bool) (ws : List Rat)
    (heq : ∀ a, a ∈ xs → f₁ a h₁ b₁ = f₂ a h₂ b₂) :
    stepWealths scale (xs.map f₁) h₁ b₁ ws = stepWealths scale (xs.map f₂) h₂ b₂ ws := by
  induction xs generalizing ws with
  | nil => simp [stepWealths]
  | cons a as ih =>
    cases ws with
    | nil => simp [stepWealths]
    | cons w rest =>
      have ha := heq a (by simp)
      have htail := ih rest (fun x hx => heq x (by simp [hx]))
      simp [stepWealths, ha, htail]

theorem stepSkill_genRecord (f p0 : List Bool → Prob) (hist : List Bool) (y : Bool)
    (ws : List Rat) :
    stepSkill { date := "", pred := f hist, baseline := p0 hist, outcome := y } ws =
      stepWealths wealthScale (skillGrid.map (skillMult f p0)) hist y ws := by
  unfold stepSkill
  apply stepWealths_map_congr
  intro lam _
  rfl

theorem stepCal_genRecord (f p0 : List Bool → Prob) (hist : List Bool) (y : Bool)
    (ws : List Rat) :
    stepCal { date := "", pred := f hist, baseline := p0 hist, outcome := y } ws =
      stepWealths wealthScale (calGrid.map (calMult f)) hist y ws := by
  unfold stepCal
  apply stepWealths_map_congr
  intro lam _
  rfl

theorem runSkillLoop_snd_eq (f p0 : List Bool → Prob) :
    ∀ ys hist ws m,
      (runSkillLoop (genRecords f p0 hist ys) ws m).2 =
        treeMaxWealth (stepWealths wealthScale (skillGrid.map (skillMult f p0)))
          skillWeights hist ws m ys
  | [], _, _, _ => rfl
  | y :: ys, hist, ws, m => by
      simp only [genRecords, runSkillLoop, List.foldl_cons, treeMaxWealth]
      rw [stepSkill_genRecord]
      exact runSkillLoop_snd_eq f p0 ys (hist ++ [y]) _ _

theorem runCalLoop_snd_eq (f p0 : List Bool → Prob) :
    ∀ ys hist ws m,
      (runCalLoop (genRecords f p0 hist ys) ws m).2 =
        treeMaxWealth (stepWealths wealthScale (calGrid.map (calMult f)))
          calWeights hist ws m ys
  | [], _, _, _ => rfl
  | y :: ys, hist, ws, m => by
      simp only [genRecords, runCalLoop, List.foldl_cons, treeMaxWealth]
      rw [stepCal_genRecord]
      exact runCalLoop_snd_eq f p0 ys (hist ++ [y]) _ _

theorem suffixEventProb_treeMaxWealth_le_mixHitProb
    (mults : List (List Bool → Bool → Rat)) (weights : List Rat) (scale : Nat) (thresh : Rat) :
    {n : Nat} → (tree : ProbTree n) → (hist : List Bool) → (ws : List Rat) → (m : Rat) →
    m < thresh →
    suffixEventProb
      (fun ys => decide (thresh ≤ treeMaxWealth (stepWealths scale mults) weights hist ws m ys))
      tree ≤
      mixHitProb mults weights scale thresh tree hist ws
  | 0, .leaf, hist, ws, m, hm => by
      dsimp only [suffixEventProb, treeMaxWealth, mixHitProb]
      split
      · rename_i hd
        exfalso
        exact absurd (of_decide_eq_true hd) (by grind)
      · split <;> grind
  | k + 1, .node q hq0 hq1 tTrue tFalse, hist, ws, m, hm => by
      by_cases hws : thresh ≤ dot weights ws
      · rw [mixHitProb_of_ge mults weights scale thresh (.node q hq0 hq1 tTrue tFalse) hist ws hws]
        exact suffixEventProb_le_one _ (.node q hq0 hq1 tTrue tFalse)
      · have h1q : 0 ≤ 1 - q := by grind
        have hBranch : ∀ (b : Bool) (t : ProbTree k),
            (∀ (h' : List Bool) (ws' : List Rat) (m' : Rat), m' < thresh →
              suffixEventProb
                (fun ys => decide (thresh ≤ treeMaxWealth (stepWealths scale mults) weights h' ws' m' ys))
                t ≤
              mixHitProb mults weights scale thresh t h' ws') →
            suffixEventProb
              (fun ys => decide (thresh ≤ treeMaxWealth (stepWealths scale mults) weights (hist ++ [b])
                (stepWealths scale mults hist b ws)
                (ratMax m (dot weights (stepWealths scale mults hist b ws))) ys))
              t ≤
            mixHitProb mults weights scale thresh t (hist ++ [b])
              (stepWealths scale mults hist b ws) := by
          intro b t hIH
          by_cases hb : thresh ≤ dot weights (stepWealths scale mults hist b ws)
          · rw [mixHitProb_of_ge mults weights scale thresh t (hist ++ [b])
              (stepWealths scale mults hist b ws) hb]
            exact suffixEventProb_le_one _ t
          · have hm' : ratMax m (dot weights (stepWealths scale mults hist b ws)) < thresh := by
              unfold ratMax
              split <;> grind
            exact hIH (hist ++ [b]) (stepWealths scale mults hist b ws)
              (ratMax m (dot weights (stepWealths scale mults hist b ws))) hm'
        have hT := hBranch true tTrue fun h' ws' m' hm' =>
          suffixEventProb_treeMaxWealth_le_mixHitProb mults weights scale thresh tTrue h' ws' m' hm'
        have hF := hBranch false tFalse fun h' ws' m' hm' =>
          suffixEventProb_treeMaxWealth_le_mixHitProb mults weights scale thresh tFalse h' ws' m' hm'
        have hLT := Rat.mul_le_mul_of_nonneg_left hT hq0
        have hRF := Rat.mul_le_mul_of_nonneg_left hF h1q
        simp only [suffixEventProb, treeMaxWealth]
        have hmHit : mixHitProb mults weights scale thresh (.node q hq0 hq1 tTrue tFalse) hist ws =
            q * mixHitProb mults weights scale thresh tTrue (hist ++ [true])
                  (stepWealths scale mults hist true ws) +
            (1 - q) * mixHitProb mults weights scale thresh tFalse (hist ++ [false])
                  (stepWealths scale mults hist false ws) := by
          simp [mixHitProb, hws]
        rw [hmHit]
        grind

private theorem verdict_95_or_99_imp_skill_ge_20 (sMax cMax : Rat) :
    (let v := classifyVerdict sMax cMax; v == "VERIFIED_EDGE_95" || v == "VERIFIED_EDGE_99") = true →
    20 ≤ sMax := by
  intro hv
  unfold classifyVerdict at hv
  dsimp only at hv
  split at hv
  · assumption
  · split at hv <;> simp_all

private theorem verdict_99_imp_skill_ge_100 (sMax cMax : Rat) :
    (classifyVerdict sMax cMax == "VERIFIED_EDGE_99") = true →
    100 ≤ sMax := by
  intro hv
  unfold classifyVerdict at hv
  split at hv
  · split at hv
    · simp at hv
    · split at hv
      · assumption
      · simp at hv
  · split at hv <;> simp at hv

private theorem verdict_miscal_imp_cal_ge_20 (sMax cMax : Rat) :
    (let v := classifyVerdict sMax cMax; v == "EDGE_BUT_MISCALIBRATED" || v == "MISCALIBRATED_NO_EDGE") = true →
    20 ≤ cMax := by
  intro hv
  unfold classifyVerdict at hv
  dsimp only at hv
  split at hv
  · split at hv
    · assumption
    · split at hv <;> simp at hv
  · split at hv
    · assumption
    · simp at hv

/-- End-to-end soundness at 95% confidence: under any martingale no-skill null, the concrete
    `runAudit` / `classifyVerdict` pipeline emits `VERIFIED_EDGE_95` or `VERIFIED_EDGE_99` with
    probability at most `1 / 20` (`5%`). -/
theorem runAudit_verified_edge_95_sound (f p0 : List Bool → Prob)
    {n : Nat} (tree : ProbTree n) (hns : TreeNoSkill f p0 tree []) :
    suffixEventProb
      (fun ys =>
        let v := (runAudit (genRecords f p0 [] ys)).verdict
        v == "VERIFIED_EDGE_95" || v == "VERIFIED_EDGE_99")
      tree ≤ (1 / 20 : Rat) := by
  have hmono := suffixEventProb_mono
    (P := fun ys =>
      let v := (runAudit (genRecords f p0 [] ys)).verdict
      v == "VERIFIED_EDGE_95" || v == "VERIFIED_EDGE_99")
    (Q := fun ys =>
      decide (20 ≤ treeMaxWealth (stepWealths wealthScale (skillGrid.map (skillMult f p0)))
        skillWeights [] (List.replicate skillWeights.length 1) 1 ys))
    (fun ys hy => by
      dsimp only at hy
      have hge := verdict_95_or_99_imp_skill_ge_20
        (runSkillLoop (genRecords f p0 [] ys) (List.replicate skillWeights.length 1) 1).2
        (runCalLoop (genRecords f p0 [] ys) (List.replicate calWeights.length 1) 1).2
        hy
      rw [runSkillLoop_snd_eq] at hge
      exact decide_eq_true hge)
    tree
  have hbridge := suffixEventProb_treeMaxWealth_le_mixHitProb
    (skillGrid.map (skillMult f p0)) skillWeights wealthScale 20 tree []
    (List.replicate skillWeights.length 1) 1 (by grind)
  have hville := skill_mixture_ville_inequality f p0 skillGrid skillWeights wealthScale
    wealthScale_pos (1 / 20) (by grind) skillGrid_valid skillWeights_nonneg skillWeights_sum_one
    tree hns
  have h20 : (1 : Rat) / (1 / 20 : Rat) = 20 := by grind
  rw [h20] at hville
  exact Rat.le_trans hmono (Rat.le_trans hbridge hville)

/-- End-to-end soundness at 99% confidence: under any martingale no-skill null, `runAudit` emits
    `VERIFIED_EDGE_99` with probability at most `1 / 100` (`1%`). -/
theorem runAudit_verified_edge_99_sound (f p0 : List Bool → Prob)
    {n : Nat} (tree : ProbTree n) (hns : TreeNoSkill f p0 tree []) :
    suffixEventProb
      (fun ys => (runAudit (genRecords f p0 [] ys)).verdict == "VERIFIED_EDGE_99")
      tree ≤ (1 / 100 : Rat) := by
  have hmono := suffixEventProb_mono
    (P := fun ys => (runAudit (genRecords f p0 [] ys)).verdict == "VERIFIED_EDGE_99")
    (Q := fun ys =>
      decide (100 ≤ treeMaxWealth (stepWealths wealthScale (skillGrid.map (skillMult f p0)))
        skillWeights [] (List.replicate skillWeights.length 1) 1 ys))
    (fun ys hy => by
      have hge := verdict_99_imp_skill_ge_100
        (runSkillLoop (genRecords f p0 [] ys) (List.replicate skillWeights.length 1) 1).2
        (runCalLoop (genRecords f p0 [] ys) (List.replicate calWeights.length 1) 1).2
        hy
      rw [runSkillLoop_snd_eq] at hge
      exact decide_eq_true hge)
    tree
  have hbridge := suffixEventProb_treeMaxWealth_le_mixHitProb
    (skillGrid.map (skillMult f p0)) skillWeights wealthScale 100 tree []
    (List.replicate skillWeights.length 1) 1 (by grind)
  have hville := skill_mixture_ville_inequality f p0 skillGrid skillWeights wealthScale
    wealthScale_pos (1 / 100) (by grind) skillGrid_valid skillWeights_nonneg skillWeights_sum_one
    tree hns
  have h100 : (1 : Rat) / (1 / 100 : Rat) = 100 := by grind
  rw [h100] at hville
  exact Rat.le_trans hmono (Rat.le_trans hbridge hville)

/-- End-to-end soundness of the calibration alarm: under any conditionally calibrated forecaster `f`,
    `runAudit` emits `EDGE_BUT_MISCALIBRATED` or `MISCALIBRATED_NO_EDGE` with probability at most
    `1 / 20` (`5%`). -/
theorem runAudit_miscalibration_alarm_sound (f p0 : List Bool → Prob)
    {n : Nat} (tree : ProbTree n) (hcal : TreeCalibrated f tree []) :
    suffixEventProb
      (fun ys =>
        let v := (runAudit (genRecords f p0 [] ys)).verdict
        v == "EDGE_BUT_MISCALIBRATED" || v == "MISCALIBRATED_NO_EDGE")
      tree ≤ (1 / 20 : Rat) := by
  have hmono := suffixEventProb_mono
    (P := fun ys =>
      let v := (runAudit (genRecords f p0 [] ys)).verdict
      v == "EDGE_BUT_MISCALIBRATED" || v == "MISCALIBRATED_NO_EDGE")
    (Q := fun ys =>
      decide (20 ≤ treeMaxWealth (stepWealths wealthScale (calGrid.map (calMult f)))
        calWeights [] (List.replicate calWeights.length 1) 1 ys))
    (fun ys hy => by
      dsimp only at hy
      have hc := verdict_miscal_imp_cal_ge_20
        (runSkillLoop (genRecords f p0 [] ys) (List.replicate skillWeights.length 1) 1).2
        (runCalLoop (genRecords f p0 [] ys) (List.replicate calWeights.length 1) 1).2
        hy
      rw [runCalLoop_snd_eq] at hc
      exact decide_eq_true hc)
    tree
  have hbridge := suffixEventProb_treeMaxWealth_le_mixHitProb
    (calGrid.map (calMult f)) calWeights wealthScale 20 tree []
    (List.replicate calWeights.length 1) 1 (by grind)
  have hville := calibration_mixture_ville_inequality f calGrid calWeights wealthScale
    wealthScale_pos (1 / 20) (by grind) calGrid_valid calWeights_nonneg calWeights_sum_one
    tree hcal
  have h20 : (1 : Rat) / (1 / 20 : Rat) = 20 := by grind
  rw [h20] at hville
  exact Rat.le_trans hmono (Rat.le_trans hbridge hville)

/-! ### Strict TSV Parsing & JSON Formatting -/

private def isAsciiDigit (c : Char) : Bool :=
  '0' ≤ c && c ≤ '9'

private def isIsoDate (s : String) : Bool :=
  let cs := s.toList
  cs.length == 10 &&
    isAsciiDigit (cs[0]!) && isAsciiDigit (cs[1]!) &&
    isAsciiDigit (cs[2]!) && isAsciiDigit (cs[3]!) &&
    cs[4]! == '-' &&
    isAsciiDigit (cs[5]!) && isAsciiDigit (cs[6]!) &&
    cs[7]! == '-' &&
    isAsciiDigit (cs[8]!) && isAsciiDigit (cs[9]!)

private def parseOutcome (s : String) : Except String Bool :=
  if s == "1" then .ok true
  else if s == "0" then .ok false
  else .error s!"invalid outcome '{s}' (expected 0 or 1)"

private def parseRatFrac (numStr denStr fieldName : String) : Except String Prob := do
  let num ← match numStr.toInt? with
    | some v => .ok v
    | none => .error s!"invalid {fieldName} numerator '{numStr}'"
  let den ← match denStr.toNat? with
    | some v => .ok v
    | none => .error s!"invalid {fieldName} denominator '{denStr}'"
  if den == 0 then
    .error s!"non-positive {fieldName} denominator '{denStr}'"
  else
    let r : Rat := (num : Rat) / (den : Rat)
    match Prob.mkChecked? r with
    | some p => .ok p
    | none => .error s!"{fieldName} out of [0, 1]: {num}/{den}"

private def parseLine (lineNo : Nat) (line : String) : Except String ForecastRecord := do
  let cols := line.splitOn "\t"
  match cols with
  | [dateStr, pNum, pDen, bNum, bDen, outStr] =>
    if !isIsoDate dateStr then
      .error s!"line {lineNo}: invalid ISO date '{dateStr}'"
    else
      let pred ← parseRatFrac pNum pDen s!"line {lineNo} pred"
      let base ← parseRatFrac bNum bDen s!"line {lineNo} baseline"
      let outcome ← parseOutcome outStr
      .ok { date := dateStr, pred := pred, baseline := base, outcome := outcome }
  | _ => .error s!"line {lineNo}: expected 6 tab-separated columns, got {cols.length}"

private def stripTrailingCR (s : String) : String :=
  if s.endsWith "\r" then (s.dropEnd 1).toString else s

private def checkMonotonicDates (lineNo : Nat) (prev? : Option String)
    (recs : List ForecastRecord) : Except String Unit :=
  match recs with
  | [] => .ok ()
  | r :: rest =>
    match prev? with
    | none => checkMonotonicDates (lineNo + 1) (some r.date) rest
    | some prev =>
      if prev < r.date then
        checkMonotonicDates (lineNo + 1) (some r.date) rest
      else
        .error s!"line {lineNo}: dates must be strictly increasing ('{prev}' followed by '{r.date}')"

def parseForecastTSV (content : String) : Except String (List ForecastRecord) := do
  let normalized := if content.endsWith "\n" then (content.dropEnd 1).toString else content
  let rawLines := (normalized.splitOn "\n").map stripTrailingCR
  match rawLines with
  | [] => .error "empty TSV input"
  | [""] => .error "empty TSV input"
  | first :: rest =>
    let hasHeader := first == "date\tpred_num\tpred_den\tbase_num\tbase_den\toutcome"
    let (dataLines, startLine) := if hasHeader then (rest, 2) else (rawLines, 1)
    if dataLines.isEmpty then
      .error "TSV contains header only and no forecast rows"
    else
      let mut recs : List ForecastRecord := []
      let mut ln := startLine
      for line in dataLines do
        if line.isEmpty then
          throw s!"line {ln}: unexpected blank line"
        let r ← parseLine ln line
        recs := r :: recs
        ln := ln + 1
      let ordered := recs.reverse
      checkMonotonicDates startLine none ordered
      .ok ordered

def ratExactStr (r : Rat) : String :=
  s!"{r.num}/{r.den}"

private def padLeftZeros (width : Nat) (s : String) : String :=
  if s.length ≥ width then s
  else String.ofList (List.replicate (width - s.length) '0') ++ s

def ratDecimal6Str (r : Rat) : String :=
  let sign := if r < 0 then "-" else ""
  let absR := ratAbs r
  let scaled : Nat := (absR * 1000000 + 1 / 2).floor.toNat
  let whole := scaled / 1000000
  let frac := scaled % 1000000
  s!"{sign}{whole}.{padLeftZeros 6 (toString frac)}"

private def jsonEscape (s : String) : String :=
  s.replace "\\" "\\\\" |>.replace "\"" "\\\""

def auditResultToJson (res : AuditResult) : String :=
  let bssJson := match res.brierSkillScore with
    | some b => ratDecimal6Str b
    | none => "null"
  let bssExactJson := match res.brierSkillScore with
    | some b => s!"\"{ratExactStr b}\""
    | none => "null"
  let fields := [
    s!"\"n\": {res.n}",
    s!"\"positive_rate\": {ratDecimal6Str res.positiveRate}",
    s!"\"positive_rate_exact\": \"{ratExactStr res.positiveRate}\"",
    s!"\"model_brier\": {ratDecimal6Str res.modelBrier}",
    s!"\"model_brier_exact\": \"{ratExactStr res.modelBrier}\"",
    s!"\"baseline_brier\": {ratDecimal6Str res.baselineBrier}",
    s!"\"baseline_brier_exact\": \"{ratExactStr res.baselineBrier}\"",
    s!"\"brier_skill_score\": {bssJson}",
    s!"\"brier_skill_score_exact\": {bssExactJson}",
    s!"\"skill_e_final\": {ratDecimal6Str res.skillEFinal}",
    s!"\"skill_e_final_exact\": \"{ratExactStr res.skillEFinal}\"",
    s!"\"skill_e_max\": {ratDecimal6Str res.skillEMax}",
    s!"\"skill_e_max_exact\": \"{ratExactStr res.skillEMax}\"",
    s!"\"cal_e_final\": {ratDecimal6Str res.calEFinal}",
    s!"\"cal_e_final_exact\": \"{ratExactStr res.calEFinal}\"",
    s!"\"cal_e_max\": {ratDecimal6Str res.calEMax}",
    s!"\"cal_e_max_exact\": \"{ratExactStr res.calEMax}\"",
    s!"\"ece\": {ratDecimal6Str res.ece}",
    s!"\"ece_exact\": \"{ratExactStr res.ece}\"",
    s!"\"verdict\": \"{jsonEscape res.verdict}\""
  ]
  "{\n  " ++ String.intercalate ",\n  " fields ++ "\n}"

end MarketProbLean

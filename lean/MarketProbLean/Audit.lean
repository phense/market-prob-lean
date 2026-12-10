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

private def stepSkill (r : ForecastRecord) (ws : List Rat) : List Rat :=
  let mults := skillGrid.map fun lam =>
    fun (_ : List Bool) (y : Bool) => skillFactor lam r.baseline.val r.pred.val y
  stepWealths wealthScale mults [] r.outcome ws

private def stepCal (r : ForecastRecord) (ws : List Rat) : List Rat :=
  let mults := calGrid.map fun lam =>
    fun (_ : List Bool) (y : Bool) => calFactor lam r.pred.val y
  stepWealths wealthScale mults [] r.outcome ws

def runAudit (recs : List ForecastRecord) : AuditResult :=
  let n := recs.length
  let posCount : Nat := recs.foldl (fun (acc : Nat) r => acc + if r.outcome then 1 else 0) 0
  let posRate : Rat := if n == 0 then 0 else (posCount : Rat) / (n : Rat)
  let mBrier := meanBrier recs
  let bBrier := meanBaselineBrier recs
  let bss := brierSkillScore recs
  let initSkill := List.replicate skillWeights.length (1 : Rat)
  let initCal := List.replicate calWeights.length (1 : Rat)
  let (skillWsFinal, skillMax, calWsFinal, calMax) :=
    recs.foldl
      (fun (sWs, sMax, cWs, cMax) r =>
        let sNext := stepSkill r sWs
        let cNext := stepCal r cWs
        let sVal := dot skillWeights sNext
        let cVal := dot calWeights cNext
        (sNext, ratMax sMax sVal, cNext, ratMax cMax cVal))
      (initSkill, (1 : Rat), initCal, (1 : Rat))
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

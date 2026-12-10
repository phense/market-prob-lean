import MarketProbLean

open MarketProbLean

private def runSelfTest : IO UInt32 := do
  -- 1. Planted informative stream (60 days): predicts 7/10 on positives, 3/10 on negatives
  let plantedRows := (List.range 60).map fun i =>
    let month := if i < 28 then "01" else if i < 56 then "02" else "03"
    let dayNum := if i < 28 then i + 1 else if i < 56 then i - 27 else i - 55
    let dayStr := if dayNum < 10 then s!"0{dayNum}" else s!"{dayNum}"
    let y := i % 2 == 0
    let p := if y then (7 : Rat) / 10 else (3 : Rat) / 10
    let b := (1 : Rat) / 2
    s!"2026-{month}-{dayStr}\t{p.num}\t{p.den}\t{b.num}\t{b.den}\t{if y then 1 else 0}"
  let tsv := "date\tpred_num\tpred_den\tbase_num\tbase_den\toutcome\n" ++
    String.intercalate "\n" plantedRows ++ "\n"
  match parseForecastTSV tsv with
  | .error err =>
    IO.eprintln s!"self-test parse failed: {err}"
    return 1
  | .ok recs =>
    let res := runAudit recs
    if res.verdict != "VERIFIED_EDGE_99" then
      IO.eprintln s!"self-test expected VERIFIED_EDGE_99, got {res.verdict}"
      return 1
    -- 2. Reject invalid non-monotonic dates
    let badTsv := "date\tpred_num\tpred_den\tbase_num\tbase_den\toutcome\n" ++
      "2026-01-02\t1\t2\t1\t2\t1\n" ++
      "2026-01-01\t1\t2\t1\t2\t0\n"
    match parseForecastTSV badTsv with
    | .ok _ =>
      IO.eprintln "self-test failed to reject non-monotonic dates"
      return 1
    | .error _ =>
      IO.println (auditResultToJson res)
      return 0

def main (args : List String) : IO UInt32 := do
  match args with
  | ["--self-test"] => runSelfTest
  | [tsvPath] =>
    let content ← IO.FS.readFile tsvPath
    match parseForecastTSV content with
    | .error err =>
      IO.eprintln s!"Error: {err}"
      return 1
    | .ok recs =>
      let res := runAudit recs
      IO.println (auditResultToJson res)
      return 0
  | _ =>
    IO.eprintln "Usage: market-prob-verify <forecast.tsv> | --self-test"
    return 2

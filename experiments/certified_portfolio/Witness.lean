import Std

/- A finite feasibility checker independent of the Python checker.
   Cloud answers are already parsed. A missing result records an abstention.
   Natural numbers suffice for these frozen candidates. -/
namespace Witness

inductive Task where
  | pack (weights : List Nat) (bins cap : Nat)
  | independent (n k : Nat) (edges : List (Nat × Nat))
  | exact (n k : Nat) (sets : List (List Nat))

def indices (xs : List Nat) (k n : Nat) : Bool :=
  xs.length == k && xs.eraseDups.length == k && xs.all (· < n)

def feasible (xs : List Nat) : Task → Bool
  | .pack weights bins cap =>
    xs.length == weights.length && xs.all (· < bins) &&
    (List.range bins).all fun bin =>
      ((xs.zip weights).filterMap fun (b,w) => if b == bin then some w else none).sum ≤ cap
  | .independent n k edges =>
    indices xs k n && edges.all (fun e => !(xs.contains e.1 && xs.contains e.2))
  | .exact n k sets =>
    indices xs k sets.length &&
      (xs.flatMap fun i => sets[i]?.getD []).isPerm (List.range n)

def check (t : Task) (candidates : List (List Nat × Bool)) :=
  candidates.all fun (xs,expected) => feasible xs t == expected

theorem check_sound {t : Task} {rows : List (List Nat × Bool)}
    (h : check t rows = true) {xs : List Nat} {b : Bool} (m : (xs,b) ∈ rows) :
    feasible xs t = b := by
  simpa using List.all_eq_true.mp h (xs,b) m

-- Coordinate order in every follow-up task is input, descending, symmetry, both.
def recorded (results : List (Option (List Nat))) : List Nat :=
  results.map (fun x => if x.isSome then 1 else 0)

def allDeliveredValid (t : Task) (results : List (Option (List Nat))) : Bool :=
  results.all fun x => x.all fun xs => feasible xs t

theorem delivered_valid {t : Task} {results : List (Option (List Nat))}
    (h : allDeliveredValid t results = true) {xs : List Nat} (m : some xs ∈ results) :
    feasible xs t = true := by
  simpa using List.all_eq_true.mp h (some xs) m

end Witness

namespace Witness
abbrev Attempts := List (Option (List Nat))
abbrev Delivery := Task × Attempts

def totals (width : Nat) (rows : List Delivery) : List Nat :=
  rows.foldl (fun acc r => List.zipWith (· + ·) acc (recorded r.2)) (List.replicate width 0)

def validTable (width : Nat) (rows : List Delivery) :=
  rows.all fun (t,answers) => answers.length == width && allDeliveredValid t answers

def discordant (wins : Bool) (rows : List Delivery) : Nat :=
  rows.countP fun (_,answers) =>
    match answers with
    | [a,_,_,b] => a.isSome != b.isSome && b.isSome == wins
    | _ => false

def hit (t : Task) (candidates : List (List Nat × Bool)) (ids : List Nat) : Bool :=
  ids.any fun i => (candidates[i]?).any (fun row => feasible row.1 t)

-- The order of roles here is root, repeat1, repeat2, construct, audit, repair.
-- An absent repair after root success is never visited.
def replay (t : Task) (answers : List (List Nat × Bool)) (small : Bool) : List Nat :=
  let order := if small then [0,2,1] else [0,1,2]
  [[0],[0,1,2],[0,3,4],[0,5,3],[0,2,1],order].map fun plan =>
    (hit t answers plan).toNat

abbrev Trace := Task × List (List Nat × Bool) × Bool

def smallTask : Task → Bool
  | .pack ws _ _ => ws.length ≤ 9
  | .independent n _ _ => n ≤ 9
  | .exact _ _ sets => sets.length ≤ 9

def cloudChecks (rows : List Trace) : Bool :=
  rows.all fun (t,answers,small) =>
    small == smallTask t && check t answers &&
    answers.length == (if hit t answers [0] then 5 else 6)

def cloudTotals (rows : List Trace) :=
  rows.foldl (fun acc (t,answers,small) =>
    List.zipWith (· + ·) acc (replay t answers small)) (List.replicate 6 0)

end Witness

namespace Witness

def anyHit (row : Trace) : Bool :=
  row.2.1.any fun p => feasible p.1 row.1

def oracle (rows : List Trace) : Nat := rows.countP anyHit

end Witness

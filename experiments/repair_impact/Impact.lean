import Std

inductive Effect where
  | unknown | regression | progress | stalled
  deriving DecidableEq, Repr

def classify (comparable fixed broken : Bool) : Effect :=
  if !comparable then .unknown
  else if broken then .regression
  else if fixed then .progress
  else .stalled

theorem credit (c f b : Bool) :
    classify c f b = .progress ↔ c = true ∧ f = true ∧ b = false := by
  cases c <;> cases f <;> cases b <;> decide

-- A bit per test, true for failure. Pad neither side when the suite changes.
def fixes : List Bool → List Bool → Bool
  | a :: xs, b :: ys => (a && !b) || fixes xs ys
  | _, _ => false

def countFailures (xs : List Bool) := (xs.filter id).length

theorem descent (xs ys : List Bool) (same : xs.length = ys.length)
    (safe : fixes ys xs = false) :
    countFailures ys + (if fixes xs ys then 1 else 0) ≤ countFailures xs := by
  induction xs generalizing ys with
  | nil => cases ys <;> simp_all [countFailures, fixes]
  | cons a xs ih =>
    cases ys with
    | nil => simp at same
    | cons b ys =>
      simp only [List.length_cons, Nat.succ.injEq] at same
      cases a <;> cases b <;> simp [fixes] at safe
      all_goals
        have h := ih ys same safe
        simp [countFailures, fixes] at h ⊢
        omega

theorem progress_decreases (xs ys : List Bool) (same : xs.length = ys.length)
    (c : Bool) (h : classify c (fixes xs ys) (fixes ys xs) = .progress) :
    countFailures ys < countFailures xs := by
  obtain ⟨_, f, b⟩ := (credit ..).mp h
  have bound := descent xs ys same b
  rw [f] at bound
  simp at bound
  omega

-- Each retained edit reduces this potential by at least one.
inductive Chain : List Bool → List Bool → Nat → Prop where
  | stop (xs) : Chain xs xs 0
  | step {xs ys zs n} (same : xs.length = ys.length)
      (ok : classify true (fixes xs ys) (fixes ys xs) = .progress)
      (tail : Chain ys zs n) : Chain xs zs (n+1)

theorem bounded {xs ys n} (h : Chain xs ys n) :
    n + countFailures ys ≤ countFailures xs := by
  induction h with
  | stop => simp
  | step same ok _ ih =>
    have h := progress_decreases _ _ same true ok
    omega

def bits (n : Nat) := (List.range 4).map (fun i => n.testBit i)

def main : IO Unit := do
  for c in [false, true] do
    for a in List.range 16 do
      for b in List.range 16 do
        IO.println (repr (classify c (fixes (bits a) (bits b)) (fixes (bits b) (bits a))))

-- A controller using only a public observation cannot exactly reproduce
-- independent verdicts for two candidates with the same observation.
theorem insufficient_observation {Candidate Observation : Type}
    (see : Candidate → Observation) (judge : Candidate → Bool)
    (x y : Candidate) (same : see x = see y) (different : judge x ≠ judge y) :
    ¬ ∃ policy : Observation → Bool, ∀ z, policy (see z) = judge z := by
  rintro ⟨policy, correct⟩
  apply different
  rw [← correct x, ← correct y, same]

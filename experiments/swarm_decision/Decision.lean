import Std

/- Counts refer to a fixed table of paired rollouts, not estimates of
   population probabilities. Ties cancel. No distributional assumptions. -/
namespace SwarmDecision

structure Cell where
  wins : Nat -- reveal only
  losses : Nat -- hold only

def Cell.merge (x y : Cell) : Cell :=
  ⟨x.wins + y.wins, x.losses + y.losses⟩

-- Additional successes over always holding, with a single choice per cell.
def Cell.gain (x : Cell) := x.wins - x.losses

theorem regret (x : Cell) :
    x.gain + min x.wins x.losses = x.wins := by
  unfold Cell.gain
  omega

theorem refining (x y : Cell) :
    (x.merge y).gain ≤ x.gain + y.gain := by
  simp only [Cell.gain, Cell.merge]
  omega

theorem strict_iff (x y : Cell) :
    (x.merge y).gain < x.gain + y.gain ↔
      (x.wins > x.losses ∧ y.wins < y.losses) ∨
      (y.wins > y.losses ∧ x.wins < x.losses) := by
  simp only [Cell.gain, Cell.merge]
  omega

def total (f : Cell → Nat) : List Cell → Nat
  | [] => 0
  | x :: xs => f x + total f xs

theorem partition_regret (xs : List Cell) :
    total Cell.gain xs + total (fun x => min x.wins x.losses) xs =
      total Cell.wins xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    have step := regret x
    simp only [total]
    omega

-- S = continue, M = pay but mask, R = reveal. The caller must justify
-- the coupling (same exogenous noise and no hidden communication path).
structure Trial where
  solo : Bool
  masked : Bool
  revealed : Bool
  changed : Bool
  coupled : changed = false → masked = revealed

def bit (b : Bool) : Int := if b then 1 else 0
def net (x : Trial) := bit x.revealed - bit x.solo
def displaced (x : Trial) := bit x.solo - bit x.masked
def harm (x : Trial) := bit (x.masked && !x.revealed)

def sum (f : Trial → Int) : List Trial → Int
  | [] => 0
  | x :: xs => f x + sum f xs

theorem price_bound (xs : List Trial) :
    sum net xs + sum displaced xs + 2 * sum harm xs ≤
      sum (fun t => bit t.changed) xs := by
  induction xs with
  | nil => simp [sum]
  | cons x xs ih =>
    have step : net x + displaced x + 2 * harm x ≤ bit x.changed := by
      rcases x with ⟨s, m, r, c, h⟩
      cases s <;> cases m <;> cases r <;> cases c <;>
        simp [net, displaced, harm, bit] <;> cases h rfl
    simp only [sum]
    omega

theorem cannot_gain (xs : List Trial)
    (h : sum (fun t => bit t.changed) xs ≤ sum displaced xs + 2 * sum harm xs) :
    sum net xs ≤ 0 := by
  have bound := price_bound xs
  omega

-- A scalar resource for discretionary actions, e.g. model calls. All levels
-- share it. A paid but interrupted action is still a debit in this list.
inductive Admitted (reserve : Nat) : Nat → List Nat → Prop
  | stop {left} : reserve ≤ left → Admitted reserve left []
  | step {left cost rest} : 0 < cost → cost + reserve ≤ left →
      Admitted reserve (left - cost) rest → Admitted reserve left (cost :: rest)

theorem finite_budget {reserve left : Nat} {xs : List Nat}
    (ok : Admitted reserve left xs) :
    xs.length ≤ xs.sum ∧ xs.sum + reserve ≤ left := by
  induction ok with
  | stop bound => simp [bound]
  | step pos fits _ ih =>
    simp only [List.length_cons, List.sum_cons]
    omega

end SwarmDecision

import Std

/- Integer call reservations only. Each transition is one admitted request
   in a single invocation. The main actor can also use its own reserved slots. -/
namespace Delegation

structure Usage where
  main : Nat
  aux : Nat

def auxiliaryLeft (cap keep : Nat) (u : Usage) : Nat :=
  cap - (u.aux + max keep (u.main + min 3 keep))

inductive Reachable (cap keep : Nat) : Usage → Prop where
  | start : Reachable cap keep ⟨0, 0⟩
  | primary {u} : Reachable cap keep u → u.main + u.aux < cap →
      Reachable cap keep ⟨u.main + 1, u.aux⟩
  | worker {u} : Reachable cap keep u → 0 < auxiliaryLeft cap keep u →
      Reachable cap keep ⟨u.main, u.aux + 1⟩

/-- All interleavings stay under the cap. A worker cannot take a protected slot. -/
theorem invariant {cap keep : Nat} (valid : keep ≤ cap) {u : Usage}
    (h : Reachable cap keep u) :
    u.main + u.aux ≤ cap ∧ keep + u.aux ≤ cap := by
  induction h with
  | start => simp [valid]
  | primary _ _ ih =>
    dsimp
    omega
  | worker _ h ih =>
    unfold auxiliaryLeft at h
    dsimp
    omega

/-- Immediately after every admitted worker request, even a late one. -/
theorem after_worker {cap keep : Nat} {u : Usage}
    (h : 0 < auxiliaryLeft cap keep u) :
    u.main + (u.aux + 1) + min 3 keep ≤ cap := by
  unfold auxiliaryLeft at h
  omega

/-- The gate admits exactly the auxiliary calls compatible with both reserves. -/
theorem exact_gate (cap keep : Nat) (u : Usage) :
    0 < auxiliaryLeft cap keep u ↔
      keep + u.aux + 1 ≤ cap ∧ u.main + u.aux + 1 + min 3 keep ≤ cap := by
  unfold auxiliaryLeft
  omega

/-- With no further workers, the parent can spend all remaining call slots. -/
theorem finish_window {cap keep : Nat} {u : Usage} (h : Reachable cap keep u)
    (n : Nat) (room : u.main + u.aux + n ≤ cap) :
    Reachable cap keep ⟨u.main + n, u.aux⟩ := by
  induction n with
  | zero => simpa using h
  | succ n ih =>
    exact Reachable.primary (ih (by omega)) (by dsimp; omega)

#print axioms invariant
#print axioms after_worker
#print axioms exact_gate
#print axioms finish_window

end Delegation

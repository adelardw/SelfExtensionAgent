import Std
namespace SwarmAdvice

/- Paired validation on two failures and a regression. The checker may
   abstain. A timeout is never a falsifying observation. -/
variable {Input : Type}
def validated (old new : Input → Option Bool) (x y z : Input) : Prop :=
  x ≠ y ∧ x ≠ z ∧ y ≠ z ∧ old x = some false ∧ old y = some false ∧
  old z = some true ∧ new x = some true ∧ new y = some true ∧ new z = some true

theorem on_probes {old new : Input → Option Bool} {x y z : Input}
    (h : validated old new x y z) (p : Input) (hp : p = x ∨ p = y ∨ p = z) :
    new p = some true := by
  rcases h with ⟨_,_,_,_,_,_,a,b,c⟩
  rcases hp with rfl | rfl | rfl <;> assumption

theorem abstain {old new : Input → Option Bool} {x y z : Input} (unknown : old y = none) :
    ¬ validated old new x y z := by
  rintro ⟨_,_,_,_,h,_⟩
  rw [unknown] at h
  contradiction

theorem transfer_limit :
    ∃ old new : Nat → Option Bool, validated old new 0 1 2 ∧
      old 3 = some true ∧ new 3 = some false := by
  exact ⟨fun n => some (decide (n ≥ 2)), fun n => some (decide (n < 3)), by
    simp [validated]⟩

structure Gate where
  authorized : Bool
  sameScope : Bool
  differentContract : Bool
  compatible : Bool
  unique : Bool
  reactive : Bool
  matched : Bool
  fits : Bool

def send (g : Gate) :=
  g.authorized && g.sameScope && g.differentContract && g.compatible &&
    g.unique && (!g.reactive || g.matched) && g.fits

theorem boundary (g : Gate) (h : send g = true) :
    g.authorized = true ∧ g.sameScope = true ∧ g.differentContract = true ∧
    g.compatible = true ∧ g.unique = true ∧ g.fits = true := by
  simp [send] at h
  grind

theorem reactive_subset (g : Gate) (h : send {g with reactive := true} = true) :
    send {g with reactive := false} = true ∧ g.matched = true := by
  simp [send] at *
  grind

/- Expected utility in fixed common units. Each task contributes the gain
   of a hint, already net of token and latency costs. The selection rule is
   externally fixed, and the same advice must be used for both policies. -/
def benefit (xs : List (Bool × Int)) : Int :=
  (xs.map (fun x => if x.1 then x.2 else 0)).sum

def missed (xs : List (Bool × Int)) : Int :=
  (xs.map (fun x => if x.1 then 0 else x.2)).sum

theorem accounting (xs : List (Bool × Int)) :
    benefit xs + missed xs = (xs.map Prod.snd).sum := by
  induction xs with
  | nil => simp [benefit,missed]
  | cons x xs ih =>
    rcases x with ⟨b,v⟩
    cases b <;> simp [benefit,missed] at * <;> omega

theorem beats_both (xs : List (Bool × Int)) (overhead : Int) :
    (benefit xs - overhead > 0 ∧ benefit xs - overhead > (xs.map Prod.snd).sum)
      ↔ (benefit xs > overhead ∧ missed xs < -overhead) := by
  have := accounting xs
  omega

#print axioms on_probes
#print axioms abstain
#print axioms transfer_limit
#print axioms boundary
#print axioms reactive_subset
#print axioms accounting
#print axioms beats_both
end SwarmAdvice

namespace SwarmAdvice
/- Finite pure sequences. This only models the extra buffer, not the
   behaviour of arbitrary Python functions after a type change. -/
variable {α : Type}

def buffer (n : Nat) (xs : List α) : Option (List α) :=
  let chunk := xs.take (n+1)
  if chunk.length ≤ n then some chunk else none

theorem buffer_complete (n : Nat) (xs : List α) (h : xs.length ≤ n) :
    buffer n xs = some xs := by
  have h' : xs.length ≤ n+1 := by omega
  simp [buffer, List.take_of_length_le h', h]

theorem buffer_overflow (n : Nat) (xs : List α) (h : n < xs.length) :
    buffer n xs = none := by
  have h' : n + 1 ≤ xs.length := by omega
  simp [buffer,List.length_take,Nat.min_eq_left h']

theorem buffer_bound (n : Nat) (xs : List α) :
    (xs.take (n+1)).length ≤ n+1 := by
  rw [List.length_take]
  exact Nat.min_le_left _ _

#print axioms buffer_complete
#print axioms buffer_overflow
#print axioms buffer_bound
end SwarmAdvice

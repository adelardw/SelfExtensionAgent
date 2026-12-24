import Std

/-! A bounded acceptance rule. A snapshot identifies the entire named project.
The semantics of the public verifier and the adequacy of the finite input
set are deliberately not axiomatized. -/
namespace Project

inductive Observation where
  | pass | mismatch | raised | unknown
  deriving DecidableEq

structure Pair where
  direct : Observation
  reversed : Observation

def stablePass (p : Pair) : Bool :=
  decide (p.direct = .pass ∧ p.reversed = .pass)

def accepted {Snapshot : Type} [DecidableEq Snapshot]
    (registered before after : Snapshot) (publicCheck : Bool)
    (panel : List Pair) : Bool :=
  publicCheck && decide (registered = before) && decide (before = after) &&
    !panel.isEmpty && panel.all stablePass

theorem same_revision {S : Type} [DecidableEq S]
    (r b a : S) (ok : Bool) (ps : List Pair)
    (h : accepted r b a ok ps = true) : r = a ∧ ok = true := by
  simp [accepted] at h
  exact ⟨h.1.1.1.2.trans h.1.1.2, h.1.1.1.1⟩

theorem both_orders {S : Type} [DecidableEq S]
    (r b a : S) (ok : Bool) (ps : List Pair)
    (h : accepted r b a ok ps = true) (p : Pair) (hp : p ∈ ps) :
    p.direct = .pass ∧ p.reversed = .pass := by
  simp [accepted, stablePass] at h
  exact h.2 p hp

theorem extension_preserves_rejection {S : Type} [DecidableEq S]
    (r b a : S) (ok : Bool) (ps qs : List Pair)
    (witness : Pair) (hp : witness ∈ ps)
    (bad : witness.direct ≠ .pass ∨ witness.reversed ≠ .pass) :
    accepted r b a ok (ps ++ qs) = false := by
  cases h : accepted r b a ok (ps ++ qs) with
  | false => rfl
  | true =>
    have e := both_orders r b a ok (ps ++ qs) h witness (by simp [hp])
    exact False.elim (bad.elim (fun f => f e.1) (fun f => f e.2))

-- Without a restriction on the hypothesis class, even agreement on every
-- probed value cannot certify an arbitrary algorithm at an unprobed point.
theorem finite_blind_spot {X : Type} [DecidableEq X]
    (inputs : List X) (x : X) (hx : x ∉ inputs) (f : X → Bool) :
    ∃ g : X → Bool, (∀ y ∈ inputs, g y = f y) ∧ g x ≠ f x := by
  refine ⟨fun y => if y = x then !(f y) else f y, ?_, ?_⟩
  · intro y hy
    have ne : y ≠ x := fun e => hx (e ▸ hy)
    simp [ne]
  · cases h : f x <;> simp [h]

end Project

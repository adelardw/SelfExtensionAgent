import Std
namespace Contracts

variable {Test : Type} {Artifact : Type}
def Keeps (passes : Artifact → Test → Prop) (a b : Artifact) :=
  ∀ t, passes a t → passes b t

inductive Trace (passes : Artifact → Test → Prop) : Artifact → Artifact → Prop
  | start (a) : Trace passes a a
  | accept {a b c} : Trace passes a b → Keeps passes b c → Trace passes a c
  | reject {a b} : Trace passes a b → Trace passes a b

theorem retained {passes : Artifact → Test → Prop} {a b : Artifact}
    (h : Trace passes a b) : Keeps passes a b := by
  induction h with
  | start => exact fun _ ht => ht
  | accept _ step ih => exact fun t ht => step t (ih t ht)
  | reject _ ih => exact ih

-- Local success alone need not imply joint success.
theorem composition_requires_check :
    ∃ (check : Bool × Bool → Prop), check (true,false) ∧ check (false,true) ∧ ¬check (true,true) := by
  exact ⟨fun p => p.1 ≠ p.2, by decide, by decide, by decide⟩

#print axioms retained
#print axioms composition_requires_check
end Contracts

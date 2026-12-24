/- A graph is represented by its optional messages. Edge endpoints can themselves
   be named agents, groups, or time-stamped revisions. The fixed host mask has
   already removed unsafe recipients. No axioms about LLM quality. -/
namespace Continual

variable {E : Type}
abbrev Mask (E : Type) := E → Prop
def Sub (a b : Mask E) := ∀ e, a e → b e
def Meet (a b : Mask E) : Mask E := fun e => a e ∧ b e
def Join (a b : Mask E) : Mask E := fun e => a e ∨ b e

theorem glb (a b x : Mask E) : Sub x (Meet a b) ↔ Sub x a ∧ Sub x b := by
  constructor
  · intro h
    exact ⟨fun e hx => (h e hx).1, fun e hx => (h e hx).2⟩
  · rintro ⟨ha,hb⟩ e hx
    exact ⟨ha e hx, hb e hx⟩

theorem lub (a b x : Mask E) : Sub (Join a b) x ↔ Sub a x ∧ Sub b x := by
  constructor
  · intro h
    exact ⟨fun e ha => h e (.inl ha), fun e hb => h e (.inr hb)⟩
  · rintro ⟨ha,hb⟩ e h
    exact h.elim (ha e) (hb e)

theorem distributive (x a b : Mask E) :
    Meet x (Join a b) = Join (Meet x a) (Meet x b) := by
  funext e
  exact propext and_or_left

theorem safe_union {x y host : Mask E} (hx : Sub x host) (hy : Sub y host) :
    Sub (Join x y) host := (lub x y host).mpr ⟨hx,hy⟩

theorem narrow {selected available ceiling : Mask E}
    (h : Sub selected (Meet available ceiling)) :
    Sub selected available ∧ Sub selected ceiling :=
  (glb available ceiling selected).mp h

-- A byte budget is a separate constraint. Even two admissible
-- single-card graphs can exceed it when combined.
def bytes (a : Bool × Bool) : Nat := a.1.toNat + a.2.toNat
theorem capacity_not_closed :
    bytes (true,false) ≤ 1 ∧ bytes (false,true) ≤ 1 ∧
    ¬ bytes (true || false, false || true) ≤ 1 := by decide

-- Pointwise per-recipient maximization is globally optimal only for
-- a product of feasible sets with a sum of independent utilities.
variable {I A : Type}
def score (u : I → A → Int) (f : I → A) (is : List I) :=
  (is.map fun i => u i (f i)).sum

theorem separable (u : I → A → Int) (a b : I → A)
    (dom : ∀ i, u i (b i) ≤ u i (a i)) (is : List I) :
    score u b is ≤ score u a is := by
  induction is with
  | nil => simp [score]
  | cons i is ih =>
    simp only [score, List.map_cons, List.sum_cons] at *
    exact Int.add_le_add (dom i) ih

-- An exact decomposition for a paired stream, no independence assumption.
def credit (cold warm : Bool) : Int := (if warm then 1 else 0) - (if cold then 1 else 0)
theorem shared_no_effect (x : Bool) : credit x x = 0 := by simp [credit]
theorem exposure_bound (c w : Bool) : credit c w ≤ (if c = w then (0 : Int) else 1) := by
  cases c <;> cases w <;> decide

end Continual

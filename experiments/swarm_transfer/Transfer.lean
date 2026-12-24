import Std

/- Abstract communication boundary of one decision. A world includes the code snapshot
and contract. An observation includes every tool result the solver has obtained.
Rewards are determined by an external acceptance relation. -/
namespace Transfer

variable {W O A Fine : Type}

def sufficient (observe : W → O) (accept : W → A → Prop) : Prop :=
  ∃ solve : O → A, ∀ w, accept w (solve (observe w))

-- The criterion is an action acceptable for EVERY world still possible.
-- Empty observation classes also need a default action.
theorem sufficient_iff (observe : W → O) (accept : W → A → Prop) :
    sufficient observe accept ↔ ∀ o, ∃ a, ∀ w, observe w = o → accept w a := by
  constructor
  · rintro ⟨solve, correct⟩ o
    refine ⟨solve o, ?_⟩
    intro w h
    rw [← h]
    exact correct w
  · intro h
    refine ⟨fun o => Classical.choose (h o), ?_⟩
    intro w
    exact Classical.choose_spec (h (observe w)) w rfl

theorem indistinguishable (observe : W → O) (accept : W → A → Prop)
    (x y : W) (same : observe x = observe y)
    (conflict : ∀ a, accept x a → ¬ accept y a) : ¬ sufficient observe accept := by
  rintro ⟨solve, correct⟩
  have hx := correct x
  rw [same] at hx
  exact conflict _ hx (correct y)

theorem refinement (observe : W → O) (readMore : W → Fine) (accept : W → A → Prop)
    (forget : Fine → O) (retains : ∀ w, forget (readMore w) = observe w)
    (solvable : sufficient observe accept) : sufficient readMore accept := by
  obtain ⟨solve, correct⟩ := solvable
  refine ⟨fun f => solve (forget f), ?_⟩
  intro w
  change accept w (solve (forget (readMore w)))
  rw [retains]
  exact correct w

-- Universally safe compression across all specifications requires distinguishing
-- every world. This is a worst-case statement, not an instruction to broadcast.
theorem universal_requires_injective (observe : W → O)
    (universal : ∀ accept : W → W → Prop, (∀ w, ∃ a, accept w a) → sufficient observe accept) :
    ∀ x y, observe x = observe y → x = y := by
  obtain ⟨solve, ok⟩ := universal (fun w a => w = a) (fun w => ⟨w, rfl⟩)
  intro x y h
  exact (ok x).trans ((congrArg solve h).trans (ok y).symm)

-- Across both horizontal and vertical steps charge against ONE global purse.
inductive Run : Nat → Nat → Nat → Prop
  | stop (b) : Run b 0 b
  | step {b k rest cost} (paid : 0 < cost) (fits : cost ≤ b)
      (tail : Run (b - cost) k rest) : Run b (k + 1) rest

theorem bounded {b k rest : Nat} (trace : Run b k rest) : k + rest ≤ b := by
  induction trace with
  | stop => omega
  | step paid fits _ ih => omega

#print axioms sufficient_iff
#print axioms indistinguishable
#print axioms refinement
#print axioms universal_requires_injective
#print axioms bounded
end Transfer

/- Finite panel, exact comparisons. No assumption of generator correctness. -/
namespace Discovery

variable {X Y : Type} [DecidableEq Y]

def witness (candidate reference : X → Y) (xs : List X) :=
  xs.find? (fun x => candidate x != reference x)

theorem sound (candidate reference truth : X → Y) (xs : List X)
    (trusted : ∀ x ∈ xs, reference x = truth x)
    {x : X} (h : witness candidate reference xs = some x) :
    x ∈ xs ∧ candidate x ≠ truth x := by
  have hx := List.mem_of_find?_eq_some h
  unfold witness at h
  have bad := List.find?_some h
  exact ⟨hx, by rw [← trusted x hx]; exact bne_iff_ne.mp bad⟩

theorem consistent_on_panel (a b : X → Y) (xs : List X) :
    witness a b xs = none ↔ ∀ x ∈ xs, a x = b x := by
  simp [witness, List.find?_eq_none]

/- Each observation partitions the candidate multiset by answer.
   The sum of squared bucket sizes counts ordered indistinguishable pairs. -/
def collisions (sizes : List Nat) : Nat := (sizes.map (fun n => n*n)).sum

theorem refinement (a b : Nat) (rest : List Nat) :
    collisions ((a+b)::rest) = collisions (a::b::rest) + 2*(a*b) := by
  simp only [collisions,List.map_cons,List.sum_cons,Nat.add_mul,Nat.mul_add]
  rw [Nat.mul_comm b a]
  omega

theorem separates_most (n : Nat) (chosen other : List Nat)
    (minimal : collisions chosen ≤ collisions other) :
    n*n - collisions other ≤ n*n - collisions chosen :=
  Nat.sub_le_sub_left minimal _

theorem finite_blind_spot (xs : List X) (x : X) (outside : x ∉ xs)
    [DecidableEq X] :
    ∃ a b : X → Bool, witness a b xs = none ∧ a x ≠ b x := by
  refine ⟨fun _ => false, fun y => decide (y = x), ?_, by simp⟩
  apply (consistent_on_panel _ _ _).mpr
  intro y hy
  have : y ≠ x := fun e => outside (e ▸ hy)
  simp [this]

end Discovery

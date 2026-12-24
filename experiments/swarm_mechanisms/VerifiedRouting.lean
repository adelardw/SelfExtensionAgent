-- Fixed library followed by the automatically repaired submission.
import Std

/- A continuation is a downstream choice of code, proof, or check. The
   environment and verifier version are part of the upstream state. -/
namespace SwarmRouting
variable {X Y M : Type}

def Exact (v : X → Y → Bool) (send : X → M) :=
  ∃ read : M → Y → Bool, ∀ x y, read (send x) y = v x y

def Congruent (v : X → Y → Bool) (send : X → M) :=
  ∀ x z, send x = send z → ∀ y, v x y = v z y

theorem sufficient_iff (v : X → Y → Bool) (send : X → M) :
    Exact v send ↔ Congruent v send := by
  constructor
  · rintro ⟨read, h⟩ x z eq y
    rw [← h, ← h z, eq]
  · intro h
    classical
    refine ⟨fun m y => decide (∃ x, send x = m ∧ v x y = true), ?_⟩
    intro x y
    apply Bool.eq_iff_iff.mpr
    simp only [decide_eq_true_eq]
    constructor
    · rintro ⟨z, eq, hz⟩
      exact (h z x eq y).symm.trans hz
    · intro hx
      exact ⟨x, rfl, hx⟩

theorem separate (v : X → Y → Bool) (send : X → M)
    (ok : Exact v send) (x z : X) (y : Y) (diff : v x y ≠ v z y) :
    send x ≠ send z := by
  intro eq
  exact diff ((sufficient_iff v send).mp ok x z eq y)

theorem canonical (v : X → Y → Bool) : Exact v v :=
  ⟨fun f y => f y, fun _ _ => rfl⟩

theorem exact_restrict {v : X → Y → Bool} {send : X → M} (h : Exact v send)
    {Z : Type} (next : Z → Y) : Exact (fun x z => v x (next z)) send := by
  obtain ⟨read, eq⟩ := h
  exact ⟨fun m z => read m (next z), fun x z => eq x (next z)⟩

/- Independent choices in a product of candidate sets. -/
variable {I A : Type}

def Solves (test : I → A → Bool) (f : I → A) := ∀ i, test i (f i) = true

def Covered (test : I → A → Bool) (pool : I → A → Prop) :=
  ∀ i, ∃ a, pool i a ∧ test i a = true

theorem compose_iff (test : I → A → Bool) (pool : I → A → Prop) :
    (∃ f, (∀ i, pool i (f i)) ∧ Solves test f) ↔ Covered test pool := by
  constructor
  · rintro ⟨f, mem, pass⟩ i
    exact ⟨f i, mem i, pass i⟩
  · intro h
    exact ⟨fun i => Classical.choose (h i), fun i => (Classical.choose_spec (h i)).1,
      fun i => (Classical.choose_spec (h i)).2⟩

def Admits (test : I → A → Bool) (pool : I → A → Prop)
    (change : I → Prop) :=
  ∃ f, (∀ i, ¬change i → pool i (f i)) ∧ Solves test f

def Missing (test : I → A → Bool) (pool : I → A → Prop) (i : I) :=
  ¬∃ a, pool i a ∧ test i a = true

theorem repair_iff (test : I → A → Bool) (pool : I → A → Prop)
    (possible : ∀ i, ∃ a, test i a = true) (change : I → Prop) :
    Admits test pool change ↔ ∀ i, Missing test pool i → change i := by
  classical
  constructor
  · rintro ⟨f, mem, pass⟩ i absent
    apply Classical.byContradiction
    intro fixed
    exact absent ⟨f i, mem i fixed, pass i⟩
  · intro h
    have sufficient : Covered test (fun i a => ¬change i → pool i a) := by
      intro i
      by_cases openSlot : change i
      · obtain ⟨a, ok⟩ := possible i
        exact ⟨a, fun bad => (bad openSlot).elim, ok⟩
      · have mem : ¬Missing test pool i := fun miss => openSlot (h i miss)
        unfold Missing at mem
        obtain ⟨a, keep, ok⟩ := Classical.byContradiction mem
        exact ⟨a, fun _ => keep, ok⟩
    exact (compose_iff test _).mpr sufficient

/- The same two candidate values cover both slots but neither constant
   assignment solves both. A nonseparable join can still exclude the mix. -/
theorem strict_gain :
    (∀ a : Bool, ¬ Solves (fun i v : Bool => i == v) (fun _ => a)) ∧
    Solves (fun i v : Bool => i == v) id := by
  constructor
  · intro a h
    have := h (!a)
    cases a <;> simp_all
  · intro i
    simp

theorem joint_counterexample :
    ¬ ∃ f : Bool → Bool, Solves (fun i v : Bool => i == v) f ∧ f true = f false := by
  rintro ⟨f,h,e⟩
  have a := h true
  have b := h false
  simp at a b
  simp_all

#print axioms sufficient_iff
#print axioms separate
#print axioms canonical
#print axioms exact_restrict
#print axioms compose_iff
#print axioms repair_iff
#print axioms strict_gain
#print axioms joint_counterexample
end SwarmRouting

namespace SwarmRouting

/- Extend only empty selections. The evaluator is arbitrary, so an accepted
   false positive can never be repaired by this extension. -/
variable {A : Type}

def grade (test : A → Bool) : Option A → Nat
  | none => 0
  | some a => (test a).toNat

def extend (first fallback : Option A) : Option A :=
  match first with
  | none => fallback
  | some a => some a

theorem fallback_gain (test : A → Bool) (initial more : Option A) :
    grade test (extend initial more) =
    grade test initial + (if initial.isNone then grade test more else 0) := by
  cases initial <;> simp [extend, grade]

/- Decompose error by existence of strict cover and a public submission. -/
theorem error_partition (cover submitted solved : Bool)
    (contained : solved = true → cover = true)
    (accepted : solved = true → submitted = true) :
    1 - solved.toNat = (!cover).toNat + (cover && !submitted).toNat +
      (cover && submitted && !solved).toNat := by
  cases cover <;> cases submitted <;> cases solved <;> simp_all

/- A common dependency can rule out every mixture at once. -/
theorem shared_failure {I : Type} (gradeAll : (I → A) → Prop)
    (eligible : (I → A) → Prop) (i : I) (v : A)
    (common : ∀ f, eligible f → f i = v)
    (bad : ∀ f, f i = v → ¬ gradeAll f) :
    ¬ ∃ f, eligible f ∧ gradeAll f := by
  rintro ⟨f, member, passes⟩
  exact bad f (common f member) passes

#print axioms fallback_gain
#print axioms error_partition
#print axioms shared_failure
end SwarmRouting

namespace SwarmRouting
theorem projectGoal {S A B M : Type} (u : S → A → Bool) (v : S → B → Bool)
    (send : S → M) (hu : Exact u send) (hv : Exact v send) :
    Exact (fun s (p : A × B) => u s p.1 && v s p.2) send := by
  rcases hu with ⟨read_u, hu_eq⟩
  rcases hv with ⟨read_v, hv_eq⟩
  refine ⟨fun m (p : A × B) => read_u m p.1 && read_v m p.2, ?_⟩
  intro s p
  dsimp only
  rw [hu_eq s p.1, hv_eq s p.2]

end SwarmRouting
#print axioms SwarmRouting.projectGoal

import Std

/- The search space is fixed for this result. A candidate may represent
   a prompt, an entire swarm policy, or a complete assembled program.
   Rejection is justified by one observed failing constraint. -/
namespace Discrimination

variable {A T : Type}
def prune (check : A → T → Bool) (t : T) (pool : List A) : List A :=
  pool.filter (fun a => check a t)

theorem survives {check : A → T → Bool} {a : A} {pool : List A}
    (correct : ∀ t, check a t = true) (mem : a ∈ pool) (t : T) :
    a ∈ prune check t pool := by
  exact List.mem_filter.mpr ⟨mem, correct t⟩

theorem shrinks {check : A → T → Bool} {a : A} {pool : List A} {t : T}
    (mem : a ∈ pool) (bad : check a t = false) :
    (prune check t pool).length < pool.length := by
  unfold prune
  induction pool with
  | nil => simp at mem
  | cons b tail ih =>
    have le := List.length_filter_le (fun z => check z t) tail
    rcases List.mem_cons.mp mem with eq | inside
    · subst b
      simp [List.filter, bad]
      omega
    · have lt := ih inside
      cases h : check b t
      · simpa only [List.filter, h, Bool.false_eq_true, if_false, List.length_cons] using Nat.lt_succ_of_lt lt
      · simpa only [List.filter, h, if_true, List.length_cons] using Nat.succ_lt_succ lt

inductive Run (check : A → T → Bool) : List A → List A → Nat → Prop where
  | start (pool : List A) : Run check pool pool 0
  | refute {init pool n a t} : Run check init pool n → a ∈ pool →
      check a t = false → Run check init (prune check t pool) (n+1)

theorem bounded {check : A → T → Bool} {init pool : List A} {n : Nat}
    (run : Run check init pool n) :
    n + pool.length ≤ init.length ∧
    ∀ a ∈ init, (∀ t, check a t = true) → a ∈ pool := by
  induction run with
  | start => exact ⟨by omega, fun _ ha _ => ha⟩
  | refute _ mem bad ih =>
    have lt := shrinks mem bad
    exact ⟨by omega, fun a ha ok => survives ok (ih.2 a ha ok) _⟩

-- Any controller using only the final observation (including its entire
-- transcript) must give the same answer on indistinguishable worlds.
theorem blind_spot {World View : Type} (observe : World → View)
    (valid : World → A → Prop) (x y : World) (same : observe x = observe y)
    (exclusive : ∀ a, valid x a → ¬ valid y a) (choose : View → A) :
    ¬ (valid x (choose (observe x)) ∧ valid y (choose (observe y))) := by
  rw [same]
  exact fun h => exclusive _ h.1 h.2

-- A finite family of checks suffices exactly when every incorrect candidate
-- in scope is distinguishable by some check. This says nothing about finding
-- those checks cheaply or the model generating a correct candidate.
theorem coverage_iff (pool : List A) (valid : A → Prop)
    (check : A → T → Bool) (tests : List T) :
    (∀ a ∈ pool, (∀ t ∈ tests, check a t = true) → valid a) ↔
    (∀ a ∈ pool, ¬ valid a → ∃ t ∈ tests, check a t = false) := by
  constructor
  · intro h a mem bad
    apply Classical.byContradiction
    intro absent
    refine bad (h a mem ?_)
    intro t ht
    cases e : check a t
    · exact False.elim (absent ⟨t, ht, e⟩)
    · rfl
  · intro h a mem pass
    apply Classical.byContradiction
    intro bad
    obtain ⟨t, ht, eq⟩ := h a mem bad
    have := pass t ht
    simp [eq] at this

#print axioms survives
#print axioms shrinks
#print axioms bounded
#print axioms blind_spot
#print axioms coverage_iff
end Discrimination

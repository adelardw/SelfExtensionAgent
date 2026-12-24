import Std

/- One revision, one fixed suite, complete deterministic outcomes only.
   true means failure. These statements do not assume semantic completeness. -/
namespace BranchProgress

abbrev Mask (α : Type) := α → Bool
variable {α : Type}

def Gains (before after : Mask α) : Prop :=
  (∀ i, after i = true → before i = true) ∧
  ∃ i, before i = true ∧ after i = false

theorem transitive {a b c : Mask α} (x : Gains a b) (y : Gains b c) :
    Gains a c := by
  refine ⟨fun i h => x.1 i (y.1 i h), ?_⟩
  obtain ⟨i, hi, hc⟩ := y.2
  exact ⟨i, x.1 i hi, hc⟩

theorem no_cycle {a b : Mask α} (x : Gains a b) : ¬ Gains b a := by
  intro y
  obtain ⟨i, ha, hb⟩ := x.2
  have contra := y.1 i ha
  simp [hb] at contra

/-- Sufficient condition on the *measured child*. Disjoint edits alone
    do not imply this condition. -/
theorem complementary {a b child : Mask α}
    (left : ∃ i, a i = true ∧ b i = false)
    (right : ∃ i, b i = true ∧ a i = false)
    (checked : ∀ i, child i = true → a i = true ∧ b i = true) :
    Gains a child ∧ Gains b child := by
  obtain ⟨i, hi, bi⟩ := left
  obtain ⟨j, hj, aj⟩ := right
  constructor
  · refine ⟨fun k h => (checked k h).1, i, hi, ?_⟩
    cases e : child i with
    | false => rfl
    | true => have := (checked i e).2; simp [bi] at this
  · refine ⟨fun k h => (checked k h).2, j, hj, ?_⟩
    cases e : child j with
    | false => rfl
    | true => have := (checked j e).1; simp [aj] at this

def failures (m : Mask α) (ids : List α) := (ids.filter m).length

theorem bound {a b : Mask α} (ids : List α)
    (sub : ∀ i, b i = true → a i = true) :
    failures b ids ≤ failures a ids ∧
    ((∃ i ∈ ids, a i = true ∧ b i = false) → failures b ids < failures a ids) := by
  induction ids with
  | nil => simp [failures]
  | cons i rest ih =>
    have split (m : Mask α) :
        failures m (i :: rest) = failures m rest + if m i then 1 else 0 := by
      cases h : m i <;> simp [failures, h]
    rw [split, split]
    have hi := sub i
    constructor
    · cases x : a i <;> cases y : b i <;> simp_all <;> omega
    · rintro ⟨j, hj, ha, hb⟩
      rcases List.mem_cons.mp hj with h | h
      · subst j
        simp [ha, hb]
        exact Nat.lt_succ_of_le ih.1
      · have lt := ih.2 ⟨j, h, ha, hb⟩
        cases x : a i <;> cases y : b i <;> simp_all <;> omega

/-- Bound only a chain of strictly accepted successors, never all exploratory calls. -/
inductive Chain : Mask α → Mask α → Nat → Prop
  | start (x) : Chain x x 0
  | step {x y z n} : Chain x y n → Gains y z → Chain x z (n+1)

theorem finite_chain (ids : List α) (all : ∀ i, i ∈ ids)
    {x y : Mask α} {n : Nat} (trace : Chain x y n) :
    n + failures y ids ≤ failures x ids := by
  induction trace with
  | start => simp
  | step _ gain ih =>
    obtain ⟨i, hi⟩ := gain.2
    have drop := (bound ids gain.1).2 ⟨i, all i, hi⟩
    omega

end BranchProgress

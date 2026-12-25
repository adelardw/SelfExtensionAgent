import Std

/- A total parent function uses a self-parent only at the root.
   Hops p x y n is a concrete n-step walk from x to y, following parents. -/
namespace Swarm
variable {α : Type} [DecidableEq α]

inductive Hops (p : α → α) : α → α → Nat → Prop
  | here (x) : Hops p x x 0
  | step {x y n} : Hops p (p x) y n → Hops p x y (n+1)

def Reaches (p : α → α) (x y : α) := ∃ n, Hops p x y n
def Rooted (p : α → α) (r : α) := p r = r ∧ ∀ x, Reaches p x r

def move (p : α → α) (x newOwner : α) (z : α) :=
  if z = x then newOwner else p z

variable {p : α → α} {r x y z : α}

omit [DecidableEq α] in
theorem root_fixed (fix : p r = r) {n : Nat} (path : Hops p z x n) (start : z = r) :
    x = r := by
  induction path with
  | here => exact start
  | step _ ih => exact ih (by rw [start, fix])

theorem stable {n : Nat} (a : Hops p z r n) (h : ¬ Reaches p z x) :
    Hops (move p x y) z r n := by
  induction a with
  | here => exact .here _
  | @step u v k _ ih =>
    have ne : u ≠ x := fun e => h (e ▸ ⟨0, .here _⟩)
    apply Hops.step
    rw [move, if_neg ne]
    exact ih fun ⟨i, t⟩ => h ⟨i+1, .step t⟩

theorem reroute {n : Nat} (a : Hops p z r n)
    (hy : Reaches (move p x y) y r) : Reaches (move p x y) z r := by
  induction a with
  | here => exact ⟨0, .here _⟩
  | @step u v k _ ih =>
    by_cases h : u = x
    · obtain ⟨i, t⟩ := hy
      exact ⟨i+1, .step (by simpa [move, h] using t)⟩
    · obtain ⟨i, t⟩ := ih hy
      exact ⟨i+1, .step (by simpa [move, h] using t)⟩

/- A walk inside the old subtree cannot escape it if y belongs to it. -/
theorem trapped (h : Rooted p r) (ne : x ≠ r) (bad : Reaches p y x)
    {n : Nat} (a : Hops (move p x y) z r n) (inside : Reaches p z x) : False := by
  induction a with
  | here =>
    obtain ⟨i, t⟩ := inside
    exact ne (root_fixed h.1 t rfl)
  | @step u v k _ ih =>
    apply ih h ne
    by_cases e : u = x
    · simpa [move, e] using bad
    · rw [move, if_neg e]
      obtain ⟨i, t⟩ := inside
      cases t with
      | here => contradiction
      | step b => exact ⟨_, b⟩

theorem move_iff (h : Rooted p r) (ne : x ≠ r) :
    Rooted (move p x y) r ↔ ¬ Reaches p y x := by
  constructor
  · intro after bad
    obtain ⟨_, path⟩ := after.2 y
    exact trapped h ne bad path bad
  · intro safe
    obtain ⟨n, path⟩ := h.2 y
    refine ⟨by simp [move, Ne.symm ne, h.1], fun u => ?_⟩
    obtain ⟨_, t⟩ := h.2 u
    exact reroute t ⟨n, stable path safe⟩

/- A successful depth certificate is sufficient even for a batch of moves. -/
omit [DecidableEq α] in
theorem certificate (d : α → Nat) (root : p r = r)
    (rank : ∀ v, v ≠ r → d v = d (p v) + 1) : Rooted p r := by
  refine ⟨root, fun v => ?_⟩
  suffices ∀ n w, d w < n → Reaches p w r from this (d v + 1) v (by omega)
  intro n
  induction n with
  | zero => intro w lt; omega
  | succ n ih =>
    intro w lt
    by_cases e : w = r
    · exact ⟨0, by rw [e]; exact .here _⟩
    · obtain ⟨k, t⟩ := ih (p w) (by have := rank w e; omega)
      exact ⟨k+1, .step t⟩

/- Count only the hops before the first visit to r. A Hops witness can
   contain extra steps along the root self-loop. -/
inductive Depth (p : α → α) (r : α) : α → Nat → Prop
  | root : Depth p r r 0
  | next {v n} : v ≠ r → Depth p r (p v) n → Depth p r v (n+1)

theorem firstVisit {n : Nat} (a : Hops p x r n) : ∃ k, Depth p r x k := by
  induction a with
  | here => exact ⟨0, .root⟩
  | @step v target _ _ ih =>
    by_cases h : v = target
    · subst v
      exact ⟨0, .root⟩
    · obtain ⟨k, d⟩ := ih
      exact ⟨k+1, .next h d⟩

omit [DecidableEq α] in
theorem uniqueDepth {n m : Nat} (a : Depth p r x n) (b : Depth p r x m) :
    n = m := by
  induction a generalizing m with
  | root =>
    cases b with
    | root => rfl
    | next h _ => exact False.elim (h rfl)
  | next h _ ih =>
    cases b with
    | root => exact False.elim (h rfl)
    | next _ t => exact congrArg Nat.succ (ih t)

theorem certificate_iff :
    Rooted p r ↔ p r = r ∧ ∃ d : α → Nat,
      d r = 0 ∧ ∀ v, v ≠ r → d v = d (p v) + 1 := by
  constructor
  · intro h
    have total : ∀ v, ∃ k, Depth p r v k := by
      intro v
      obtain ⟨_, a⟩ := h.2 v
      exact firstVisit a
    have spec := fun v => Classical.choose_spec (total v)
    exact ⟨h.1, fun v => Classical.choose (total v), uniqueDepth (spec r) .root,
      fun v ne => uniqueDepth (spec v) (.next ne (spec (p v)))⟩
  · rintro ⟨fix, d, _, rank⟩
    exact certificate d fix rank

def Permitted (edge allowed : α → α → Prop) :=
  ∀ a b, edge a b → a ≠ b ∧ allowed a b

omit [DecidableEq α] in
theorem link {edge allowed : α → α → Prop} (h : Permitted edge allowed)
    (ne : x ≠ y) (ok : allowed x y) :
    Permitted (fun a b => edge a b ∨ (a = x ∧ b = y)) allowed := by
  rintro a b (old | ⟨rfl,rfl⟩)
  · exact h a b old
  · exact ⟨ne, ok⟩

omit [DecidableEq α] in
theorem restrict {edge sub allowed : α → α → Prop} (h : Permitted edge allowed)
    (shrinks : ∀ a b, sub a b → edge a b) : Permitted sub allowed :=
  fun a b e => h a b (shrinks a b e)

#print axioms move_iff
#print axioms certificate
#print axioms certificate_iff
#print axioms link
#print axioms restrict
end Swarm

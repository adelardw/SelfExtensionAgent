import Std
namespace Structure
variable {I A B : Type} [DecidableEq I]
abbrev Row (I A : Type) := I → A
def Blocked (v : Row I A → Prop) (x : Row I A) (s : List I) :=
  ¬ ∃ y, v y ∧ ∀ i ∈ s, y i = x i
def Minimal (v : Row I A → Prop) (x : Row I A) (s : List I) :=
  Blocked v x s ∧ ∀ i ∈ s, ¬ Blocked v x (s.erase i)

theorem shrink (v : Row I A → Prop) (x : Row I A) (s : List I)
    (h : Blocked v x s) : ∃ t, Minimal v x t := by
  classical
  by_cases q : ∃ i ∈ s, Blocked v x (s.erase i)
  · obtain ⟨i, hi, h'⟩ := q
    exact shrink v x (s.erase i) h'
  · exact ⟨s, h, fun i hi e => q ⟨i, hi, e⟩⟩
termination_by s.length
decreasing_by
  rw [List.length_erase_of_mem hi]
  have := List.length_pos_of_mem hi
  omega

/-- Each component on its own occurs in some successful assembly. -/
def Local (v : Row I A → Prop) (p : I → B) (x : Row I A) :=
  ∀ b, ∃ y, v y ∧ ∀ i, p i = b → y i = x i

def Together (v : Row I A → Prop) (p : I → B) :=
  ∀ x s, Minimal v x s → ∀ i ∈ s, ∀ j ∈ s, p i = p j

theorem exact_partition (v : Row I A → Prop) (p : I → B)
    (all : List I) (full : ∀ i, i ∈ all) (sat : ∃ z, v z) :
    (∀ x, Local v p x → v x) ↔ Together v p := by
  classical
  constructor
  · intro compose x s h i hi j hj
    apply Classical.byContradiction
    intro diff
    have witnesses : ∀ b, ∃ y, v y ∧ ∀ k ∈ s, p k = b → y k = x k := by
      intro b
      have missing : ∃ a ∈ s, p a ≠ b := by
        by_cases e : p i = b
        · exact ⟨j, hj, fun eq => diff (e.trans eq.symm)⟩
        · exact ⟨i, hi, e⟩
      obtain ⟨a, ha, ne⟩ := missing
      have ex := h.2 a ha
      unfold Blocked at ex
      obtain ⟨y, hy, agree⟩ := Classical.byContradiction ex
      refine ⟨y, hy, fun k hk ek => agree k ?_⟩
      have ka : k ≠ a := fun e => ne (e ▸ ek)
      exact (List.mem_erase_of_ne ka).mpr hk
    let f := fun b => Classical.choose (witnesses b)
    have hf := fun b => Classical.choose_spec (witnesses b)
    let w := fun k => f (p k) k
    apply h.1
    refine ⟨w, compose w ?_, fun k hk => (hf (p k)).2 k hk rfl⟩
    exact fun b => ⟨f b, (hf b).1, fun k ek => by simp [w, ek]⟩
  · intro together x localOK
    apply Classical.byContradiction
    intro bad
    have blocked : Blocked v x all := by
      rintro ⟨y, hy, agree⟩
      have eq : y = x := funext fun i => agree i (full i)
      exact bad (eq ▸ hy)
    obtain ⟨s, h⟩ := shrink v x all blocked
    apply h.1
    cases s with
    | nil =>
      obtain ⟨z, hz⟩ := sat
      exact ⟨z, hz, by simp⟩
    | cons i rest =>
      obtain ⟨y, hy, agree⟩ := localOK (p i)
      exact ⟨y, hy, fun j hj => agree j (together x _ h j hj i (by simp))⟩
end Structure

namespace Structure
variable {I A B : Type} [DecidableEq I]

/-- Path in the hypergraph of minimal conflicts. -/
inductive Link (v : Row I A → Prop) : I → I → Prop
  | self (i) : Link v i i
  | edge (x s i j) : Minimal v x s → i ∈ s → j ∈ s → Link v i j
  | chain {i j k} : Link v i j → Link v j k → Link v i k

theorem reverse_link {v : Row I A → Prop} {i j} (h : Link v i j) : Link v j i := by
  induction h with
  | self k => exact .self k
  | edge x s a b m ha hb => exact .edge x s b a m hb ha
  | chain _ _ ih jh => exact .chain jh ih

/-- Component identity is represented by its set of reachable indices. -/
theorem connected {v : Row I A → Prop} {i j} (h : Link v i j) :
    Link v i = Link v j := by
  funext k
  exact propext ⟨fun a => .chain (reverse_link h) a, fun a => .chain h a⟩

theorem finest (v : Row I A → Prop) (all : List I) (full : ∀ i, i ∈ all)
    (sat : ∃ z, v z) :
    (∀ x, Local v (Link v) x → v x) ∧
    (∀ p : I → B, (∀ x, Local v p x → v x) → ∀ i j, Link v i j → p i = p j) := by
  constructor
  · apply (exact_partition v (Link v) all full sat).mpr
    exact fun x s m i hi j hj => connected (.edge x s i j m hi hj)
  · intro p safe i j path
    have same := (exact_partition v p all full sat).mp safe
    induction path with
    | self => rfl
    | edge x s a b m ha hb => exact same x s m a ha b hb
    | chain _ _ ih jh => exact ih.trans jh

/-- Replace a group by a behaviorally equivalent one in any outer context. -/
def Same {X Y : Type} (check : X → Y → Prop) (u w : X) :=
  ∀ y, check u y ↔ check w y

theorem nested {X Y Z : Type} (check : X → Y → Prop)
    (wrap : Z → Y) {u w : X} (eq : Same check u w) :
    Same (fun x z => check x (wrap z)) u w := fun z => eq (wrap z)

#print axioms exact_partition
#print axioms finest
#print axioms nested
end Structure

namespace Structure
variable {I A B : Type} [DecidableEq I]

/-- A single failed mosaic of passing projections refutes independent scheduling.
    No enumeration of the remaining product is needed. -/
theorem witness (v : Row I A → Prop) (p : I → B) (all : List I)
    (full : ∀ i, i ∈ all) (sat : ∃ z, v z) (x : Row I A)
    (seen : Local v p x) (fail : ¬ v x) :
    ∃ row s, Minimal v row s ∧ ∃ i ∈ s, ∃ j ∈ s, p i ≠ p j := by
  classical
  apply Classical.byContradiction
  intro absent
  apply fail
  apply (exact_partition v p all full sat).mpr _ x seen
  intro row s h i hi j hj
  exact Classical.byContradiction fun ne =>
    absent ⟨row, s, h, i, hi, j, hj, ne⟩

omit [DecidableEq I] in
/-- An independent protocol can always be coarsened. -/
theorem coarsen {C : Type} (v : Row I A → Prop) (p : I → B) (f : B → C)
    (ok : ∀ x, Local v p x → v x) :
    ∀ x, Local v (f ∘ p) x → v x := by
  intro x seen
  apply ok
  intro b
  obtain ⟨y, hy, agree⟩ := seen (f b)
  exact ⟨y, hy, fun i e => agree i (congrArg f e)⟩

#print axioms witness
#print axioms coarsen
end Structure

namespace Structure
variable {I A B : Type}
/-- Closure under copying one block is sufficient for arbitrary many blocks. -/
def SwapClosed (v : Row I A → Prop) (p : I → B) [DecidableEq B] :=
  ∀ x y, v x → v y → ∀ b, v (fun i => if p i = b then y i else x i)

theorem swap_iff (v : Row I A → Prop) (p : I → B) [DecidableEq B]
    (all : List I) (full : ∀ i, i ∈ all) (sat : ∃ z, v z) :
    SwapClosed v p ↔ ∀ x, Local v p x → v x := by
  constructor
  · intro step x seen
    have build : ∀ s : List I, ∃ z, v z ∧ ∀ i ∈ s, z i = x i := by
      intro s
      induction s with
      | nil =>
        obtain ⟨z, hz⟩ := sat
        exact ⟨z, hz, by simp⟩
      | cons j rest ih =>
        obtain ⟨z, hz, keep⟩ := ih
        obtain ⟨y, hy, agree⟩ := seen (p j)
        refine ⟨_, step z y hz hy (p j), ?_⟩
        intro i hi
        by_cases e : p i = p j
        · exact (if_pos e).trans (agree i e)
        · have ne : i ≠ j := fun eq => e (congrArg p eq)
          exact (if_neg e).trans (keep i ((List.mem_cons.mp hi).resolve_left ne))
    obtain ⟨z, hz, eq⟩ := build all
    exact (show z = x from funext fun i => eq i (full i)) ▸ hz
  · intro compose x y hx hy b
    apply compose
    intro c
    by_cases h : c = b
    · exact ⟨y, hy, fun i e => (if_pos (e.trans h)).symm⟩
    · exact ⟨x, hx, fun i e => (if_neg (fun u => h (e.symm.trans u))).symm⟩

#print axioms swap_iff
end Structure

namespace Structure
variable {I A G U : Type} [DecidableEq I]

/-- Pull a grouping of workers back along artifact ownership. A safe grouping
    cannot separate the owners of linked choices, even with repeated owners. -/
theorem owner_boundary (v : Row I A → Prop) (owner : I → U) (team : U → G)
    (all : List I) (full : ∀ i, i ∈ all) (sat : ∃ z, v z) :
    (∀ x, Local v (team ∘ owner) x → v x) ↔
      ∀ i j, Link v i j → team (owner i) = team (owner j) := by
  constructor
  · exact (finest (B := G) v all full sat).2 (team ∘ owner)
  · intro respect
    apply (exact_partition v (team ∘ owner) all full sat).mpr
    exact fun x s m i hi j hj => respect i j (.edge x s i j m hi hj)

#print axioms owner_boundary
end Structure

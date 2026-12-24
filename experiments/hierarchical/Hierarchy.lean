/-
  Model of one frozen host snapshot. Coordinates index addressed opportunities
  (sender, recipient, revision, channel). Each coordinate has a *nested* menu
  from no disclosure to its current authorized maximum. Two incomparable
  summaries must be represented separately. A new snapshot needs fresh gates.
  No assumptions about the learned utility of a message or the Python runtime.
-/
namespace Hierarchy

variable {n : Nat} {cap : Fin n → Nat}

abbrev Plan (cap : Fin n → Nat) := (i : Fin n) → Fin (cap i + 1)

def Below (x y : Plan cap) : Prop := ∀ i, (x i).val ≤ (y i).val

def meet (x y : Plan cap) : Plan cap := fun i =>
  ⟨min (x i).val (y i).val, Nat.lt_of_le_of_lt (Nat.min_le_left _ _) (x i).isLt⟩

def join (x y : Plan cap) : Plan cap := fun i =>
  ⟨max (x i).val (y i).val, Nat.lt_succ_iff.mpr (Nat.max_le.mpr
    ⟨Nat.lt_succ_iff.mp (x i).isLt, Nat.lt_succ_iff.mp (y i).isLt⟩)⟩

theorem partial_order :
    (∀ x : Plan cap, Below x x) ∧
    (∀ x y z : Plan cap, Below x y → Below y z → Below x z) ∧
    (∀ x y : Plan cap, Below x y → Below y x → x = y) :=
  ⟨fun _ _ => Nat.le_refl _, fun _ _ _ a b i => Nat.le_trans (a i) (b i),
    fun _ _ a b => funext fun i => Fin.ext (Nat.le_antisymm (a i) (b i))⟩

theorem greatest_lower (x y z : Plan cap) :
    Below z (meet x y) ↔ Below z x ∧ Below z y := by
  constructor
  · intro h
    exact ⟨fun i => (Nat.le_min.mp (h i)).1, fun i => (Nat.le_min.mp (h i)).2⟩
  · intro h i
    exact Nat.le_min.mpr ⟨h.1 i, h.2 i⟩

theorem least_upper (x y z : Plan cap) :
    Below (join x y) z ↔ Below x z ∧ Below y z := by
  constructor
  · intro h
    exact ⟨fun i => (Nat.max_le.mp (h i)).1, fun i => (Nat.max_le.mp (h i)).2⟩
  · intro h i
    exact Nat.max_le.mpr ⟨h.1 i, h.2 i⟩

theorem distributive (x y z : Plan cap) :
    meet x (join y z) = join (meet x y) (meet x z) ∧
    join x (meet y z) = meet (join x y) (join x z) :=
  ⟨funext fun _ => Fin.ext (Nat.min_max_distrib_left _ _ _),
   funext fun _ => Fin.ext (Nat.max_min_distrib_left _ _ _)⟩

-- Independent groups may use stricter masks than the operator.
theorem nested_gates (x y parent left right : Plan cap) :
    Below (join (meet x left) (meet y right)) parent ↔
      Below (meet x left) parent ∧ Below (meet y right) parent :=
  least_upper _ _ _

-- The aggregate can be narrowed at the parent or separately by each child.
-- This does not account for interactions invisible to coordinate-wise gates.
theorem clamp_children (x y gate : Plan cap) :
    meet gate (join x y) = join (meet gate x) (meet gate y) :=
  (distributive gate x y).1

-- Each address gets at most one transmission at the selected level.
-- Retries to the same recipient must use separate opportunity identifiers.
def price (c : Fin n → Nat → Nat) (p : Plan cap) (is : List (Fin n)) :=
  (is.map fun i => c i (p i).val).sum

-- No monotonicity needed. At each address max and min permute the two levels.
theorem price_union (c : Fin n → Nat → Nat) (x y : Plan cap) (is : List (Fin n)) :
    price c (join x y) is + price c (meet x y) is = price c x is + price c y is := by
  induction is with
  | nil => rfl
  | cons i is ih =>
    simp only [price, List.map_cons, List.sum_cons, join, meet] at *
    rcases Nat.le_total (x i).val (y i).val with h | h
    · rw [Nat.min_eq_left h, Nat.max_eq_right h]
      omega
    · rw [Nat.min_eq_right h, Nat.max_eq_left h]
      omega

theorem join_with_reserve (c : Fin n → Nat → Nat) (x y : Plan cap)
    (budget reserve : Nat)
    (h : price c x (List.finRange n) + price c y (List.finRange n) + reserve ≤
      budget + price c (meet x y) (List.finRange n)) :
    price c (join x y) (List.finRange n) + reserve ≤ budget := by
  have := price_union c x y (List.finRange n)
  omega

def binary (_ : Fin 2) := 1
def one (j : Fin 2) : Plan binary := fun i => if i = j then 1 else 0
def bytes (_ : Fin 2) (level : Nat) := 6 * level

-- Both children fit independently. Their join violates the shared cap.
theorem budget_counterexample :
    price bytes (one 0) (List.finRange 2) ≤ 10 ∧
    price bytes (one 1) (List.finRange 2) ≤ 10 ∧
    10 < price bytes (join (one 0) (one 1)) (List.finRange 2) := by decide

-- Two local validators each admit both wire versions. The actual interface
-- law requires that the producer and consumer agree on the version.
def localOK (v : Nat) := v = 1 ∨ v = 2
def assembled (outVersion inVersion : Nat) :=
  localOK outVersion ∧ localOK inVersion ∧ outVersion = inVersion

theorem composition_counterexample :
    assembled 1 1 ∧ assembled 2 2 ∧ localOK 1 ∧ localOK 2 ∧ ¬ assembled 1 2 := by
  simp [assembled, localOK]

/-
  Evidence reports form a different structure. Id identifies one immutable,
  already validated event in a fixed scope. Replayed reports of that event
  retain its Id. Two actual executions must have distinct Ids even when their
  source and results coincide. The host resolves conflicts before admission.
-/
namespace Evidence

variable {Id : Type} [DecidableEq Id]

def fresh (a b : List Id) := b.filter (fun i => decide (i ∉ a))
def merge (a b : List Id) := a ++ fresh a b

theorem mem_merge (a b : List Id) (i : Id) :
    i ∈ merge a b ↔ i ∈ a ∨ i ∈ b := by
  by_cases h : i ∈ a <;> simp [merge, fresh, h]

theorem unique {a b : List Id} (ha : a.Nodup) (hb : b.Nodup) :
    (merge a b).Nodup := by
  refine List.nodup_append.mpr ⟨ha, List.Pairwise.filter _ hb, ?_⟩
  intro i hi j hj eq
  subst j
  exact (of_decide_eq_true (List.mem_filter.mp hj).2) hi

theorem replay (a : List Id) : merge a a = a := by
  have h : fresh a a = [] := by
    apply List.eq_nil_iff_forall_not_mem.mpr
    intro i hi
    have facts := List.mem_filter.mp hi
    exact (of_decide_eq_true facts.2) facts.1
  simp [merge, h]

-- Order is not part of event identity. Parentheses and sibling order
-- can change list order but cannot affect membership or multiplicity.
theorem siblings {a b : List Id} (ha : a.Nodup) (hb : b.Nodup) :
    (merge a b).Perm (merge b a) := by
  apply (List.perm_ext_iff_of_nodup (unique ha hb) (unique hb ha)).mpr
  intro i
  simp only [mem_merge, or_comm]

theorem nesting {a b c : List Id} (ha : a.Nodup) (hb : b.Nodup) (hc : c.Nodup) :
    (merge (merge a b) c).Perm (merge a (merge b c)) := by
  apply (List.perm_ext_iff_of_nodup (unique (unique ha hb) hc)
    (unique ha (unique hb hc))).mpr
  intro i
  simp only [mem_merge, or_assoc]

-- Signed rewards include negative evidence. Each event has a single
-- immutable score in the aggregation scope. No attribution to individual
-- repairs, groups or channels is inferred by this accounting identity.
def total (value : Id → Int) (a : List Id) := (a.map value).sum

theorem incremental (v : Id → Int) (a b : List Id) :
    total v (merge a b) = total v a + total v (fresh a b) := by
  simp [total, merge, List.sum_append]

omit [DecidableEq Id] in
theorem same_total (v : Id → Int) {a b : List Id} (h : a.Perm b) :
    total v a = total v b := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp only [total, List.map_cons, List.sum_cons] at *; omega
  | swap => simp only [total, List.map_cons, List.sum_cons]; omega
  | trans _ _ left right => exact left.trans right

theorem regrouping (v : Id → Int) {a b c : List Id}
    (ha : a.Nodup) (hb : b.Nodup) (hc : c.Nodup) :
    total v (merge (merge a b) c) = total v (merge a (merge b c)) :=
  same_total v (nesting ha hb hc)

-- Normalize arbitrary raw reports before scoring, including duplicates
-- within the same child and repeats across any number of child reports.
def collect : List Id → List Id
  | [] => []
  | i :: is => merge [i] (collect is)

theorem collected_once (raw : List Id) : (collect raw).Nodup := by
  induction raw with
  | nil => exact List.nodup_nil
  | cons i is ih => exact unique (by simp) ih

theorem collected_iff (raw : List Id) (i : Id) :
    i ∈ collect raw ↔ i ∈ raw := by
  induction raw with
  | nil => rfl
  | cons j js ih => simp [collect, mem_merge, ih]

theorem merge_reports (v : Id → Int) (a b : List Id) :
    total v (merge (collect a) (collect b)) = total v (collect (a ++ b)) := by
  apply same_total
  apply (List.perm_ext_iff_of_nodup (unique (collected_once a) (collected_once b))
    (collected_once _)).mpr
  intro i
  simp only [mem_merge, collected_iff, List.mem_append]

theorem replay_reports (v : Id → Int) (a b : List Id) (h : b ⊆ a) :
    total v (collect (a ++ b)) = total v (collect a) := by
  apply same_total
  apply (List.perm_ext_iff_of_nodup (collected_once _) (collected_once _)).mpr
  intro i
  simp only [collected_iff, List.mem_append]
  exact ⟨fun hi => hi.elim id (fun hb => h hb), Or.inl⟩

end Evidence
end Hierarchy

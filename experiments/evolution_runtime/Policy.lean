import Std

/- A specification of bounded elitist selection, independent of how candidate
   policies were generated. No assumption that the observable score is true
   correctness. Use integral score units. No model or tool execution in Lean. -/
namespace EvolutionRuntime

variable {A G : Type}

structure Panel (A G : Type) where
  permit : A → Bool
  score : A → Int
  groups : List G
  groupScore : A → G → Int
  floor : G → Int
  cost : A → Nat

namespace Panel

variable (p : Panel A G)

def admissible (a : A) : Bool :=
  p.permit a && p.groups.all (fun g => decide (p.floor g ≤ p.groupScore a g))

theorem guard_spec (a : A) : p.admissible a = true ↔
    p.permit a = true ∧ ∀ g ∈ p.groups, p.floor g ≤ p.groupScore a g := by
  simp [admissible, List.all_eq_true]

/-- The incumbent was evaluated before this search. The remaining budget excludes
    its evaluation and the owner's reserve. Every admitted *evaluation* is paid,
    including an unsuccessful challenge. On ties retain the incumbent. -/
def next (a x : A) : A :=
  if p.admissible x && decide (p.score a < p.score x) then x else a

def run (a : A) (budget : Nat) : List A → A × Nat
  | [] => (a, 0)
  | x :: xs =>
    if p.cost x ≤ budget then
      let tail := run (p.next a x) (budget - p.cost x) xs
      (tail.1, p.cost x + tail.2)
    else run a budget xs

theorem next_sound (a x : A) (ha : p.admissible a = true) :
    p.admissible (p.next a x) = true ∧ p.score a ≤ p.score (p.next a x) ∧
    (p.admissible x = true → p.score x ≤ p.score (p.next a x)) := by
  unfold next
  split
  · rename_i h
    simp at h
    exact ⟨h.1, Int.le_of_lt h.2, fun _ => Int.le_refl _⟩
  · rename_i h
    refine ⟨ha, Int.le_refl _, ?_⟩
    intro hx
    simp [hx] at h
    exact h

theorem sound (a : A) (b : Nat) (xs : List A) (ha : p.admissible a = true) :
    p.admissible (p.run a b xs).1 = true ∧
    p.score a ≤ p.score (p.run a b xs).1 ∧ (p.run a b xs).2 ≤ b := by
  induction xs generalizing a b with
  | nil => simp [run, ha]
  | cons x xs ih =>
    simp only [run]
    split
    · rename_i fits
      obtain ⟨safe, gain, _⟩ := p.next_sound a x ha
      obtain ⟨safe', gain', cap⟩ := ih (p.next a x) (b - p.cost x) safe
      exact ⟨safe', Int.le_trans gain gain', by omega⟩
    · exact ih a b ha

theorem group_floor (a : A) (b : Nat) (xs : List A) (ha : p.admissible a = true)
    (g : G) (hg : g ∈ p.groups) :
    p.floor g ≤ p.groupScore (p.run a b xs).1 g :=
  ((p.guard_spec _).mp (p.sound a b xs ha).1).2 g hg

theorem reserve (a : A) (b keep cap : Nat) (xs : List A)
    (ha : p.admissible a = true) (h : b + keep ≤ cap) :
    (p.run a b xs).2 + keep ≤ cap := by
  have := (p.sound a b xs ha).2.2
  omega

/-- Prefix stability holds even if some proposed offspring do not fit. -/
theorem append_le (a : A) (b : Nat) (xs ys : List A) (ha : p.admissible a = true) :
    p.score (p.run a b xs).1 ≤ p.score (p.run a b (xs ++ ys)).1 := by
  induction xs generalizing a b with
  | nil => exact (p.sound a b ys ha).2.1
  | cons x xs ih =>
    simp only [List.cons_append, run]
    split
    · exact ih (p.next a x) (b - p.cost x) (p.next_sound a x ha).1
    · exact ih a b ha

def bill (xs : List A) : Nat := (xs.map p.cost).sum

theorem dominates (a : A) (b : Nat) (xs : List A) (ha : p.admissible a = true)
    (funded : p.bill xs ≤ b) (y : A) (hy : y ∈ xs) (allowed : p.admissible y = true) :
    p.score y ≤ p.score (p.run a b xs).1 := by
  induction xs generalizing a b with
  | nil => simp at hy
  | cons x xs ih =>
    have h : p.cost x + p.bill xs ≤ b := by simpa [bill] using funded
    have fits : p.cost x ≤ b := by omega
    simp only [run, if_pos fits]
    obtain ⟨safe, _, high⟩ := p.next_sound a x ha
    rcases List.mem_cons.mp hy with rfl | rest
    · exact Int.le_trans (high allowed) (p.sound _ (b - p.cost y) xs safe).2.1
    · exact ih _ (b - p.cost x) safe (by omega) rest

/-- A finite exhaustive mutation pass can follow any heuristic prefix.
    Prefix scores can prune evaluations only if coverage still holds. -/
theorem optimum (a : A) (b : Nat) (xs : List A) (ha : p.admissible a = true)
    (funded : p.bill xs ≤ b)
    (covers : ∀ x, p.admissible x = true → x = a ∨ x ∈ xs) :
    p.admissible (p.run a b xs).1 = true ∧
    ∀ x, p.admissible x = true → p.score x ≤ p.score (p.run a b xs).1 := by
  refine ⟨(p.sound a b xs ha).1, ?_⟩
  intro x hx
  rcases covers x hx with rfl | mem
  · exact (p.sound x b xs ha).2.1
  · exact p.dominates a b xs ha funded x mem hx

end Panel
end EvolutionRuntime

namespace EvolutionRuntime

variable {A G : Type}

namespace Panel
variable (p : Panel A G)

/-- A bound for unseen tasks requires two explicit assumptions:
    the sampled policy menu approximates every eligible score within delta,
    and the panel approximates every eligible deployment value within eps.
    Neither premise is inferred from the number of trials. -/
theorem deployment_gap (a : A) (b : Nat) (xs : List A) (ha : p.admissible a = true)
    (funded : p.bill xs ≤ b) (value : A → Int) (delta eps : Nat)
    (cover : ∀ x, p.admissible x = true → ∃ y ∈ a :: xs,
        p.admissible y = true ∧ p.score x ≤ p.score y + (delta : Int))
    (accuracy : ∀ x, p.admissible x = true →
        p.score x - (eps : Int) ≤ value x ∧ value x ≤ p.score x + (eps : Int)) :
    ∀ x, p.admissible x = true →
      value x ≤ value (p.run a b xs).1 + (delta : Int) + 2 * (eps : Int) := by
  intro x hx
  obtain ⟨y, mem, hy, near⟩ := cover x hx
  have high : p.score y ≤ p.score (p.run a b xs).1 := by
    rcases List.mem_cons.mp mem with rfl | mem
    · exact (p.sound y b xs ha).2.1
    · exact p.dominates a b xs ha funded y mem hy
  have vx := accuracy x hx
  have vy := accuracy _ (p.sound a b xs ha).1
  omega

/-- Under a known uniform calibration bound the required gain margin is 2 eps. -/
theorem safe_margin (value : A → Int) (eps : Nat) (a x : A)
    (calibrated_a : value a ≤ p.score a + (eps : Int))
    (calibrated_x : p.score x - (eps : Int) ≤ value x)
    (margin : p.score a + 2 * (eps : Int) < p.score x) :
    value a < value x := by omega

def toy : Panel Bool Unit where
  permit := fun _ => true
  score := fun x => if x then 1 else 0
  groups := [()]
  groupScore := fun _ _ => 1
  floor := fun _ => 1
  cost := fun _ => 1

/-- A prefix can use up the budget before a complete mutation pass. -/
theorem coverage_without_funds :
    (∀ x : Bool, x ∈ [false, true]) ∧
    toy.score (toy.run false 1 [false, true]).1 < toy.score true := by
  constructor
  · intro x; cases x <;> decide
  · decide

/-- Even the exact optimum on the entire panel can be worse in deployment. -/
theorem reversal :
    let value : Bool → Int := fun x => if x then 0 else 1
    let best := (toy.run false 1 [true]).1
    (∀ x, toy.score x ≤ toy.score best) ∧ toy.score false < toy.score best ∧
      value best < value false := by
  constructor
  · intro x; cases x <;> decide
  · decide

/-- For any deterministic rule seeing the same observations in two possible
    worlds, one world makes its selection strictly worse than another policy. -/
theorem indistinguishable {Obs : Type} (rule : Obs → Bool) (data : Obs) :
    ∃ truth : Bool, (if rule data == truth then 1 else 0 : Nat) <
      (if (!rule data) == truth then 1 else 0 : Nat) := by
  cases h : rule data
  · exact ⟨true, by decide⟩
  · exact ⟨false, by decide⟩

end Panel

namespace Credit

/-- Marginal contributions along a permutation of workers. The value function
    must use the same artifact revision and evidence for every subcoalition.
    No monotonicity of the game is assumed: individual credits can be negative. -/
def path (v : List A → Int) (prev : List A) : List A → List Int
  | [] => []
  | i :: rest => (v (prev ++ [i]) - v prev) :: path v (prev ++ [i]) rest

theorem telescope (v : List A → Int) (prev order : List A) :
    (path v prev order).sum = v (prev ++ order) - v prev := by
  induction order generalizing prev with
  | nil => simp [path]
  | cons i rest ih =>
    rw [path, List.sum_cons, ih, List.append_assoc, List.singleton_append]
    omega

/-- Each permutation contributes the same total. This is conservation of
    credit for any permutation sample, and hence for exact Shapley when all
    permutations occur with equal multiplicity. We clear the denominator. -/
theorem efficiency (v : List A → Int) (agents : List A) (orders : List (List A))
    (game : ∀ x, List.Perm x agents → v x = v agents)
    (orders_ok : ∀ x ∈ orders, List.Perm x agents) :
    ((orders.map (path v [])).map List.sum).sum =
      (orders.length : Int) * (v agents - v []) := by
  induction orders with
  | nil => simp
  | cons x xs ih =>
    have h := game x (orders_ok x (by simp))
    have ht := ih (fun y hy => orders_ok y (List.mem_cons_of_mem _ hy))
    simp only [List.map_cons, List.sum_cons, telescope, List.nil_append, h, ht,
               List.length_cons, Int.natCast_add, Int.natCast_one, Int.add_mul, Int.one_mul]
    omega

/-- The two-worker numerator used for a measured composition. -/
def twice (base left right joint : Int) :=
  (left - base + joint - right, right - base + joint - left)

theorem pair_efficiency (base left right joint : Int) :
    let c := twice base left right joint
    c.1 + c.2 = 2 * (joint - base) := by
  simp only [twice]
  omega

theorem dummy (base right : Int) :
    (twice base base right right).1 = 0 := by
  simp [twice]

end Credit

#print axioms Panel.guard_spec
#print axioms Panel.next_sound
#print axioms Panel.dominates
#print axioms Credit.telescope
#print axioms Panel.sound
#print axioms Panel.group_floor
#print axioms Panel.reserve
#print axioms Panel.append_le
#print axioms Panel.optimum
#print axioms Panel.deployment_gap
#print axioms Panel.safe_margin
#print axioms Panel.coverage_without_funds
#print axioms Panel.reversal
#print axioms Panel.indistinguishable
#print axioms Credit.efficiency
#print axioms Credit.pair_efficiency
#print axioms Credit.dummy
end EvolutionRuntime

namespace EvolutionRuntime.Panel

variable {A G : Type}

/-- Exactly count strict promotions from a log of successive incumbents.
    The list contains *only* accepted replacements. -/
def improves (p : Panel A G) (a : A) : List A → Prop
  | [] => True
  | x :: xs => p.score a < p.score x ∧ improves p x xs

theorem finite_promotions (p : Panel A G) (a : A) (log : List A) (ceiling : Int)
    (bound : ∀ x, p.score x ≤ ceiling)
    (valid : improves p a log) :
    p.score a + (log.length : Int) ≤ ceiling := by
  induction log generalizing a with
  | nil => simpa using bound a
  | cons x xs ih =>
    obtain ⟨step, tail⟩ := valid
    have := ih x tail
    simp only [List.length_cons, Int.natCast_add, Int.natCast_one]
    omega

/-- Deployed score stays at least the incumbent's if a fresh admissibility
    check and an explicit pairwise replay against the incumbent gate release. -/
def release (p : Panel A G) (incumbent proposal : A) : A := p.next incumbent proposal

theorem rollback (p : Panel A G) (a x : A) (h :
    p.admissible x = false ∨ p.score x ≤ p.score a) : p.release a x = a := by
  rcases h with denied | lost
  · simp [release, next, denied]
  · have := Int.not_lt.mpr lost
    simp [release, next, this]

/-- Search and release use separate panels, which need not agree.
    Every release-group bound uses the second panel. -/
theorem holdout_gate (train test : Panel A G) (a : A) (b : Nat) (xs : List A)
    (ha : test.admissible a = true) :
    let deployed := test.release a (train.run a b xs).1
    test.score a ≤ test.score deployed ∧ test.permit deployed = true ∧
      ∀ g ∈ test.groups, test.floor g ≤ test.groupScore deployed g := by
  obtain ⟨safe, gain, _⟩ := test.next_sound a (train.run a b xs).1 ha
  exact ⟨gain, (test.guard_spec _).mp safe⟩

#print axioms finite_promotions
#print axioms rollback
#print axioms holdout_gate
end EvolutionRuntime.Panel

namespace EvolutionRuntime.Credit

/-- A fixed panel of four checks. The first three were initially red,
    the last was green. Crediting only repaired checks ignores regression. -/
def fixed (x : Bool × Bool × Bool × Bool) :=
  x.1.toNat + x.2.1.toNat + x.2.2.1.toNat

def eligible (x : Bool × Bool × Bool × Bool) := x.2.2.2

theorem more_repairs_regress :
    let a := (true, true, true, false)
    let b := (true, true, false, true)
    fixed b < fixed a ∧ eligible b = true ∧ eligible a = false := by decide

/-- Holding the values of the empty coalition and the two singletons fixed
    does not identify individual credit without the joint measurement. -/
theorem missing_joint_ambiguous :
    (twice 1 1 1 0).1 < 0 ∧ 0 < (twice 1 1 1 2).1 := by decide

#print axioms more_repairs_regress
#print axioms missing_joint_ambiguous
end EvolutionRuntime.Credit

namespace EvolutionRuntime.Credit

/-- If the joint value is only known to be in [lo, hi], a positive credit is
    identified exactly when the lower endpoint is already positive. -/
theorem robust_positive (base left right lo hi : Int) (ordered : lo ≤ hi) :
    (∀ joint, lo ≤ joint → joint ≤ hi → 0 < (twice base left right joint).1) ↔
      base + right < left + lo := by
  simp only [twice]
  constructor
  · intro h
    have := h lo (Int.le_refl _) ordered
    omega
  · intro h j lower _
    omega

#print axioms robust_positive
end EvolutionRuntime.Credit

namespace EvolutionRuntime.Portfolio

/-- 0 repair, 1 independent, 2 both. Slots refer to four diagnostic regimes. -/
abbrev Genome := Fin 3 × Fin 3 × Fin 3 × Fin 3

def actions : List (Fin 3) := [0,1,2]

def catalogue : List Genome :=
  actions.flatMap fun i => actions.flatMap fun j =>
    actions.flatMap fun k => actions.flatMap fun l =>
      if ([i,j,k,l].filter (· == 2)).length ≤ 2 then [(i,j,k,l)] else []

theorem catalogue_size : catalogue.length = 72 := by decide

def incumbent : Genome := (0,2,1,2)

theorem incumbent_present : incumbent ∈ catalogue := by decide

/-- The measured slot objective. No quality floor is inferred from this number. -/
def net (hits slots : Int) := 8 * hits - slots

theorem equal_hits (hits x y : Int) : net hits x > net hits y ↔ x < y := by
  unfold net
  omega

/-- The exact search before the admission slice, charged one unit per genome. -/
def controller (hits : Genome → Fin 4 → Int) (score : Genome → Int) :
    Panel Genome (Fin 4) where
  permit g := decide (g ∈ catalogue)
  score := score
  groups := [0,1,2,3]
  groupScore := hits
  floor := hits incumbent
  cost _ := 1

theorem exact_panel (hits : Genome → Fin 4 → Int) (score : Genome → Int) :
    let p := controller hits score
    let best := (p.run incumbent 72 catalogue).1
    (∀ i, hits incumbent i ≤ hits best i) ∧
    ∀ x ∈ catalogue, (∀ i, hits incumbent i ≤ hits x i) → score x ≤ score best := by
  let p := controller hits score
  have ha : p.admissible incumbent = true := by
    apply (p.guard_spec _).mpr
    exact ⟨decide_eq_true incumbent_present, fun _ _ => Int.le_refl _⟩
  have cost : p.bill catalogue ≤ 72 := by
    have bill : ∀ xs, p.bill xs = xs.length := by
      intro xs
      induction xs with
      | nil => rfl
      | cons x xs ih =>
        change 1 + p.bill xs = xs.length + 1
        omega
    rw [bill,catalogue_size]
    exact Nat.le_refl _
  have complete : ∀ x, p.admissible x = true → x = incumbent ∨ x ∈ catalogue := by
    intro x h
    exact Or.inr (of_decide_eq_true ((p.guard_spec x).mp h).1)
  have opt := p.optimum incumbent 72 catalogue ha cost complete
  constructor
  · intro i
    have all : ∀ f : Fin 4, f ∈ ([0,1,2,3] : List (Fin 4)) := by decide
    exact ((p.guard_spec _).mp opt.1).2 i (all i)
  · intro x hx floor
    exact opt.2 x ((p.guard_spec x).mpr ⟨decide_eq_true hx,fun i _ => floor i⟩)

theorem best_of_two (a b : Int) :
    let c := Credit.twice 0 a b (max a b)
    c.1 - c.2 = 2 * (a-b) ∧ c.1 + c.2 = 2 * max a b := by
  simp only [Credit.twice]
  omega

#print axioms catalogue_size
#print axioms incumbent_present
#print axioms equal_hits
#print axioms exact_panel
#print axioms best_of_two
end EvolutionRuntime.Portfolio

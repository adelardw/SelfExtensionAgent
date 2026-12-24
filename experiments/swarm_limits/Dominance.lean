import Space

/- A strategy sees no target-specific observation except equality replies.
   A list of trees is a finite uniform random tape. Repeated entries are allowed.
   One depth unit charges a query, irrespective of how a controller produced it. -/
namespace SwarmLimits
open PromptSpace

variable {Y : Type} [DecidableEq Y]

def wins (y : Y) (trees : List (Search Y)) : Nat :=
  (trees.filter fun t => decide (solve y t = y)).length

def mass (targets : List Y) (trees : List (Search Y)) : Nat :=
  (targets.map fun y => wins y trees).sum

theorem empty_mass (ys : List Y) : mass ys [] = 0 := by
  induction ys with
  | nil => rfl
  | cons y ys ih => simp only [mass, List.map_cons, List.sum_cons] at ih ⊢
                    rw [ih]
                    rfl

theorem row_add (ys : List Y) (t : Search Y) (ts : List (Search Y)) :
    mass ys (t :: ts) =
      (ys.filter fun y => decide (solve y t = y)).length + mass ys ts := by
  induction ys with
  | nil => simp [mass]
  | cons y ys ih =>
    simp only [mass, List.map_cons, List.sum_cons] at ih ⊢
    rw [ih]
    by_cases h : solve y t = y <;> simp [wins, h] <;> omega

theorem coverage (ys : List Y) (distinct : ys.Nodup) (q : Nat)
    (ts : List (Search Y)) (cap : ∀ t ∈ ts, depth t ≤ q) :
    mass ys ts ≤ ts.length * (q+1) := by
  induction ts with
  | nil => simp [empty_mass]
  | cons t ts ih =>
    have bound := equality_budget ys id (fun _ => ()) [()] (fun _ => t) q
      (by simp) (fun _ => cap t (by simp)) (by simpa using distinct)
    simp only [id_eq, List.length_cons, List.length_nil] at bound
    have tail := ih (fun s hs => cap s (by simp [hs]))
    rw [row_add, List.length_cons, Nat.succ_mul]
    omega

-- Any strategy that improves one target without losing another has larger total mass.
theorem strict_mass (ys : List Y) (a b : List (Search Y))
    (safe : ∀ y ∈ ys, wins y a ≤ wins y b)
    (gain : ∃ y ∈ ys, wins y a < wins y b) : mass ys a < mass ys b := by
  have mono (xs : List Y) (h : ∀ x ∈ xs, wins x a ≤ wins x b) :
      mass xs a ≤ mass xs b := by
    induction xs with
    | nil => exact Nat.le_refl _
    | cons x xs ih =>
      exact Nat.add_le_add (h x (by simp)) (ih (fun u hu => h u (by simp [hu])))
  induction ys with
  | nil => simp at gain
  | cons y ys ih =>
    have tail : ∀ x ∈ ys, wins x a ≤ wins x b :=
      fun x hx => safe x (by simp [hx])
    obtain ⟨z, hz, better⟩ := gain
    rcases List.mem_cons.mp hz with e | h
    · subst z
      exact Nat.add_lt_add_of_lt_of_le better (mono ys tail)
    · exact Nat.add_lt_add_of_le_of_lt (safe y (by simp)) (ih tail ⟨z,h,better⟩)

-- The baseline spends q queries on the first q answers, then guesses one more.
theorem solo_mass (xs rest : List Y) (last : Y) (n : Nat)
    (uniq : (xs ++ last :: rest).Nodup) :
    mass (xs ++ last :: rest) (List.replicate n (guesses xs last)) =
      n * (xs.length + 1) := by
  have u := List.nodup_append.mp uniq
  have hits : ((xs ++ last :: rest).filter fun y =>
      decide (solve y (guesses xs last) = y)).length = xs.length + 1 := by
    let pred := fun y => decide (solve y (guesses xs last) = y)
    have first : xs.filter pred = xs := List.filter_eq_self.mpr fun y hy =>
      decide_eq_true (by exact (guess_hit xs last y).mpr (.inl hy))
    have no : rest.filter pred = [] := by
      apply List.filter_eq_nil_iff.mpr
      intro y hy good
      rcases (guess_hit xs last y).mp (of_decide_eq_true good) with hx | hx
      · exact u.2.2 y hx y (by simp [hy]) rfl
      · subst y
        exact (List.nodup_cons.mp u.2.1).1 hy
    have yes : pred last = true := decide_eq_true ((guess_hit xs last last).mpr (.inr rfl))
    change ((xs ++ last :: rest).filter pred).length = _
    rw [List.filter_append, first, List.filter_cons, no, if_pos yes]
    simp
  induction n with
  | zero => simp [empty_mass]
  | succ n ih =>
    rw [List.replicate_succ, row_add, hits, ih, Nat.succ_mul, Nat.add_comm]

-- Equal tape count compares success probabilities without rounding or independence.
theorem improvement_forces_loss (ys : List Y) (uniq : ys.Nodup) (q : Nat)
    (base swarm : List (Search Y)) (same : base.length = swarm.length)
    (saturated : mass ys base = base.length * (q+1))
    (cap : ∀ t ∈ swarm, depth t ≤ q)
    (gain : ∃ y ∈ ys, wins y base < wins y swarm) :
    ∃ y ∈ ys, wins y swarm < wins y base := by
  apply Classical.byContradiction
  intro no
  have safe : ∀ y ∈ ys, wins y base ≤ wins y swarm := by
    intro y hy
    exact Nat.le_of_not_gt (fun h => no ⟨y,hy,h⟩)
  have strict := strict_mass ys base swarm safe gain
  have bound := coverage ys uniq q swarm cap
  rw [saturated, same] at strict
  omega

theorem versus_solo (xs rest : List Y) (last : Y) (swarm : List (Search Y))
    (uniq : (xs ++ last :: rest).Nodup)
    (cap : ∀ t ∈ swarm, depth t ≤ xs.length)
    (gain : ∃ y ∈ xs ++ last :: rest,
      wins y (List.replicate swarm.length (guesses xs last)) < wins y swarm) :
    ∃ y ∈ xs ++ last :: rest,
      wins y swarm < wins y (List.replicate swarm.length (guesses xs last)) := by
  apply improvement_forces_loss _ uniq xs.length _ swarm (List.length_replicate ..) _ cap gain
  rw [List.length_replicate, solo_mass xs rest last _ uniq]

#print axioms coverage
#print axioms solo_mass
#print axioms improvement_forces_loss
#print axioms versus_solo
end SwarmLimits

namespace FourTargets
open PromptSpace SwarmLimits

-- Exactly four possible hidden specifications. The observer sees no prior clue.
abbrev Target := List Bool
def a : Target := [false,false]
def b : Target := [false,true]
def c : Target := [true,false]
def d : Target := [true,true]
def targets := [a,b,c,d]
def solo := [guesses [a,b] c, guesses [b,c] d, guesses [c,d] a, guesses [d,a] b]

theorem fair (x : Target) (h : x ∈ targets) : wins x solo = 3 := by
  simp only [targets, List.mem_cons, List.not_mem_nil, or_false] at h
  rcases h with rfl | rfl | rfl | rfl <;> decide

theorem two_checks (t : Search Target) (h : t ∈ solo) : depth t = 2 := by
  simp only [solo, List.mem_cons, List.not_mem_nil, or_false] at h
  rcases h with rfl | rfl | rfl | rfl <;> decide

-- Compare the probabilities 3/4 and wins x swarm / swarm.length by cross multiplication.
-- The swarm may use any nonempty finite set of equally likely random tapes.
theorem swap_cost (swarm : List (Search Target))
    (cap : ∀ t ∈ swarm, depth t ≤ 2)
    (better : ∃ x ∈ targets, 3 * swarm.length < 4 * wins x swarm) :
    ∃ x ∈ targets, 4 * wins x swarm < 3 * swarm.length := by
  have bound := coverage targets (by decide) 2 swarm cap
  simp only [mass, targets, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil] at bound
  simp only [targets, List.mem_cons, List.not_mem_nil, or_false] at better ⊢
  obtain ⟨x, hx, hg⟩ := better
  apply Classical.byContradiction
  intro no
  have low (z : Target) (h : z = a ∨ z = b ∨ z = c ∨ z = d) :
      3 * swarm.length ≤ 4 * wins z swarm :=
    Nat.le_of_not_gt (fun loss => no ⟨z,h,loss⟩)
  have ha := low a (by simp)
  have hb := low b (by simp)
  have hc := low c (by simp)
  have hd := low d (by simp)
  rcases hx with rfl | rfl | rfl | rfl <;> omega

-- The answer encodes two independent requirements. Read one requirement per query.
theorem stronger_feedback :
    bitDepth (identify [] 2) = 2 ∧
    ∀ x ∈ targets, runBits x (identify [] 2) = x := by
  refine ⟨bit_depth 2 [], ?_⟩
  intro x hx
  have len : x.length = 2 := by
    simp only [targets, List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl | rfl | rfl <;> rfl
  simpa only [List.nil_append, len] using identify_correct [] x

#print axioms fair
#print axioms two_checks
#print axioms swap_cost
#print axioms stronger_feedback
end FourTargets

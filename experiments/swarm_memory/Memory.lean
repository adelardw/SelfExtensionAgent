import Std
namespace SwarmMemory

/- A key includes the verifier, namespace, authority, component contract and
   dependency versions. A is the immutable artifact (or a whole tuple).
   Counterexamples are trusted only under Sound. -/
variable {K A : Type}

structure Failure (K A : Type) where
  key : K
  ref : A

def Veto (log : List (Failure K A)) (k : K) (a : A) :=
  ∃ e ∈ log, e.key = k ∧ e.ref = a

def Sound (v : K → A → Prop) (log : List (Failure K A)) :=
  ∀ e ∈ log, ¬ v e.key e.ref

theorem no_false_veto {v : K → A → Prop} {log : List (Failure K A)}
    (safe : Sound v log) (k : K) (a : A) (valid : v k a) :
    ¬ Veto log k a := by
  rintro ⟨e, mem, hk, ha⟩
  apply safe e mem
  rw [hk, ha]
  exact valid

theorem other_key (log : List (Failure K A)) (k : K) (a : A)
    (e : Failure K A) (diff : e.key ≠ k) :
    Veto (e :: log) k a ↔ Veto log k a := by
  simp [Veto, diff]

theorem exact_reject (log : List (Failure K A)) (k : K) (a : A) :
    Veto (⟨k,a⟩ :: log) k a := by
  exact ⟨⟨k,a⟩, by simp, rfl, rfl⟩

/-- Pruning witnessed failures preserves existence on a fixed candidate pool.
    No assertion about a generator whose prompts change after pruning. -/
theorem coverage {v : K → A → Prop} {log : List (Failure K A)}
    (safe : Sound v log) (pool : List A) (k : K) :
    (∃ a ∈ pool, v k a) ↔ ∃ a ∈ pool, ¬ Veto log k a ∧ v k a := by
  constructor
  · rintro ⟨a, ha, ok⟩
    exact ⟨a,ha,no_false_veto safe k a ok,ok⟩
  · rintro ⟨a,ha,_,ok⟩
    exact ⟨a,ha,ok⟩

/-- A failure of a tuple need not invalidate either coordinate. -/
theorem group_counterexample :
    ∃ v : Bool → Bool → Prop, ¬ v true false ∧ v true true ∧ v false false := by
  exact ⟨fun x y => x = y, by decide, rfl, rfl⟩

def recommend (wins losses alternative : Int) :=
  wins - 2*losses > max 1 alternative

theorem strict_support (w l alt : Int) :
    recommend w l alt ↔ w ≥ 2*l+2 ∧ w ≥ 2*l+alt+1 := by
  simp only [recommend, gt_iff_lt]
  omega

theorem loss_monotone (w l alt n : Int) (hn : 0 ≤ n)
    (off : ¬ recommend w l alt) : ¬ recommend w (l+n) alt := by
  rw [strict_support] at *
  omega

/-- With a complete search for the first valid answer, no extra verifier
    calls are needed for explicitly excluded proposals. -/
def work (good skip : A → Bool) : List A → Nat
 | [] => 0
 | x :: xs => if skip x then work good skip xs
              else if good x then 1 else 1 + work good skip xs

theorem no_more_checks (good skip : A → Bool) (xs : List A)
    (safe : ∀ a, skip a = true → good a = false) :
    work good skip xs ≤ work good (fun _ => false) xs := by
  induction xs with
  | nil => simp [work]
  | cons x xs ih =>
    cases h : skip x with
    | true => simp [work,h,safe x h]; omega
    | false => cases g : good x <;> simp [work,h,g] <;> omega

#print axioms no_false_veto
#print axioms other_key
#print axioms exact_reject
#print axioms coverage
#print axioms group_counterexample
#print axioms strict_support
#print axioms loss_monotone
#print axioms no_more_checks
end SwarmMemory

namespace SwarmMemory
/- Exact eligibility is stricter than a similarity score. All coordinates
   denote trusted versions or request metadata, not language model outputs. -/
structure Context where
  family : Nat
  epoch : Nat
  verifier : Nat
  authority : Nat
  component : Nat
  dependencyVersions : List Nat
  deriving DecidableEq

def eligible (old now : Context) (available rejected : Bool) :=
  decide (old = now) && available && !rejected

theorem boundary (old now : Context) (available rejected : Bool)
    (h : eligible old now available rejected = true) :
    old = now ∧ available = true ∧ rejected = false := by
  simp [eligible] at h
  exact ⟨h.1.1,h.1.2,h.2⟩

theorem dependency_change (x y : Context) (diff : x.dependencyVersions ≠ y.dependencyVersions)
    (available rejected : Bool) : eligible x y available rejected = false := by
  have ne : x ≠ y := fun eq => diff (congrArg Context.dependencyVersions eq)
  simp [eligible,ne]

theorem negative_dominates (x y : Context) (available : Bool) :
    eligible x y available true = false := by simp [eligible]

/-- At fixed call budget an adaptive prompt can change the support of the
    generator. Filtering is safe on the original pool, not on all new pools. -/
theorem prompt_shift :
    ∃ (good : Bool → Prop) (before after : List Bool),
      before.length = after.length ∧ (∃ x ∈ before, good x) ∧ ¬ (∃ y ∈ after, good y) := by
  exact ⟨fun b => b = true,[true],[false],by simp⟩

#print axioms boundary
#print axioms dependency_change
#print axioms negative_dominates
#print axioms prompt_shift
end SwarmMemory

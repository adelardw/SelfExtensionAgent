import Std

/- Abstract snapshots and choice over a finite approved menu.
   No assumption about a model's correctness, the grader, or future returns. -/
namespace Collective

structure Note where
  author : Nat
  recipients : List Nat
  version : Nat
  body : String
  active : Bool

def visible (n : Note) (actor : Nat) : Prop :=
  n.active = true ∧ actor ∈ n.recipients

def current (n : Note) (actor version : Nat) : Prop :=
  visible n actor ∧ n.version = version

def revise (n : Note) (sender expected : Nat) (text : String) (keep : Bool) : Note :=
  if n.active && sender == n.author && expected == n.version then
    { n with version := n.version + 1, body := text, active := keep }
  else n

theorem audience_fixed (n : Note) (s v : Nat) (b : String) (keep : Bool) :
    (revise n s v b keep).recipients = n.recipients := by
  unfold revise
  split <;> rfl

theorem only_author (n : Note) (s v : Nat) (b : String) (keep : Bool)
    (h : s ≠ n.author) : revise n s v b keep = n := by
  simp [revise, h]

theorem stale_ignored (n : Note) (s v : Nat) (b : String) (keep : Bool)
    (h : v ≠ n.version) : revise n s v b keep = n := by
  simp [revise, h]

theorem update_invalidates (n : Note) (a : Nat) (b : String) (keep : Bool)
    (h : current n a n.version) :
    ¬ current (revise n n.author n.version b keep) a n.version := by
  simp [current, revise, h.1.1]

theorem withdrawal (n : Note) (a : Nat) (h : n.active = true) :
    ¬visible (revise n n.author n.version "" false) a := by
  simp [visible, revise, h]

theorem no_resurrection (n : Note) (s v : Nat) (b : String)
    (h : n.active = false) : revise n s v b true = n := by
  simp [revise, h]

structure OptionScore where
  id : Nat
  utility : Int

def select (seed : OptionScore) : List OptionScore → OptionScore
  | [] => seed
  | x :: xs =>
    let tail := select seed xs
    if tail.utility < x.utility then x else tail

theorem select_correct (seed : OptionScore) (xs : List OptionScore) :
    select seed xs ∈ seed :: xs ∧
    ∀ x ∈ seed :: xs, x.utility ≤ (select seed xs).utility := by
  induction xs with
  | nil => simp [select]
  | cons y ys ih =>
    rcases ih with ⟨hm,hu⟩
    simp only [select]
    split
    · rename_i h
      refine ⟨by simp, ?_⟩
      intro x hx
      rcases List.mem_cons.mp hx with rfl | hx
      · exact Int.le_trans (hu _ (by simp)) (Int.le_of_lt h)
      rcases List.mem_cons.mp hx with rfl | hx
      · exact Int.le_refl _
      exact Int.le_trans (hu x (List.mem_cons_of_mem _ hx)) (Int.le_of_lt h)
    · rename_i h
      constructor
      · simp only [List.mem_cons] at hm ⊢
        exact hm.imp_right Or.inr
      intro x hx
      rcases List.mem_cons.mp hx with rfl | hx
      · exact hu _ (by simp)
      rcases List.mem_cons.mp hx with rfl | hx
      · omega
      exact hu x (List.mem_cons_of_mem _ hx)

end Collective

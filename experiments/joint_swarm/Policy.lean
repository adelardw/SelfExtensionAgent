import Std

/- Finite selection and guard model. No LLM, verifier or reward assumptions. -/
namespace JointSwarm

abbrev Plan := Fin 7 → Bool

def mutate (x : Plan) (i : Fin 7) : Plan :=
  fun j => if i = j then !(x j) else x j

def cross (x y : Plan) (cut : Fin 7) : Plan :=
  fun j => if j < cut then x j else y j

theorem reversible (x : Plan) (i : Fin 7) : mutate (mutate x i) i = x := by
  funext j
  by_cases h : i = j <;> simp [mutate, h]

theorem inherits (x y : Plan) (cut j : Fin 7) :
    cross x y cut j = x j ∨ cross x y cut j = y j := by
  unfold cross
  split <;> simp

variable {α : Type}

def pick (f : α → Int) (a : α) : List α → α
  | [] => a
  | b :: rest => pick f (if f a < f b then b else a) rest

theorem bestInPool (f : α → Int) (a : α) (xs : List α) :
    pick f a xs ∈ a :: xs ∧ ∀ x ∈ a :: xs, f x ≤ f (pick f a xs) := by
  induction xs generalizing a with
  | nil => simp [pick]
  | cons b rest ih =>
    simp only [pick]
    let c := if f a < f b then b else a
    obtain ⟨mem, bound⟩ := ih c
    have fst : f a ≤ f c := by simp only [c]; split <;> omega
    have snd : f b ≤ f c := by simp only [c]; split <;> omega
    have top := bound c (by simp)
    constructor
    · rcases List.mem_cons.mp mem with h | h
      · rw [h]; simp only [c]; split <;> simp
      · exact List.mem_cons_of_mem _ (List.mem_cons_of_mem _ h)
    · intro x hx
      rcases List.mem_cons.mp hx with rfl | hx
      · exact Int.le_trans fst top
      rcases List.mem_cons.mp hx with rfl | hx
      · exact Int.le_trans snd top
      exact bound x (List.mem_cons_of_mem _ hx)

theorem budget (f : Plan → Int) (a : Plan) (xs : List Plan)
    (request : Plan → Nat) (room : Nat) :
    min room (request (pick f a xs)) ≤ room := Nat.min_le_left _ _

theorem mandatory (xs ys : List α) (pass : α → Prop)
    (reorder : xs.Perm ys) (ok : ∀ x ∈ ys, pass x) :
    ∀ x ∈ xs, pass x := fun x hx => ok x (reorder.mem_iff.mp hx)

end JointSwarm

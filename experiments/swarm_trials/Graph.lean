import Std

/- Abstract model of a single scan with fixed edge lists and file/receipt predicate.
   IDs name immutable nodes. The scan starts empty and never inserts dangling references.
   This does not model Python file IO, dependency inference or truth beyond that predicate. -/
namespace SwarmGraph

abbrev Parents := Nat → List Nat
abbrev Current := Nat → Bool

def admit (parents : Parents) (current : Current) (acc : List Nat) (x : Nat) : List Nat :=
  if current x && (parents x).all (fun p => acc.contains p) then x :: acc else acc

def scan (parents : Parents) (current : Current) (rows : List Nat) : List Nat :=
  rows.foldl (admit parents current) []

inductive Supported (parents : Parents) (current : Current) : Nat → Prop
  | insert (x : Nat) (ok : current x = true)
      (deps : ∀ p ∈ parents x, Supported parents current p) : Supported parents current x

inductive Depends (parents : Parents) : Nat → Nat → Prop
  | self (x : Nat) : Depends parents x x
  | via {x p z : Nat} (edge : p ∈ parents x) (rest : Depends parents p z) :
      Depends parents x z

variable {parents : Parents} {current : Current} {x z : Nat}

theorem scan_sound (rows : List Nat) (mem : x ∈ scan parents current rows) :
    Supported parents current x := by
  have inv : ∀ (todo acc : List Nat), (∀ y ∈ acc, Supported parents current y) →
      ∀ y ∈ todo.foldl (admit parents current) acc, Supported parents current y := by
    intro todo
    induction todo with
    | nil => intro acc h; exact h
    | cons a rest ih =>
      intro acc h
      rw [List.foldl_cons]
      apply ih
      unfold admit
      split
      · next hgate =>
          intro y hy
          rcases List.mem_cons.mp hy with rfl | old
          · simp only [Bool.and_eq_true] at hgate
            have pair := hgate
            apply Supported.insert _ pair.1
            intro p hp
            exact h p (List.contains_iff_mem.mp (List.all_eq_true.mp pair.2 p hp))
          · exact h y old
      · exact h
  exact inv rows [] (by simp) x mem

theorem ancestor_current (dep : Depends parents x z) (hx : Supported parents current x) :
    current z = true := by
  induction dep with
  | self => cases hx with | insert _ ok _ => exact ok
  | via edge _ ih => cases hx with | insert _ _ supported => exact ih (supported _ edge)

theorem revoke_descendants (rows : List Nat) (dep : Depends parents x z)
    (invalid : current z = false) : x ∉ scan parents current rows := by
  intro hx
  have h := ancestor_current dep (scan_sound rows hx)
  simp [invalid] at h

-- Every member of a cycle requires another member, so none can be the first to enter.
theorem cycle_rejected (rows : List Nat) (group : Nat → Prop)
    (internal : ∀ a, group a → ∃ b ∈ parents a, group b)
    (memberOf : group x) : x ∉ scan parents current rows := by
  intro hx
  have h := scan_sound rows hx
  clear hx
  induction h with
  | insert y _ _ ih =>
    obtain ⟨p, hp, inside⟩ := internal y memberOf
    exact ih p hp inside

#print axioms scan_sound
#print axioms revoke_descendants
#print axioms cycle_rejected

end SwarmGraph

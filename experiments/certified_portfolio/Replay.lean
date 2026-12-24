import Std

/- Functional reference implementation. A stack entry is one attempted prefix.
   A failed placement and a successful placement each cost one probe. -/
namespace Replay

abbrev Item := Nat × Nat
structure Frame where
  item : Item
  rest : List Item
  room : List Nat
  chosen : List Nat
  bin : Nat
  space : Nat

def distinct (symmetry : Bool) : List Item → List Item
  | [] => []
  | (x,i) :: xs =>
    if symmetry then (x,i) :: (distinct true xs).filter (fun a => a.1 != x)
    else (x,i) :: xs

def children (symmetry : Bool) (item : Item) (rest : List Item)
    (room chosen : List Nat) : List Frame :=
  (distinct symmetry room.zipIdx).map fun (space,b) =>
    ⟨item, rest, room, chosen, b, space⟩

def dfs (symmetry : Bool) : Nat → List Frame → Option (List Nat)
  | 0, _ => none
  | _+1, [] => none
  | n+1, f :: stack =>
    if f.item.1 > f.space then dfs symmetry n stack
    else
      let chosen := f.chosen.set f.item.2 f.bin
      match f.rest with
      | [] => some chosen
      | item :: rest =>
        let room := f.room.set f.bin (f.space - f.item.1)
        dfs symmetry n (children symmetry item rest room chosen ++ stack)

def insert (x : Item) : List Item → List Item
  | [] => [x]
  | y :: ys => if y.1 ≤ x.1 then x :: y :: ys else y :: insert x ys

def sort : List Item → List Item
  | [] => []
  | x :: xs => insert x (sort xs)

def solve (ws : List Nat) (bins cap : Nat) (sorted symmetry : Bool) :=
  let work := if sorted then sort ws.zipIdx else ws.zipIdx
  match work with
  | [] => none
  | item :: rest =>
    dfs symmetry 128 (children symmetry item rest (List.replicate bins cap) (List.replicate ws.length 0))

def compare (ws : List Nat) (bins cap : Nat) (values : List (Option (List Nat))) : Bool :=
  let search := solve ws bins cap
  values == [search false false, search true false, search false true, search true true]

end Replay
